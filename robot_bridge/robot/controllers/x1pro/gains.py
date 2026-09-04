"""Runtime Kp/Kd tuning for the closed-source X1 Pro controller.

The vendor controller reads ``joint_stiffness`` and ``joint_damping`` only
from ``on_configure``.  Updating its ROS parameters therefore isn't enough:
the controller has to be deactivated, unloaded, and loaded again with a full
parameter file.  This module performs that sequence transactionally and
restores the original parameter dump when any post-deactivation step fails.

The installed vendor YAML is never edited.  Both candidate and rollback files
live under ``/tmp`` in the controller container and are removed afterwards.
"""

from __future__ import annotations

import copy
import logging
import math
import re
import shlex
import subprocess
import uuid
from typing import Any, Callable, Dict, Iterable, Optional

import yaml

logger = logging.getLogger(__name__)

_ANSI_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


class ControllerGainError(RuntimeError):
    """A gain query or recoverable reconfiguration failure."""


class ControllerGainFault(ControllerGainError):
    """A reconfiguration whose automatic rollback also failed."""


def _as_gain_array(value: Any, name: str) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 12:
        raise ControllerGainError(f"{name} must contain exactly 12 values")
    result = [float(v) for v in value]
    if not all(math.isfinite(v) and v > 0 for v in result):
        raise ControllerGainError(f"{name} values must be finite and positive")
    return result


def uniform_percent(values: Iterable[float], baseline: Iterable[float]) -> Optional[float]:
    """Return a common percentage, or ``None`` when axes are not proportional."""
    values = _as_gain_array(list(values), "gain")
    baseline = _as_gain_array(list(baseline), "baseline")
    ratios = [value / reference for value, reference in zip(values, baseline)]
    mean = sum(ratios) / len(ratios)
    if any(abs(ratio - mean) > 1e-6 for ratio in ratios):
        return None
    return round(mean * 100.0, 6)


def scaled_gains(baseline: Iterable[float], percent: float) -> list[float]:
    baseline = _as_gain_array(list(baseline), "baseline")
    percent = float(percent)
    if not math.isfinite(percent):
        raise ControllerGainError("gain percentage must be finite")
    return [round(value * percent / 100.0, 10) for value in baseline]


def _drop_untyped_values(value: Any) -> Any:
    """Remove values that cannot round-trip through a ROS 2 params YAML.

    ``ros2 param dump`` writes unset parameters as ``null`` and typed empty
    arrays as ``[]``.  YAML carries no type information for either form.  If
    such a dump is passed back through ``--params-file``, rclcpp interprets the
    value as PARAMETER_NOT_SET and may reject controller construction (the X1
    Pro controller does this for its optional ``waist_joint_names`` array).

    Omitting these entries preserves the value supplied by the vendor's base
    parameter files, or lets the controller use its declared default.
    """
    if isinstance(value, dict):
        result = {}
        for key, item in value.items():
            if item is None or item == []:
                continue
            result[key] = _drop_untyped_values(item)
        return result
    if isinstance(value, list):
        return [_drop_untyped_values(item) for item in value]
    return value


class ControllerGainManager:
    """Query and transactionally reload one ros2_control controller."""

    DEFAULT_STEPS = (1, 5, 10)

    def __init__(
        self,
        config: Dict[str, Any],
        *,
        runner: Callable[..., subprocess.CompletedProcess] = subprocess.run,
    ):
        self.container = str(config.get("container", "ex001-ex001_app-1"))
        self.controller = str(config.get("controller", "dual_arm_cartesian_controller"))
        self.manager = str(config.get("controller_manager", "/controller_manager"))
        self.node = str(config.get("node", f"/{self.controller}"))
        self.baseline = {
            "kp": _as_gain_array(config["baseline_stiffness"], "baseline_stiffness"),
            "kd": _as_gain_array(config["baseline_damping"], "baseline_damping"),
        }
        self.min_percent = float(config.get("min_percent", 50.0))
        self.max_percent = float(config.get("max_percent", 120.0))
        self.steps = tuple(int(v) for v in config.get("steps_percent", self.DEFAULT_STEPS))
        if self.min_percent <= 0 or self.max_percent < self.min_percent:
            raise ValueError("invalid gain percentage range")
        if not self.steps or any(v <= 0 for v in self.steps):
            raise ValueError("steps_percent must contain positive integers")
        self._runner = runner
        self._fault: Optional[str] = None
        self._last_status: Optional[Dict[str, Any]] = None

    @property
    def fault(self) -> Optional[str]:
        return self._fault

    def snapshot(self) -> Dict[str, Any]:
        """Return cached/static state without issuing container commands."""
        result = self._last_status or self._static_status()
        if self._fault is not None:
            return {**result, "controller_state": "fault", "fault": self._fault}
        return dict(result)

    def status(self) -> Dict[str, Any]:
        if self._fault is not None:
            return self.snapshot()
        params = self._dump_parameters()
        current = self._extract_gains(params)
        state = self._controller_state()
        result = self._build_status(current, state)
        self._last_status = result
        return result

    def adjust(self, gain: str, delta_percent: Any) -> Dict[str, Any]:
        if self._fault is not None:
            raise ControllerGainFault(self._fault)
        if gain not in ("kp", "kd"):
            raise ControllerGainError("gain must be 'kp' or 'kd'")
        if isinstance(delta_percent, bool):
            raise ControllerGainError("delta_percent must be ±1, ±5, or ±10")
        try:
            delta = int(delta_percent)
        except (TypeError, ValueError) as exc:
            raise ControllerGainError("delta_percent must be ±1, ±5, or ±10") from exc
        if float(delta) != float(delta_percent) or abs(delta) not in self.steps or delta == 0:
            allowed = ", ".join(str(v) for v in self.steps)
            raise ControllerGainError(f"delta_percent must be one of ±{allowed}")

        params = self._dump_parameters()
        current = self._extract_gains(params)
        current_percent = uniform_percent(current[gain], self.baseline[gain])
        if current_percent is None:
            raise ControllerGainError(
                f"current {gain} values are not a uniform factory-baseline scale; "
                "use reset_controller_gains"
            )
        target = current_percent + delta
        self._validate_percent(target)
        current[gain] = scaled_gains(self.baseline[gain], target)
        return self._reload(params, current)

    def reset(self) -> Dict[str, Any]:
        if self._fault is not None:
            raise ControllerGainFault(self._fault)
        params = self._dump_parameters()
        current = {name: list(values) for name, values in self.baseline.items()}
        return self._reload(params, current)

    def _validate_percent(self, percent: float) -> None:
        if percent < self.min_percent or percent > self.max_percent:
            raise ControllerGainError(
                f"target {percent:g}% is outside the allowed "
                f"{self.min_percent:g}%–{self.max_percent:g}% range"
            )

    def _reload(self, original_params: Dict[str, Any], target: Dict[str, list[float]]) -> Dict[str, Any]:
        if self._controller_state() != "active":
            raise ControllerGainError(f"{self.controller} must be active before reconfiguration")

        # A raw ``ros2 param dump`` isn't necessarily a valid params file:
        # untyped empty values must not override the vendor's base YAML.
        original_params = _drop_untyped_values(copy.deepcopy(original_params))
        candidate_params = copy.deepcopy(original_params)
        param_dict = self._parameter_dict(candidate_params)
        param_dict["joint_stiffness"] = list(target["kp"])
        param_dict["joint_damping"] = list(target["kd"])

        token = uuid.uuid4().hex
        original_path = f"/tmp/robot_bridge_gains_{token}_original.yaml"
        candidate_path = f"/tmp/robot_bridge_gains_{token}_candidate.yaml"
        try:
            self._write_yaml(original_path, original_params)
            self._write_yaml(candidate_path, candidate_params)
        except Exception:
            self._remove_files(original_path, candidate_path)
            raise

        disrupted = False
        try:
            disrupted = True
            self._ros2("control", "set_controller_state", self.controller, "inactive",
                       "-c", self.manager)
            self._ros2("control", "unload_controller", self.controller, "-c", self.manager)
            self._load(candidate_path)
            self._clear_parameter_file()
            verified = self._verify(target)
            self._last_status = verified
            logger.info(
                "Controller gains applied: kp=%s%% kd=%s%%",
                verified["percent"]["kp"], verified["percent"]["kd"],
            )
            return verified
        except Exception as apply_error:
            if not disrupted:
                raise
            try:
                self._rollback(original_path, self._extract_gains(original_params))
            except Exception as rollback_error:
                self._fault = (
                    f"controller gain reconfiguration failed ({apply_error}); "
                    f"automatic rollback also failed ({rollback_error})"
                )
                logger.critical(self._fault)
                raise ControllerGainFault(self._fault) from rollback_error
            raise ControllerGainError(
                f"controller gain reconfiguration failed; original gains restored: {apply_error}"
            ) from apply_error
        finally:
            # ``ros2 control load_controller ... <param_file>`` stores the path
            # on controller_manager.  Never leave it pointing at a file that
            # this transaction is about to delete.
            self._clear_parameter_file_optional()
            self._remove_files(original_path, candidate_path)

    def _rollback(self, original_path: str, original: Dict[str, list[float]]) -> None:
        # Depending on where the failure occurred, the candidate controller may
        # be active, inactive, or absent.  These two cleanup calls are best effort.
        self._ros2_optional("control", "set_controller_state", self.controller, "inactive",
                            "-c", self.manager)
        self._ros2_optional("control", "unload_controller", self.controller,
                            "-c", self.manager)
        self._load(original_path)
        self._clear_parameter_file()
        restored = self._verify(original)
        self._last_status = restored
        logger.warning("Controller gain reconfiguration rolled back successfully")

    def _load(self, param_file: str) -> None:
        self._ros2(
            "control", "load_controller", self.controller, param_file,
            "--set-state", "active", "-c", self.manager,
        )

    def _clear_parameter_file(self) -> None:
        self._ros2(
            "param", "set", self.manager,
            f"{self.controller}.params_file", "[]",
        )

    def _clear_parameter_file_optional(self) -> None:
        try:
            self._clear_parameter_file()
        except ControllerGainError as exc:
            logger.warning("Could not clear controller params_file reference: %s", exc)

    def _verify(self, expected: Dict[str, list[float]]) -> Dict[str, Any]:
        state = self._controller_state()
        if state != "active":
            raise ControllerGainError(f"controller verification found state={state!r}, expected active")
        actual = self._extract_gains(self._dump_parameters())
        for name in ("kp", "kd"):
            if any(abs(a - b) > 1e-8 for a, b in zip(actual[name], expected[name])):
                raise ControllerGainError(f"{name} read-back does not match requested values")
        return self._build_status(actual, state)

    def _build_status(self, current: Dict[str, list[float]], state: str) -> Dict[str, Any]:
        percentages = {
            name: uniform_percent(current[name], self.baseline[name])
            for name in ("kp", "kd")
        }
        return {
            **self._static_status(),
            "current": {name: list(current[name]) for name in ("kp", "kd")},
            "percent": percentages,
            "custom": {name: percentages[name] is None for name in ("kp", "kd")},
            "controller_state": state,
            "fault": None,
        }

    def _static_status(self) -> Dict[str, Any]:
        return {
            "controller": self.controller,
            "baseline": {name: list(values) for name, values in self.baseline.items()},
            "range_percent": [self.min_percent, self.max_percent],
            "steps_percent": list(self.steps),
            "reload_required": True,
            "current": None,
            "percent": {"kp": None, "kd": None},
            "custom": {"kp": True, "kd": True},
            "controller_state": "unknown",
            "fault": None,
        }

    def _dump_parameters(self) -> Dict[str, Any]:
        output = self._ros2("param", "dump", self.node, "--no-daemon")
        try:
            data = yaml.safe_load(output)
        except yaml.YAMLError as exc:
            raise ControllerGainError(f"cannot parse controller parameter dump: {exc}") from exc
        if not isinstance(data, dict):
            raise ControllerGainError("controller parameter dump is empty or invalid")
        self._parameter_dict(data)  # validate the expected shape now
        return data

    def _parameter_dict(self, dump: Dict[str, Any]) -> Dict[str, Any]:
        candidates = (self.node, self.node.lstrip("/"), f"/{self.controller}", self.controller)
        node_data = next((dump[key] for key in candidates if key in dump), None)
        if not isinstance(node_data, dict) or not isinstance(node_data.get("ros__parameters"), dict):
            raise ControllerGainError(f"parameter dump does not contain node {self.node}")
        return node_data["ros__parameters"]

    def _extract_gains(self, dump: Dict[str, Any]) -> Dict[str, list[float]]:
        params = self._parameter_dict(dump)
        return {
            "kp": _as_gain_array(params.get("joint_stiffness"), "joint_stiffness"),
            "kd": _as_gain_array(params.get("joint_damping"), "joint_damping"),
        }

    def _controller_state(self) -> str:
        output = _ANSI_RE.sub("", self._ros2(
            "control", "list_controllers", "-c", self.manager,
        ))
        pattern = re.compile(
            rf"(?m)^\s*{re.escape(self.controller)}\s+.*?\s+"
            r"(active|inactive|unconfigured|finalized)\s*$"
        )
        match = pattern.search(output)
        return match.group(1) if match else "unloaded"

    def _write_yaml(self, path: str, data: Dict[str, Any]) -> None:
        payload = yaml.safe_dump(data, sort_keys=False)
        self._run(
            ["docker", "exec", "-i", self.container, "bash", "-c",
             f"umask 077; cat > {shlex.quote(path)}"],
            input=payload,
        )

    def _remove_files(self, *paths: str) -> None:
        try:
            self._run(["docker", "exec", self.container, "rm", "-f", *paths])
        except Exception as exc:
            logger.warning("Could not remove temporary gain parameter files: %s", exc)

    def _ros2(self, *args: str) -> str:
        inner = (
            "source /opt/ros/*/setup.bash 2>/dev/null; "
            "source /opt/xr/bot/setup.bash 2>/dev/null; "
            f"exec ros2 {shlex.join(args)}"
        )
        return self._run(["docker", "exec", self.container, "bash", "-lc", inner]).stdout

    def _ros2_optional(self, *args: str) -> None:
        try:
            self._ros2(*args)
        except ControllerGainError:
            pass

    def _run(self, command: list[str], *, input: Optional[str] = None) -> subprocess.CompletedProcess:
        try:
            result = self._runner(
                command,
                input=input,
                text=True,
                capture_output=True,
                timeout=30,
            )
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ControllerGainError(f"command failed: {exc}") from exc
        if result.returncode != 0:
            streams = []
            if result.stdout and result.stdout.strip():
                streams.append(f"stdout: {result.stdout.strip()}")
            if result.stderr and result.stderr.strip():
                streams.append(f"stderr: {result.stderr.strip()}")
            detail = "; ".join(streams) or "unknown error"
            raise ControllerGainError(f"command exited {result.returncode}: {detail}")
        return result
