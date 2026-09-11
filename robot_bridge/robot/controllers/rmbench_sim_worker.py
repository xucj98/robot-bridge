"""Python 3.10 RMBench worker behind the Python 3.11 bridge proxy."""

import copy
import hashlib
import importlib
import json
import os
import subprocess
import sys
import time
import traceback
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from robot_bridge.robot.controllers.rmbench_rpc import read_frame, write_frame

CAMERA_NAMES = ("head_camera", "left_camera", "right_camera")


def _merge_dict(target: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(target.get(key), dict):
            _merge_dict(target[key], value)
        else:
            target[key] = copy.deepcopy(value)
    return target


def _safe_exception(exc: BaseException) -> dict[str, str]:
    return {"type": type(exc).__name__, "message": str(exc)}


def _fallback_diagnostics(reason: str) -> dict[str, Any]:
    return {
        "success": False,
        "primary_failure_reason": "preflight_rejected",
        "conditions": {},
        "metrics": {"episode_length": 0},
        "reason": reason,
    }


class _WorkerTimeline:
    """Best-effort JSONL evidence written only for an enabled diagnostic run."""

    def __init__(self, path: str | None):
        self._handle = None
        self._sequence = 0
        if not path:
            return
        try:
            trace_path = Path(path).expanduser().resolve()
            trace_path.parent.mkdir(parents=True, exist_ok=True)
            self._handle = trace_path.open("a", encoding="utf-8")
        except OSError as exc:
            print(f"RMBench worker timeline disabled: {exc}", file=sys.stderr)

    def emit(self, event: str, details: dict[str, Any]) -> None:
        if self._handle is None:
            return
        try:
            self._sequence += 1
            self._handle.write(json.dumps({
                "schema_version": 1,
                "sequence": self._sequence,
                "event": event,
                "wall_time_ns": time.time_ns(),
                "monotonic_ns": time.monotonic_ns(),
                **details,
            }, ensure_ascii=False, sort_keys=True, default=str) + "\n")
            self._handle.flush()
        except OSError:
            # A timeline must never turn a diagnostic I/O problem into a
            # controller failure.  The stderr log remains the fallback.
            self.close()

    def close(self) -> None:
        if self._handle is not None:
            self._handle.close()
            self._handle = None


class RMBenchSimWorker:
    """Own an RMBench environment and advance its logical action queue."""

    def __init__(
        self,
        rmbench_root: str | None = None,
        env_factory: Callable[[str], Any] | None = None,
        trace: Callable[[str, dict[str, Any]], None] | None = None,
    ):
        self._root = Path(rmbench_root or os.getcwd()).resolve()
        self._env_factory = env_factory or self._create_env
        self._env = None
        self._queue: deque[np.ndarray] = deque()
        self._episode_info: dict[str, Any] = {}
        self._instruction = None
        self._task_args: dict[str, Any] = {}
        self._diagnostics = _fallback_diagnostics("episode has not been reset")
        self._status = {
            "state": "rejected",
            "terminal": True,
            "success": False,
            "failure_reason": "not_reset",
        }
        self._runtime_error: dict[str, str] | None = None
        self._trace = trace
        self._trace_request_id: int | None = None

    def set_trace_request_id(self, request_id: int | None) -> None:
        """Associate worker-local stages with the bridge RPC request id."""
        self._trace_request_id = request_id

    def _trace_event(self, event: str, **details: Any) -> None:
        if self._trace is None:
            return
        try:
            self._trace(event, {"request_id": self._trace_request_id, **details})
        except Exception:  # noqa: BLE001, S110 - diagnostics must not affect a rollout.
            pass

    def get_metadata(self) -> dict[str, Any]:
        return {
            "protocol_version": 1,
            "controller": "rmbench_sim",
            "runtime": self._runtime_metadata(),
            "observation": {
                "qpos": {
                    "shape": [14],
                    "dtype": "float32",
                    "space": "qpos",
                    "order": [
                        "left_joint_0", "left_joint_1", "left_joint_2", "left_joint_3",
                        "left_joint_4", "left_joint_5", "left_gripper",
                        "right_joint_0", "right_joint_1", "right_joint_2", "right_joint_3",
                        "right_joint_4", "right_joint_5", "right_gripper",
                    ],
                },
                "images": {
                    name: {"shape": [None, None, 3], "dtype": "uint8", "color": "rgb"}
                    for name in CAMERA_NAMES
                },
                "logical_step": {"dtype": "int", "source": "take_action_cnt"},
                "execution_progress": {
                    "completed": {"dtype": "int", "source": "take_action_cnt"},
                    "queued": {"dtype": "int", "source": "action queue"},
                    "unit": "policy_rows",
                },
                "episode_status": {"source": "RMBench task status"},
                "episode_done": {"dtype": "bool", "source": "episode_status.terminal"},
            },
            "action": {
                "arms": {"shape": [None, 14], "dtype": "float32", "space": "qpos"},
            },
            "capabilities": {
                "commands": ["reset", "get_obs", "execute", "clear_actions", "get_episode_status", "is_idle"],
                "wait_condition": {"action_queue_remaining": "logical action count"},
                "execution_progress": {
                    "observation": "execution_progress",
                    "completed": "completed",
                    "queued": "queued",
                    "unit": "policy_rows",
                },
                "reset": {"seed_preflight": True, "video_output_path": True},
            },
        }

    def reset(
        self,
        task: str,
        config: dict[str, Any] | None = None,
        seed: int | None = None,
        episode_id: int = 0,
        video: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        if not isinstance(task, str) or not task:
            raise ValueError("task must be a non-empty string")
        if seed is None or not isinstance(config, dict):
            raise ValueError("seed is required and config must be a dict")
        task_args = self._build_task_args(task, config)
        video = self._normalise_video(video)
        self._close_active_env()
        self._runtime_error = None
        self._instruction = None
        self._task_args = task_args

        probe_env = None
        try:
            probe_env = self._env_factory(task)
            probe_args = copy.deepcopy(task_args)
            probe_args["render_freq"] = 0
            self._setup_env(probe_env, probe_args, episode_id, seed)
            episode_info = probe_env.play_once()
            accepted = bool(probe_env.plan_success and probe_env.check_success())
            diagnostics = self._task_diagnostics(probe_env, accepted)
        except Exception as exc:  # noqa: BLE001 - baseline advances after probe errors.
            accepted, episode_info = False, {}
            diagnostics = self._task_diagnostics(probe_env, False)
            diagnostics["preflight_error"] = _safe_exception(exc)
        finally:
            self._close_env(probe_env)
        if not accepted:
            self._episode_info, self._diagnostics = episode_info or {}, diagnostics
            self._set_state("rejected", terminal=True, success=False, reason="seed_preflight_failed")
            return self._reset_response(False)

        env = probe_env
        try:
            actual_args = copy.deepcopy(task_args)
            if video["enabled"]:
                actual_args["eval_video_save_dir"] = str(Path(video["output_path"]).parent)
            else:
                actual_args.pop("eval_video_save_dir", None)
            self._task_args = actual_args
            self._setup_env(env, actual_args, episode_id, seed)
            self._instruction = self._generate_instruction(task, episode_info, actual_args)
            env.set_instruction(instruction=self._instruction)
            if video["enabled"]:
                self._start_video(env, actual_args, video["output_path"])
        except Exception as exc:
            self._episode_info = episode_info or {}
            self._mark_runtime_failure("reset_failed", exc, env)
            self._close_env(env)
            raise RuntimeError("RMBench accepted seed could not initialize") from exc

        self._env = env
        self._queue.clear()
        self._episode_info = episode_info or {}
        self._diagnostics = self._task_diagnostics(env, False)
        self._set_state("ready", terminal=False, success=False, reason=None)
        return self._reset_response(True)

    def execute(self, actions: dict[str, Any], blocking: bool = False) -> dict[str, Any]:
        self._require_active_episode()
        arms = np.asarray(actions.get("arms"), dtype=np.float32) if isinstance(actions, dict) else None
        if arms is None or arms.ndim != 2 or arms.shape[1] != 14:
            raise ValueError("actions.arms must have shape (N, 14)")
        self._refresh_terminal_state()
        if not self._status["terminal"]:
            self._queue.extend(np.ascontiguousarray(action.copy()) for action in arms)
            if blocking:
                self._drain_to(0)
        return {
            "queued": len(self._queue),
            "episode_status": self.get_episode_status(),
            "diagnostics": self._current_diagnostics(),
        }

    def get_obs(self, image_ts=None, wait_condition=None, **_unused) -> dict[str, Any]:
        observation_mode = "render" if image_ts is not None else "policy_observation"
        observation_stage = "get_obs_render" if image_ts is not None else "get_obs_policy_observation"
        self._trace_event("get_obs_enter", observation_mode=observation_mode, queued=len(self._queue))
        self._require_active_episode()
        remaining = self._remaining_from_condition(wait_condition)
        if remaining is not None:
            self._trace_event("get_obs_drain_enter", queued=len(self._queue), remaining=remaining)
            self._drain_to(remaining)
            self._trace_event("get_obs_drain_return", queued=len(self._queue), remaining=remaining)
        try:
            self._trace_event(f"{observation_stage}_enter", observation_mode=observation_mode)
            raw_obs = self._env.get_obs() if image_ts is not None else self._env.get_obs_for_policy()
            self._trace_event(f"{observation_stage}_return", observation_mode=observation_mode)
            status = self.get_episode_status()
            result = {
                "qpos": self._extract_qpos(raw_obs),
                "logical_step": self._logical_step(),
                "execution_progress": {
                    "completed": self._logical_step(),
                    "queued": len(self._queue),
                },
                "episode_status": status,
                "episode_done": status["terminal"],
                "episode_info": self._episode_info,
                "diagnostics": self._current_diagnostics(),
            }
            if image_ts is not None:
                result["images"] = self._extract_images(raw_obs)
            self._trace_event(
                "get_obs_return",
                observation_mode=observation_mode,
                logical_step=result["logical_step"],
                queued=len(self._queue),
                terminal=status["terminal"],
            )
            return result
        except Exception as exc:
            self._trace_event("get_obs_error", observation_mode=observation_mode, error=_safe_exception(exc))
            self._mark_runtime_failure("observation_error", exc)
            raise

    def get_episode_status(self) -> dict[str, Any]:
        self._refresh_terminal_state()
        return {
            **self._status,
            "logical_step": self._logical_step(),
            "step_limit": self._step_limit(),
        }

    def is_idle(self) -> bool:
        self._refresh_terminal_state()
        return not self._queue

    def clear_actions(self) -> int:
        dropped = len(self._queue)
        self._queue.clear()
        return dropped

    def shutdown(self) -> None:
        self._close_active_env()

    def failure_context(self) -> dict[str, Any]:
        return {
            "episode_status": self.get_episode_status(),
            "diagnostics": self._current_diagnostics(),
        }

    def _generate_instruction(self, task: str, episode_info: dict, args: dict) -> str:
        from description.utils.generate_episode_instructions import generate_episode_descriptions

        descriptions = generate_episode_descriptions(task, [episode_info["info"]], args["test_num"])
        instruction = str(np.random.choice(descriptions[0][args["instruction_type"]]))
        if not instruction.strip():
            raise ValueError("RMBench generated an empty instruction")
        return instruction

    def _runtime_metadata(self) -> dict[str, Any]:
        bridge = Path(__file__).resolve().parents[3]
        files = [
            Path(__file__).resolve(), Path(__file__).with_name("rmbench_rpc.py").resolve(),
            bridge / "robot_bridge/transport/codec.py",
            self._root / "description/utils/generate_episode_instructions.py",
            self._root / "envs/_base_task.py",
        ]
        locks = [bridge / "uv.lock", self._root / "docs/worktree_env/requirements-rmbench-sim.txt"]
        commits = {}
        for name, root in (("bridge", bridge), ("rmbench", self._root)):
            result = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
            )
            commits[name] = {"root": str(root), "commit": result.stdout.strip()}
        return {
            "sources": commits,
            "source_files_sha256": {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in files
            },
            "python_executable": sys.executable,
            "python_version": sys.version,
            "dependency_files_sha256": {
                str(path): hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
                for path in locks
            },
        }

    def _create_env(self, task: str):
        return getattr(importlib.import_module("envs." + task), task)()

    def _setup_env(self, env: Any, args: dict[str, Any], episode_id: int, seed: int) -> None:
        env.setup_demo(now_ep_num=int(episode_id), seed=int(seed), is_test=True, **args)

    def _build_task_args(self, task: str, config: dict[str, Any]) -> dict[str, Any]:
        task_config = config.get("task_config")
        if not isinstance(task_config, str) or not task_config:
            raise ValueError("config.task_config must be a non-empty string")
        config_dir = (self._root / "task_config").resolve()
        task_path = (config_dir / f"{task_config}.yml").resolve()
        if config_dir not in task_path.parents or not task_path.is_file():
            raise ValueError(f"unknown task config: {task_config}")
        args = yaml.safe_load(task_path.read_text(encoding="utf-8")) or {}
        overrides = config.get("overrides", {})
        if not isinstance(args, dict) or not isinstance(overrides, dict):
            raise TypeError("task config and config.overrides must be mappings")
        _merge_dict(args, overrides)
        args.setdefault("instruction_type", "unseen")
        args.setdefault("test_num", 100)
        if args["instruction_type"] not in {"seen", "unseen"}:
            raise ValueError("instruction_type must be seen or unseen")
        if type(args["test_num"]) is not int or args["test_num"] <= 0:
            raise ValueError("test_num must be a positive integer")
        embodiments = yaml.safe_load((config_dir / "_embodiment_config.yml").read_text(encoding="utf-8")) or {}
        embodiment_types = args["embodiment"]
        files = [embodiments[name]["file_path"] for name in embodiment_types]
        if any(path is None for path in files):
            raise ValueError("embodiment has no file path")
        if len(files) == 1:
            files *= 2
            args["dual_arm_embodied"] = True
        elif len(files) == 3:
            args["embodiment_dis"] = embodiment_types[2]
            files = files[:2]
            args["dual_arm_embodied"] = False
        else:
            raise ValueError("embodiment must contain one or three entries")
        for arm, file_path in zip(("left", "right"), files):
            path = Path(file_path)
            if not path.is_absolute():
                path = self._root / path
            args[f"{arm}_robot_file"] = file_path
            args[f"{arm}_embodiment_config"] = yaml.safe_load(
                (path / "config.yml").read_text(encoding="utf-8")
            )
        cameras = yaml.safe_load((config_dir / "_camera_config.yml").read_text(encoding="utf-8")) or {}
        camera = cameras[args["camera"]["head_camera_type"]]
        args.update(
            task_name=task,
            task_config=task_config,
            head_camera_h=camera["h"],
            head_camera_w=camera["w"],
            eval_mode=True,
        )
        return args

    @staticmethod
    def _normalise_video(video: dict[str, Any] | None) -> dict[str, Any]:
        video = {} if video is None else video
        if not isinstance(video, dict):
            raise TypeError("video must be a dict")
        enabled, output_path = bool(video.get("enabled", False)), video.get("output_path")
        if enabled and (not isinstance(output_path, str) or not output_path):
            raise ValueError("video.output_path is required when video is enabled")
        return {"enabled": enabled, "output_path": output_path}

    def _start_video(self, env: Any, args: dict[str, Any], output_path: str) -> None:
        path = Path(output_path).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        size = f"{int(args['head_camera_w'])}x{int(args['head_camera_h'])}"
        ffmpeg = subprocess.Popen(
            [
                "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo",
                "-pixel_format", "rgb24", "-video_size", size, "-framerate", "10",
                "-i", "-", "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "23",
                str(path),
            ],
            stdin=subprocess.PIPE,
        )
        env._set_eval_video_ffmpeg(ffmpeg)

    def _close_active_env(self) -> None:
        self._queue.clear()
        self._close_env(self._env)
        self._env = None

    @staticmethod
    def _close_env(env: Any) -> None:
        if env is None:
            return
        try:
            RMBenchSimWorker._finish_video(env)
        except Exception:  # noqa: BLE001 - still release the environment.
            traceback.print_exc(file=sys.stderr)
        try:
            env.close_env(clear_cache=False)
        except Exception:  # noqa: BLE001 - cleanup must not mask rollout failure.
            traceback.print_exc(file=sys.stderr)

    @staticmethod
    def _finish_video(env: Any) -> None:
        if env is None or getattr(env, "eval_video_ffmpeg", None) is None:
            return
        child = env.eval_video_ffmpeg
        try:
            env._del_eval_video_ffmpeg()
            returncode = child.wait()
            if returncode != 0:
                raise RuntimeError(f"ffmpeg exited with code {returncode}")
        finally:
            env.eval_video_ffmpeg = None

    def _require_active_episode(self) -> None:
        if self._env is None:
            raise RuntimeError("reset must accept an episode before this command")

    @staticmethod
    def _remaining_from_condition(wait_condition) -> int | None:
        if wait_condition is None:
            return None
        if not isinstance(wait_condition, dict) or set(wait_condition) - {"action_queue_remaining"}:
            raise ValueError("wait_condition only supports action_queue_remaining")
        remaining = wait_condition.get("action_queue_remaining")
        if remaining is None:
            return None
        remaining = int(remaining)
        if remaining < 0:
            raise ValueError("action_queue_remaining must be non-negative")
        return remaining

    def _drain_to(self, remaining: int) -> None:
        while len(self._queue) > remaining and not self._status["terminal"]:
            try:
                self._env.take_action(self._queue.popleft(), action_type="qpos")
            except Exception as exc:
                self._mark_runtime_failure("take_action_error", exc)
                raise
            if self._status["state"] == "ready":
                self._set_state("running", terminal=False, success=False, reason=None)
            self._refresh_terminal_state()
        if self._status["terminal"]:
            self._queue.clear()

    def _refresh_terminal_state(self) -> None:
        if self._env is None or self._status["terminal"]:
            return
        if bool(getattr(self._env, "eval_success", False)):
            self._set_state("success", terminal=True, success=True, reason=None)
        elif (limit := self._step_limit()) is not None and self._logical_step() >= limit:
            self._set_state("failed", terminal=True, success=False, reason="step_limit_reached")
        if self._status["terminal"]:
            self._queue.clear()
            self._diagnostics = self._task_diagnostics(self._env, self._status["success"])
            try:
                self._finish_video(self._env)
            except Exception as exc:
                task_status, task_diagnostics = self._status.copy(), self._diagnostics
                self._mark_runtime_failure("video_finalize_error", exc)
                self._diagnostics = {
                    **task_diagnostics,
                    "task_episode_status": task_status,
                    "runtime_error": self._runtime_error,
                    "video_finalize_error": self._runtime_error,
                }
                raise

    def _set_state(self, state: str, terminal: bool, success: bool, reason: str | None) -> None:
        self._status.update(state=state, terminal=terminal, success=success, failure_reason=reason)

    def _mark_runtime_failure(self, reason: str, exc: BaseException, env: Any = None) -> None:
        self._runtime_error = _safe_exception(exc)
        self._set_state("failed", terminal=True, success=False, reason=reason)
        self._queue.clear()
        self._diagnostics = self._task_diagnostics(self._env if env is None else env, False)
        self._diagnostics["runtime_error"] = self._runtime_error
        try:
            self._finish_video(self._env if env is None else env)
        except Exception as cleanup_error:  # noqa: BLE001 - preserve original runtime failure.
            self._diagnostics["video_finalize_error"] = _safe_exception(cleanup_error)

    def _logical_step(self) -> int:
        return int(getattr(self._env, "take_action_cnt", 0)) if self._env is not None else 0

    def _step_limit(self) -> int | None:
        value = getattr(self._env, "step_lim", None)
        return None if value is None else int(value)

    @staticmethod
    def _extract_qpos(raw_obs: dict[str, Any]) -> np.ndarray:
        try:
            qpos = np.asarray(raw_obs["joint_action"]["vector"], dtype=np.float32).reshape(-1)
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("RMBench observation is missing joint_action.vector") from exc
        if qpos.shape != (14,):
            raise RuntimeError(f"RMBench qpos must have shape (14,), got {qpos.shape}")
        return np.ascontiguousarray(qpos)

    @staticmethod
    def _extract_images(raw_obs: dict[str, Any]) -> dict[str, np.ndarray]:
        images = {}
        for name in CAMERA_NAMES:
            entry = raw_obs.get("observation", {}).get(name)
            image = entry.get("rgb") if isinstance(entry, dict) else entry
            array = np.asarray(image, dtype=np.uint8) if image is not None else None
            if array is None or array.ndim != 3 or array.shape[-1] != 3:
                raise RuntimeError(f"RMBench observation is missing valid {name}.rgb")
            images[name] = np.ascontiguousarray(array)
        return images

    def _current_diagnostics(self) -> dict[str, Any]:
        if self._env is not None and self._runtime_error is None:
            self._diagnostics = self._task_diagnostics(self._env, self._status["success"])
        if self._runtime_error is not None:
            self._diagnostics = {**self._diagnostics, "runtime_error": self._runtime_error}
        return self._diagnostics

    @staticmethod
    def _task_diagnostics(env: Any, success: bool) -> dict[str, Any]:
        if env is None:
            return _fallback_diagnostics("environment was not created")
        try:
            diagnostics = env.get_eval_diagnostics(success=bool(success))
            if isinstance(diagnostics, dict):
                return diagnostics
            return _fallback_diagnostics("invalid task diagnostics")
        except Exception as exc:  # noqa: BLE001 - task extensions may fail while diagnosing.
            return {"diagnostics_error": _safe_exception(exc)}

    def _reset_response(self, accepted: bool) -> dict[str, Any]:
        return {
            "accepted": accepted,
            "instruction": self._instruction,
            "task_args": self._task_args,
            "episode_info": self._episode_info,
            "episode_status": self.get_episode_status(),
            "diagnostics": self._current_diagnostics(),
        }


def _protocol_stdout():
    """Keep stdout protocol-only while RMBench/SAPIEN logs go to stderr."""
    sys.stdout.flush()
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), "wb", buffering=0)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    return protocol


def main() -> int:
    protocol = _protocol_stdout()
    timeline = _WorkerTimeline(os.environ.get("RB_RMBENCH_TRACE_PATH"))
    timeline.emit("worker_started", {"pid": os.getpid()})
    worker = RMBenchSimWorker(os.environ.get("RB_RMBENCH_ROOT"), trace=timeline.emit)
    handlers = {
        "get_metadata": worker.get_metadata,
        "reset": worker.reset,
        "execute": worker.execute,
        "get_obs": worker.get_obs,
        "get_episode_status": worker.get_episode_status,
        "is_idle": lambda: {"idle": worker.is_idle()},
        "clear_actions": lambda: {"dropped": worker.clear_actions()},
    }
    try:
        while True:
            try:
                request = read_frame(sys.stdin.buffer)
            except EOFError:
                return 0
            request_id = request.get("id")
            method = request.get("method")
            params = request.get("params", {})
            timeline.emit("worker_request_received", {"request_id": request_id, "method": method})
            worker.set_trace_request_id(request_id)
            try:
                if method == "shutdown":
                    worker.shutdown()
                    timeline.emit("worker_response_write_started", {"request_id": request_id, "method": method})
                    write_frame(protocol, {"id": request_id, "ok": True, "result": {}})
                    timeline.emit("worker_response_sent", {"request_id": request_id, "method": method})
                    return 0
                if method not in handlers or not isinstance(params, dict):
                    raise ValueError(f"unknown worker method or invalid params: {method}")
                result = handlers[method](**params)
                timeline.emit("worker_response_write_started", {"request_id": request_id, "method": method})
                write_frame(protocol, {"id": request_id, "ok": True, "result": result})
                timeline.emit("worker_response_sent", {"request_id": request_id, "method": method})
            except Exception as exc:  # noqa: BLE001 - worker errors must return a protocol frame.
                traceback.print_exc(file=sys.stderr)
                error = _safe_exception(exc)
                error.update(worker.failure_context())
                timeline.emit("worker_request_error", {
                    "request_id": request_id,
                    "method": method,
                    "error": error,
                })
                write_frame(protocol, {"id": request_id, "ok": False, "error": error})
            finally:
                worker.set_trace_request_id(None)
    finally:
        timeline.emit("worker_stopping", {"pid": os.getpid()})
        worker.shutdown()
        timeline.emit("worker_stopped", {"pid": os.getpid()})
        protocol.close()
        timeline.close()


if __name__ == "__main__":
    raise SystemExit(main())
