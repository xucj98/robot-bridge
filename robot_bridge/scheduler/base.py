"""Scheduler base class.

The scheduler orchestrates communication between a policy server and a
robot server.  It runs a loop:

  1. build_obs_request → get_obs  → robot_server
  2. build_policy_obs from robot obs
  3. infer    → policy_server
  4. build_act_request from policy output
  5. execute  → robot_server
  6. repeat

The base class handles the transport connections, the main loop,
keyboard listener lifecycle, and logging.  Subclasses implement the
policy-specific logic: how to build the obs request, the policy input,
and the execute request.

Subclass interface (per-iteration hooks)::

    def init_state(self)
        Called after transport connections are established.  Initialise
        any internal state (queues, history, norm_stats, etc.).  Also
        re-invoked by run_iteration on an episode boundary (see below).

    def build_obs_request(self) -> dict
        Build the ``get_obs`` request dict specifying which timestamped
        fields to query and optional ``wait_condition``.

    def build_policy_obs(self, robot_obs: dict) -> dict
        Convert a robot observation into the policy input dict.

    def build_act_request(self, policy_result: dict, robot_obs: dict) -> dict
        Build the ``execute`` request dict from policy output, including
        ``actions`` and ``blocking``.

    def setup_keyboard_handlers(self, kl: KeyboardListener)
        Register key bindings on the keyboard listener.  Default does
        nothing.  Override to add interactive controls (e.g. single-step,
        recording toggle).

Lifecycle hooks (override with super() to own extra resources —
the takeover scheduler adds its UDP listener and master client)::

    _startup() / _shutdown()
        Shared runtime setup/teardown around the loop.

    _loop_step() -> bool
        One iteration plus bookkeeping (retry backoff, iteration count,
        debug_iterations).  Mode-machine subclasses call this from
        their own run() loop instead of duplicating it.

Control-plane extension points (consumed by ControlServer)::

    get_status() / control_actions() / log_clients()
        Status snapshot, named UI actions, and remote get_log targets.
        Extend (with super()) in subclasses.

Data-source status protocol: a robot obs may carry
``offline_dataset_status`` — ``"ep_init"`` makes run_iteration re-call
``init_state()`` (episode boundary), ``"dataset_done"`` stops the loop.
Only the offline controller emits it today.
"""

import logging
import re
import threading
import time
from datetime import datetime
from typing import Any, Dict, Optional
from uuid import uuid4
from collections import deque

from robot_bridge.transport import WebSocketClient
from robot_bridge.utils.keyboard import KeyboardListener

logger = logging.getLogger(__name__)

# Episode-name parts: unicode word chars (data collectors type Chinese
# names) and '-' survive; everything else (spaces, '/', '.', ...)
# becomes '-'.  '@' is the reserved field separator.
_NAME_UNSAFE = re.compile(r"[^\w\-]")


def _sanitize_name_part(text: str) -> str:
    return _NAME_UNSAFE.sub("-", text.strip()).strip("-")


class SchedulerBase:
    """Abstract synchronous scheduler.

    Args:
        policy_url: WebSocket URL of the policy server.
        robot_url: WebSocket URL of the robot server.
        debug_iterations: Number of iterations before stopping (0 = run forever).
        control_port: Control UI / API port (None = disabled).
        cli_overrides: Param names given via ``--overrides params.*`` on
            the command line; see ``resolve_param``.
    """

    def __init__(
        self,
        policy_url: str,
        robot_url: str,
        debug_iterations: int = 0,
        control_port: int = None,
        cli_overrides=(),
    ):
        self._debug_iterations = debug_iterations
        self._control_port = control_port
        # Param names that came from --overrides on the command line —
        # the operator's explicit one-off intent, see resolve_param.
        self._cli_overrides = frozenset(cli_overrides or ())
        self._control_server = None
        self._iteration = 0
        self._controller_gain_lock = threading.Lock()
        self._controller_gain_busy = False
        self._controller_gain_last: Optional[Dict[str, Any]] = None
        self._controller_gain_fault: Optional[str] = None
        # Data collector name, stamped into recording episode names
        # (set from the control UI; empty = default episode naming).
        self._person = ""

        self._policy_client = WebSocketClient(url=policy_url)
        self._robot_client = WebSocketClient(url=robot_url)

        self._keyboard: KeyboardListener | None = None
        self._recording = False
        self._recording_lock = threading.RLock()
        self._recording_info = {}
        self._recording_busy = False
        self._recording_thread = None
        self._recording_history = deque(maxlen=32)

        logger.info(
            "Connected to policy_server (%s) and robot_server (%s)",
            policy_url, robot_url,
        )

        self._policy_meta = self._fetch_policy_metadata()
        self._robot_capabilities = self._fetch_robot_capabilities()

        self.init_state()

    def _fetch_policy_metadata(self) -> Dict[str, Any]:
        """Query the policy server for training-time metadata.

        Returns ``{}`` if the policy server has no metadata (e.g. mock
        backend or an older server without get_metadata support).
        """
        try:
            resp = self._policy_client.call({"cmd": "get_metadata"})
        except Exception as e:
            logger.warning("get_metadata failed: %s", e)
            return {}
        if resp.get("status") != "ok":
            logger.warning("get_metadata not supported by policy server: %s", resp)
            return {}
        meta = resp.get("metadata") or {}
        if meta:
            logger.info("Policy metadata: %s", meta)
        return meta

    def _fetch_robot_capabilities(self) -> Dict[str, Any]:
        """Discover optional robot controls; older servers safely expose none."""
        try:
            resp = self._robot_client.call({"cmd": "capabilities"})
        except Exception as e:
            logger.warning("robot capabilities query failed: %s", e)
            return {}
        if resp.get("status") != "ok":
            logger.info("robot capabilities unavailable: %s", resp)
            return {}
        return dict(resp.get("capabilities") or {})

    def resolve_param(self, name: str, config_value):
        """Resolve a model-structure parameter: CLI override > metadata > yaml.

        The checkpoint metadata is the source of truth, so it beats a
        (possibly stale) yaml value with a warning.  A ``--overrides``
        value on the command line is the operator's explicit one-off
        intent and wins over everything (logged when it conflicts with
        metadata).  Yaml is authoritative only for sources without
        metadata (legacy checkpoints, mock).

        There is deliberately no fallback default: guessing a
        model-structure parameter would silently feed the model a
        wrong-shaped input — missing everywhere must fail loudly.
        """
        meta_value = self._policy_meta.get(name)
        if name in self._cli_overrides and config_value is not None:
            if meta_value is not None and config_value != meta_value:
                logger.warning(
                    "CLI override %s=%r takes precedence over checkpoint "
                    "metadata %r.",
                    name, config_value, meta_value,
                )
            return config_value
        if meta_value is not None:
            if config_value is not None and config_value != meta_value:
                logger.warning(
                    "Config %s=%r differs from checkpoint metadata %r — "
                    "using the metadata value (use --overrides to force).",
                    name, config_value, meta_value,
                )
            return meta_value
        if config_value is not None:
            return config_value
        raise ValueError(
            f"Parameter {name!r} not in scheduler config and policy server "
            "provided no metadata for it."
        )

    def resolve_image_format(self, image_format):
        """Inject per-camera training resolutions from policy metadata.

        The LeRobot conversion resizes each camera stream to the
        training resolution WITHOUT preserving aspect ratio (e.g. a
        16:9 face view stretched to 320x240); the policy's own input
        transform then does an aspect-preserving pad-resize.  To
        reproduce the training-time pixels, the robot must apply the
        same per-camera stretch, so the metadata resolutions override
        any configured size (with a warning on conflict).

        Returns the (possibly new) image_format dict; unchanged when
        the checkpoint metadata has no ``image_resolutions`` (legacy
        checkpoints — set ``size`` manually in the scheduler config
        to match the training resolution).
        """
        resolutions = self._policy_meta.get("image_resolutions")
        if not resolutions:
            return image_format
        sizes = {name: [int(hw[0]), int(hw[1])] for name, hw in resolutions.items()}
        fmt = dict(image_format) if image_format is not None else {}
        configured = fmt.get("size")
        if configured is not None and configured != sizes:
            logger.warning(
                "Config image size %s differs from the checkpoint's training "
                "resolutions %s — using the checkpoint values.",
                configured, sizes,
            )
        fmt["size"] = sizes
        return fmt

    # ------------------------------------------------------------------
    # Subclass interface
    # ------------------------------------------------------------------
    def init_state(self):
        """Initialise policy-specific state.  Override in subclass."""
        pass

    def build_obs_request(self) -> Dict[str, Any]:
        """Build the ``get_obs`` request dict.

        Specifies which timestamped fields to query and optional
        ``wait_condition``.  Override to customise.  Default returns
        the latest frame of slave_state and images.
        """
        return {
            "cmd": "get_obs",
            "slave_state_ts": [0.0],
            "image_ts": [0.0],
        }

    def build_policy_obs(self, robot_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Convert robot observation into policy input dict.

        If the robot server returned JPEG-encoded images (list[bytes]),
        the subclass is responsible for decoding them back to ndarray
        via ``robot_bridge.utils.image.decode_jpeg`` before
        passing to the policy server.
        """
        raise NotImplementedError

    def build_act_request(self, policy_result: Dict[str, Any], robot_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Build the execute request from policy output.

        Returns the full request dict to send to the robot server,
        including ``cmd``, ``actions``, and ``blocking``.

        Returns:
            e.g. ``{"cmd": "execute", "actions": {"arms": (N, 14)},
            "blocking": True}``.
        """
        raise NotImplementedError

    def after_execute(self, act_req: Dict[str, Any]):
        """Hook called after a successful robot ``execute`` (step 5).

        Default no-op.  The takeover scheduler overrides this to
        mirror the executed chunk to the master arm (follow).  Runs
        only for chunks the robot accepted — dropped chunks
        (``build_act_request`` returning None) and failed executes
        never reach it.
        """
        pass

    def setup_keyboard_handlers(self, kl: KeyboardListener):
        """Register key bindings on the keyboard listener.

        Default does nothing.  Override in subclass to add interactive
        controls such as single-step toggle, recording toggle, etc.
        """
        pass

    # ------------------------------------------------------------------
    # Control plane (web UI / remote clients)
    # ------------------------------------------------------------------
    def get_status(self) -> Dict[str, Any]:
        """Status snapshot for the control UI.  Extend in subclass."""
        return {
            "scheduler": type(self).__name__,
            "iteration": self._iteration,
            "recording": self._is_recording(),
            "recording_info": self._recording_snapshot(),
            "recording_history": self._recording_history_snapshot(),
            "person": self._person,
            "model_name": self._model_name(),
            "actions": sorted(self.control_actions().keys()),
            "robot_capabilities": dict(self._robot_capabilities),
            "controller_gain_busy": self._controller_gain_busy,
            "controller_gains": self._controller_gain_last,
            "controller_gain_fault": self._controller_gain_fault,
        }

    def control_actions(self) -> Dict[str, Any]:
        """Named actions invokable from the control UI.

        Maps action name to a callable taking an args dict.  These
        must be the same methods the keyboard shortcuts call, so both
        interfaces drive one code path.  Extend in subclass.
        """
        actions = {
            "toggle_recording": lambda args: self._toggle_recording(),
            "set_person": lambda args: self._set_person(str(args.get("person", ""))),
        }
        if self._robot_capabilities.get("robot_pose"):
            actions.update({
                "get_robot_pose": lambda args: self._get_robot_pose(),
                "set_robot_pose": lambda args: self._set_robot_pose(args),
            })
        if self._robot_capabilities.get("controller_gains"):
            actions.update({
                "get_controller_gains": lambda args: self._get_controller_gains(),
                "adjust_controller_gains": lambda args: self._adjust_controller_gains(args),
                "reset_controller_gains": lambda args: self._reset_controller_gains(),
            })
        return actions

    def _pose_control_safe(self) -> None:
        """Reject posture changes while an action source can still command arms."""
        status = self.get_status()
        if status.get("modes") is not None:
            if status.get("mode") != "idle" or status.get("pending_mode") is not None:
                raise RuntimeError("请先切换到“空闲”并等待模式切换完成")
        elif status.get("single_step") is not True:
            raise RuntimeError("请先开启单步模式，使动作执行暂停")

    def _get_robot_pose(self) -> Dict[str, Any]:
        resp = self._robot_client.call({"cmd": "get_robot_pose"})
        if resp.get("status") != "ok":
            raise RuntimeError(str(resp.get("message", resp)))
        return resp

    def _set_robot_pose(self, args: Dict[str, Any]) -> Dict[str, Any]:
        self._pose_control_safe()
        resp = self._robot_client.call({
            "cmd": "set_robot_pose",
            "lift": args.get("lift"),
            "head_yaw": args.get("head_yaw"),
            "head_pitch": args.get("head_pitch"),
        })
        if resp.get("status") != "ok":
            raise RuntimeError(str(resp.get("message", resp)))
        return resp

    def _get_controller_gains(self) -> Dict[str, Any]:
        resp = self._robot_client.call({"cmd": "get_controller_gains"})
        if resp.get("status") != "ok":
            raise RuntimeError(str(resp.get("message", resp)))
        self._controller_gain_last = dict(resp["gains"])
        self._controller_gain_fault = self._controller_gain_last.get("fault")
        return resp

    def _controller_gain_control_safe(self) -> None:
        """Require a stable takeover idle state for hazardous controller reloads."""
        status = self.get_status()
        if status.get("modes") is None:
            raise RuntimeError("Kp/Kd 调节只允许在具有 idle 模式的控制界面中进行")
        if status.get("mode") != "idle" or status.get("pending_mode") is not None:
            raise RuntimeError("请先切换到“空闲”并等待模式切换完成")

    def _run_controller_gain_change(self, request: Dict[str, Any]) -> Dict[str, Any]:
        if not self._controller_gain_lock.acquire(blocking=False):
            raise RuntimeError("Kp/Kd 控制器正在重配置，请等待完成")
        self._controller_gain_busy = True
        try:
            self._controller_gain_control_safe()
            clear_resp = self._robot_client.call({"cmd": "clear_actions"})
            if clear_resp.get("status") != "ok":
                raise RuntimeError(str(clear_resp.get("message", clear_resp)))
            idle_resp = self._robot_client.call({"cmd": "is_idle"})
            if idle_resp.get("status") != "ok" or not idle_resp.get("idle"):
                raise RuntimeError("从臂动作队列尚未清空，拒绝重配置 Kp/Kd")
            resp = self._robot_client.call(request)
            if resp.get("status") != "ok":
                if resp.get("gains"):
                    self._controller_gain_last = dict(resp["gains"])
                    self._controller_gain_fault = self._controller_gain_last.get("fault")
                raise RuntimeError(str(resp.get("message", resp)))
            self._controller_gain_last = dict(resp["gains"])
            self._controller_gain_fault = self._controller_gain_last.get("fault")
            return resp
        finally:
            self._controller_gain_busy = False
            self._controller_gain_lock.release()

    def _adjust_controller_gains(self, args: Dict[str, Any]) -> Dict[str, Any]:
        return self._run_controller_gain_change({
            "cmd": "adjust_controller_gains",
            "gain": args.get("gain"),
            "delta_percent": args.get("delta_percent"),
        })

    def _reset_controller_gains(self) -> Dict[str, Any]:
        return self._run_controller_gain_change({"cmd": "reset_controller_gains"})

    def _set_person(self, person: str):
        self._person = _sanitize_name_part(person)[:64]
        logger.info("Recording person → %r", self._person)

    def log_clients(self) -> Dict[str, Any]:
        """Transport clients usable as remote ``get_log`` targets.

        Extend in subclass to expose extra servers (e.g. the takeover
        scheduler adds its master client).
        """
        return {"policy": self._policy_client, "robot": self._robot_client}

    def _start_control(self):
        if self._control_port is None:
            return
        from robot_bridge.scheduler.control import ControlServer
        self._control_server = ControlServer(self, port=self._control_port)
        self._control_server.start()

    def _stop_control(self):
        if self._control_server is not None:
            self._control_server.stop()
            self._control_server = None

    # ------------------------------------------------------------------
    # Recording helpers (used by subclass keyboard handlers)
    # ------------------------------------------------------------------
    def _toggle_recording(self):
        """Toggle recording on the robot server.

        Runs start/stop_recording in a background thread so the
        scheduler loop is not blocked (stop_recording can take ~10s).
        Uses a lock to prevent concurrent toggles.
        """
        with self._recording_lock:
            if self._recording_busy:
                raise RuntimeError("recording start/stop is still in progress")
            self._recording_busy = True
            if not self._recording:
                self._recording = True
                self._recording_info = {"id": uuid4().hex, "state": "starting",
                    "started_at": time.time(), "clock": "scheduler_unix", "error": None}
                target = self._do_start_recording
            else:
                self._recording_info.update(state="stopping", stopped_at=time.time(), error=None)
                target = self._do_stop_recording
            self._recording_thread = threading.Thread(target=target, daemon=True)
            self._recording_thread.start()
            return {"accepted": True, "recording": self._recording,
                    "recording_info": self._recording_snapshot()}

    def _recording_snapshot(self):
        with self._recording_lock:
            return {**self._recording_info, "busy": self._recording_busy}

    def _recording_history_snapshot(self):
        with self._recording_lock:
            return [dict(info) for info in self._recording_history]

    def _model_name(self) -> str:
        """Short model identifier for episode names.

        Derived from the checkpoint dir exposed in the policy
        metadata: the last two path components — ``<run>/<step>`` in
        the model-store layout — joined with '-'.
        """
        policy_dir = self._policy_meta.get("policy_dir")
        if not policy_dir:
            return "unknown-model"
        parts = [p for p in str(policy_dir).replace("\\", "/").split("/") if p]
        return _sanitize_name_part("-".join(parts[-2:])) or "unknown-model"

    def _episode_name(self) -> Optional[str]:
        """``<person>@<model-name>@YYYY_MM_DD_hh_mm_ss`` when a person
        is set; None keeps the robot's default episode naming."""
        if not self._person:
            return None
        ts = datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
        return f"{self._person}@{self._model_name()}@{ts}"

    def _set_action_source(self, source: str):
        """Tell the robot where its actions come from.

        The robot publishes it as ``/robot_bridge/action_source``, which
        the recorder captures, so every recorded frame carries its
        provenance (autonomous vs human takeover).  Telemetry only: a
        failure is logged, never raised — it must not break a run.
        """
        try:
            resp = self._robot_client.call(
                {"cmd": "set_action_source", "source": source}
            )
            if resp.get("status") != "ok":
                logger.warning("set_action_source(%s) failed: %s", source, resp)
        except Exception as e:
            logger.warning("set_action_source(%s) error: %s", source, e)

    def _do_start_recording(self):
        try:
            req: Dict[str, Any] = {"cmd": "start_recording"}
            episode_name = self._episode_name()
            if episode_name is not None:
                req["episode_name"] = episode_name
            resp = self._robot_client.call(req)
            if resp.get("status") == "ok":
                with self._recording_lock:
                    self._recording = True
                    self._recording_info.update(state="recording", episode_dir=resp.get("episode_dir"),
                        start_confirmed_at=time.time(), episode_name=episode_name)
                logger.info("Recording started: %s", resp.get("episode_dir"))
            else:
                raise RuntimeError(f"start_recording failed: {resp}")
        except Exception as exc:
            logger.exception("start_recording error")
            with self._recording_lock:
                self._recording = False
                self._recording_info.update(state="failed", stopped_at=time.time(), error=str(exc))
        finally:
            with self._recording_lock:
                self._recording_busy = False
                if self._recording_info.get("state") == "failed":
                    self._recording_history.append(dict(self._recording_info))

    def _do_stop_recording(self):
        try:
            resp = self._robot_client.call({"cmd": "stop_recording"})
            if resp.get("status") == "ok":
                with self._recording_lock:
                    self._recording = False
                    self._recording_info.update(state="stopped", stop_confirmed_at=time.time(),
                        episode_dir=resp.get("episode_dir"), archive=resp.get("archive"), duration=resp.get("duration"))
                logger.info(
                    "Recording stopped: %s duration=%.1fs",
                    resp.get("archive") or resp.get("episode_dir"),
                    resp.get("duration", 0),
                )
            else:
                raise RuntimeError(f"stop_recording failed: {resp}")
        except Exception as exc:
            logger.exception("stop_recording error")
            with self._recording_lock:
                self._recording_info.update(state="recording", error=str(exc))
                self._recording_info.pop("stopped_at", None)
        finally:
            with self._recording_lock:
                self._recording_busy = False
                if self._recording_info.get("state") == "stopped":
                    self._recording_history.append(dict(self._recording_info))

    def _is_recording(self):
        if not hasattr(self, "_recording"):
            return False
        return self._recording

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run_iteration(self) -> str:
        """One obs → infer → act cycle.

        Shared by the plain run loop and mode-machine subclasses
        (takeover schedulers call this only while in autonomous mode).

        Returns:
            "ok"    — cycle completed, actions queued.
            "skip"  — the subclass dropped this chunk (build_act_request
                      returned None, e.g. a pipeline reset is pending).
            "retry" — retryable failure (already logged); caller should
                      back off briefly.
            "stop"  — the data source is exhausted; stop the loop.
        """
        t0 = time.time()

        # 1. Get observation from robot
        obs_req = self.build_obs_request()
        t_obs = time.time()
        resp = self._robot_client.call(obs_req)
        t_obs_end = time.time()
        if resp.get("status") != "ok":
            logger.error("get_obs failed: %s", resp)
            return "retry"

        robot_obs = resp["obs"]

        # Handle offline dataset controller status (optional)
        ds_status = robot_obs.get("offline_dataset_status")
        if ds_status is not None:
            if ds_status == "dataset_done":
                logger.info("Dataset exhausted, stopping.")
                return "stop"
            if ds_status == "ep_init":
                logger.info("Episode boundary detected, reinitializing scheduler state.")
                self.init_state()

        # 2. Build policy input
        policy_obs = self.build_policy_obs(robot_obs)

        # 3. Infer.  The cmd is transport protocol, not policy input —
        # the base adds it so build_policy_obs stays a pure converter.
        t_infer = time.time()
        policy_result = self._policy_client.call({"cmd": "infer", **policy_obs})
        t_infer_end = time.time()

        if policy_result.get("status") != "ok":
            logger.error("Policy inference failed: %s", policy_result.get("error"))
            return "retry"

        # 4. Execute actions.  None = the subclass dropped this chunk
        # (e.g. a pipeline reset was requested while the chunk was
        # being computed).
        act_req = self.build_act_request(policy_result, robot_obs)
        if act_req is None:
            return "skip"
        t_exec = time.time()
        resp = self._robot_client.call(act_req)
        t_exec_end = time.time()
        if resp.get("status") != "ok":
            logger.error("execute failed: %s", resp)
            return "retry"

        self.after_execute(act_req)

        elapsed = time.time() - t0
        logger.debug(
            "iter=%d  obs=%.3fs  infer=%.3fs  exec=%.3fs  total=%.3fs  shape=%s",
            self._iteration + 1,
            t_obs_end - t_obs,
            t_infer_end - t_infer,
            t_exec_end - t_exec,
            elapsed,
            {k: v.shape for k, v in act_req.get("actions", {}).items()},
        )
        return "ok"

    def _startup(self):
        """Start the shared runtime: keyboard listener and control server.

        Subclasses that own extra runtime resources (UDP listeners,
        extra clients) override this and ``_shutdown``, calling super().
        """
        self._keyboard = KeyboardListener()
        self.setup_keyboard_handlers(self._keyboard)
        self._keyboard.start()
        self._start_control()
        # This scheduler is a plain policy loop: everything it executes
        # is autonomous.  Mode-machine subclasses declare their own.
        self._set_action_source("autonomous")

    def _shutdown(self):
        """Tear down the shared runtime and close the transport clients.

        Called from ``run()``'s finally block.  Subclass overrides
        should release their own resources first, then call super().
        """
        self._stop_control()
        if self._keyboard is not None:
            self._keyboard.stop()
        # Finish an in-flight transition before closing the RPC connection or
        # sending another stop. Archiving may take several seconds.
        if self._recording_thread is not None:
            self._recording_thread.join()
        # Stop recording if still active
        if self._is_recording():
            logger.info("Stopping recording before shutdown...")
            with self._recording_lock:
                self._recording_info.update(state="stopping", stopped_at=time.time())
            self._do_stop_recording()
        self._robot_client.close()
        self._policy_client.close()
        logger.info("Scheduler stopped.")

    def _loop_step(self) -> bool:
        """Run one iteration with the shared bookkeeping.

        Handles the ``run_iteration`` result (retry backoff, skip),
        counts iterations, and enforces ``debug_iterations``.  Shared
        by the plain ``run()`` loop and mode-machine subclasses (the
        takeover scheduler calls this from its autonomous branch).

        Returns:
            False when the loop should stop, True otherwise.
        """
        result = self.run_iteration()
        if result == "stop":
            return False
        if result == "retry":
            time.sleep(0.1)
            return True
        if result == "skip":
            return True
        self._iteration += 1
        if self._debug_iterations > 0 and self._iteration >= self._debug_iterations:
            logger.info("Reached %d iterations, stopping.", self._debug_iterations)
            return False
        return True

    def run(self):
        self._startup()
        logger.info("Starting scheduler loop")
        try:
            while self._loop_step():
                pass
        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
        finally:
            self._shutdown()
