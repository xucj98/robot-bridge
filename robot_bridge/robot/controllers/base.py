"""Base class for robot controllers.

A controller encapsulates the robot-specific logic for collecting
observations and executing actions.  Different robots (x2robot, mock,
dataset replay) implement this interface.

The server (``robot_bridge.robot.server``) is generic and works with
any controller that implements ``RobotControllerBase``.

Wire surface:  a remote command ``{"cmd": "xxx", ...}`` is served by
the method ``handle_xxx(request) -> dict``.  The ``handle_`` prefix is
the *only* thing that makes a method remotely callable — plain methods
(``get_obs``, ``execute``, ``shutdown``, ...) are in-process API and
never exposed.  The base class provides ``handle_`` wrappers for every
command, including the request/response marshalling (ndarray
conversion, response wrapping); controllers normally override the
plain methods only.  Optional capabilities raise ``NotImplementedError``
from the plain method; the server converts that into an error response.

The observation and action formats are not fixed by this interface —
they are a contract between the scheduler and the controller.
Controllers may accept extra ``get_obs`` query parameters (e.g.
``phase_ts`` on the offline controller) as keyword-only params after
the base ones; unknown request keys fail loudly with a ``TypeError``.

Observation (timestamped query)::

    controller.get_obs(
        slave_state_ts=[-0.1, -0.08, -0.06, -0.04, -0.02, 0.0],
        master_state_ts=[0.0, 0.05, 0.1, 0.15, 0.2],
        image_ts=[0.0],
        image_format={"size": [224, 224], "encoding": "jpeg", "quality": 90},
        wait_condition={"action_queue_remaining": 0},
    )

    Returns::

        {
            "slave_state": np.ndarray,          # only if slave_state_ts was given
            "master_state": np.ndarray,         # only if master_state_ts was given
            "images": {                         # only if image_ts was given
                "face_view": ...,               # see image_format below
                "left_wrist_view": ...,
                "right_wrist_view": ...,
            },
        }

    Each ``*_ts`` parameter is optional.  If omitted, the corresponding
    field is not included in the response.  This avoids unnecessary
    data transfer (e.g. omitting ``image_ts`` saves ~0.2s/iter of
    network overhead).

    ``image_format`` controls how images are returned:

        - ``None`` (default): ``np.ndarray`` (N, H, W, 3) uint8 RGB,
          at native camera resolution.
        - ``{"encoding": "jpeg", "quality": 90}``: ``list[bytes]`` of
          JPEG-encoded data, length N.  The caller is responsible for
          decoding (e.g. via ``robot_bridge.utils.image.decode_jpeg``).
        - ``{"size": [H, W], "encoding": "jpeg", "quality": 90}``:
          images are resized to (H, W) before JPEG encoding.

    Time bases:
        - ``slave_state_ts`` / ``image_ts``: offsets relative to
          ``latest_ts`` — the latest timestamp that all relevant
          sensor buffers have reached.
        - ``master_state_ts``: offsets relative to
          ``min(latest_ts, queue_end)`` where ``queue_end`` is the
          timestamp of the last action in the execution queue.

        In async mode (queue has future actions when get_obs is
        called), ``queue_end > latest_ts`` so master and sensors
        share the same time base (``latest_ts``), matching the
        training-time alignment where slave and master states at
        each step are from the same timestamp.

        In sync mode (execute blocking, queue finished before
        get_obs), sensor streams keep advancing while the action
        queue is frozen at ``queue_end``.  Using ``queue_end`` as
        master's base (instead of ``latest_ts``) avoids clamping
        multiple history queries to the same queue tail.  This
        introduces a small time-base gap between master and sensors,
        but it is the minimal train-infer discrepancy — the
        alternative (using ``latest_ts``) would silently duplicate
        the last action across multiple history frames, which is a
        worse violation of the training distribution.

    If *wait_condition* is given, the call blocks until the condition
    is satisfied before querying and returning observations.  Currently
    supported conditions:

        ``{"action_queue_remaining": N}`` — wait until at most N queued
        command steps lie after the observation time base (t=0, the
        slowest needed stream's head).  Measured on the obs base, NOT
        wall clock: the base lags wall time by the slowest stream's
        latency, so a wall-clock count would return an observation
        that still has N + lag steps ahead of its own t=0 — silently
        inflating the effective pipeline latency and time-shifting
        every executed chunk by the lag.

    This lets the scheduler issue a single atomic request that both
    waits for the right execution moment and returns the observation,
    avoiding the timing jitter of separate polling + get_obs calls.

Action (sequence with timestamps)::

    controller.execute({
        "arms": np.ndarray,  # (N, 14) float32 — [left(7), right(7)]
    }, blocking=True)

    The controller assigns timestamps to each action step (starting
    from the current time, spaced by 1/control_hz) and pushes them
    into an internal queue.  A background execution thread consumes
    the queue, executing each action at its scheduled time.

    If *blocking* is True, the call waits until all queued actions
    have been executed before returning.  If False (default), it
    returns immediately after queueing.
"""


from typing import Any, Dict, List, Optional

import numpy as np


class RobotControllerBase:
    """Interface that all robot controllers must implement.

    Args:
        config: controller-specific params dict.  ``control_hz`` is
            read from it if present, otherwise the class attribute
            default is used.

    Attributes:
        control_hz: Execution frequency of the action execution thread.
            Real robots use the physical control rate (e.g. 200 Hz).
            Offline controllers may set a very high value to
            avoid artificial delays.
    """

    control_hz: float = 100.0

    def __init__(self, config: Dict[str, Any] = None):
        config = config or {}
        if "control_hz" in config:
            self.control_hz = config["control_hz"]

    def supports(self, name: str) -> bool:
        """True if this controller overrides the base method *name*.

        The base defines every method (so the wire surface is
        enumerable), which makes ``hasattr`` always true — overriding
        is what marks a capability as actually implemented.  Used e.g.
        by the server to open a UDP listener only for controllers that
        implement ``on_udp``.
        """
        return getattr(type(self), name, None) is not getattr(
            RobotControllerBase, name, None
        )

    # ------------------------------------------------------------------
    # Wire surface — handle_{cmd}(request) -> response dict
    #
    # These wrappers own the request/response marshalling so the server
    # stays generic and controllers only implement the plain methods.
    # ------------------------------------------------------------------
    def handle_get_obs(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Serve ``{"cmd": "get_obs", ...}``.

        All request keys except ``cmd`` are forwarded as ``get_obs``
        keyword arguments, so controller-specific extensions (e.g.
        ``phase_ts``) need no server support and a mistyped parameter
        fails loudly instead of being silently dropped.
        """
        kwargs = {k: v for k, v in request.items() if k != "cmd"}
        return {"status": "ok", "obs": self.get_obs(**kwargs)}

    def handle_execute(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Serve ``{"cmd": "execute", "actions": dict, "blocking": bool}``."""
        actions = request["actions"]
        if not isinstance(actions, dict):
            return {"status": "error", "message": "actions must be a dict"}
        actions = {k: np.asarray(v, dtype=np.float32) for k, v in actions.items()}
        self.execute(actions, blocking=bool(request.get("blocking", False)))
        return {"status": "ok", "queued": len(next(iter(actions.values())))}

    def handle_is_idle(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "ok", "idle": self.is_idle()}

    def handle_clear_actions(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "ok", "dropped": self.clear_actions()}

    def handle_set_action_source(self, request: Dict[str, Any]) -> Dict[str, Any]:
        source = request["source"]
        self.set_action_source(source)
        return {"status": "ok", "source": source}

    def handle_homing(self, request: Dict[str, Any]) -> Dict[str, Any]:
        self.homing()
        return {"status": "ok"}

    def handle_back(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "ok", "back": self.back(request["operation_id"])}

    def handle_back_status(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "ok", "back": self.back_status()}

    def handle_start_recording(self, request: Dict[str, Any]) -> Dict[str, Any]:
        episode_dir = self.start_recording(
            episode_name=request.get("episode_name"),
            record_dir=request.get("record_dir"),
        )
        return {"status": "ok", "episode_dir": episode_dir}

    def handle_stop_recording(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "ok", **self.stop_recording()}

    def handle_is_recording(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "ok", "recording": self.is_recording()}

    def handle_set_mode(self, request: Dict[str, Any]) -> Dict[str, Any]:
        self.set_mode(request["mode"])
        return {"status": "ok", "mode": request["mode"]}

    def handle_start_state_push(self, request: Dict[str, Any]) -> Dict[str, Any]:
        self.start_state_push(
            request["addr"], int(request["port"]), float(request.get("hz", 100.0))
        )
        return {"status": "ok"}

    def handle_stop_state_push(self, request: Dict[str, Any]) -> Dict[str, Any]:
        self.stop_state_push()
        return {"status": "ok"}

    def handle_configure(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Apply runtime configuration pushed by the scheduler.

        The scheduler owns deployment-level parameters (control_hz,
        policy-specific specs, ...) and pushes them via
        ``{"cmd": "configure", ...}`` at startup, so they don't need to
        be duplicated in the controller config.  Controllers keep their
        config/class defaults until configured.

        The base implementation only applies ``control_hz``.
        Controllers that cache control_hz at init time (e.g. in worker
        threads) must override this to re-apply it.
        """
        applied: Dict[str, Any] = {}
        if request.get("control_hz") is not None:
            self.control_hz = float(request["control_hz"])
            applied["control_hz"] = self.control_hz
        return {"status": "ok", "applied": applied}

    def handle_capabilities(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Report optional wire features without trying a mutating command."""
        return {
            "status": "ok",
            "capabilities": {
                "back": self.supports("back") and self.supports("back_status"),
                "robot_pose": (
                    self.supports("get_robot_pose")
                    and self.supports("set_robot_pose")
                ),
                "controller_gains": (
                    self.supports("get_controller_gains")
                    and self.supports("adjust_controller_gains")
                    and self.supports("reset_controller_gains")
                ),
            },
        }

    def handle_get_robot_pose(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "ok", "pose": self.get_robot_pose()}

    def handle_set_robot_pose(self, request: Dict[str, Any]) -> Dict[str, Any]:
        pose = self.set_robot_pose(
            lift=request.get("lift"),
            head_yaw=request.get("head_yaw"),
            head_pitch=request.get("head_pitch"),
        )
        return {"status": "ok", "pose": pose}

    def handle_get_controller_gains(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "ok", "gains": self.get_controller_gains()}

    def handle_adjust_controller_gains(self, request: Dict[str, Any]) -> Dict[str, Any]:
        gains = self.adjust_controller_gains(
            gain=request.get("gain"),
            delta_percent=request.get("delta_percent"),
        )
        return {"status": "ok", "gains": gains}

    def handle_reset_controller_gains(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "ok", "gains": self.reset_controller_gains()}

    def get_obs(
        self,
        slave_state_ts: Optional[List[float]] = None,
        master_state_ts: Optional[List[float]] = None,
        image_ts: Optional[List[float]] = None,
        image_format: Optional[Dict[str, Any]] = None,
        wait_condition: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Query observations by timestamp.

        Args:
            slave_state_ts: offsets relative to latest state timestamp.
                If None, slave_state is not included in the response.
            master_state_ts: offsets relative to min(latest_ts, queue_end).
                See module docstring for the rationale.
                If None, master_state is not included in the response.
            image_ts: offsets relative to latest state timestamp.
                If None, images are not included in the response.
            image_format: if given, controls image encoding and resize.
                See module docstring for supported options.
                If None, images are returned as raw ndarray.
            wait_condition: if given, block until the condition is
                satisfied before querying.  ``action_queue_remaining``
                is measured on the observation time base (see module
                docstring).  If None, returns immediately.

        Returns:
            Observation dict — only contains fields for which the
            corresponding ``*_ts`` parameter was provided.
        """
        raise NotImplementedError

    def execute(self, actions: Dict[str, np.ndarray], blocking: bool = False):
        """Push an action sequence into the internal execution queue.

        The controller assigns timestamps to each step (starting from
        now, spaced by 1/control_hz) and appends them to a deque.
        A background thread executes actions at their scheduled times.

        Args:
            actions: dict of named arrays, each with shape (N, ...).
                e.g. {"arms": (N, 14)}.
            blocking: if True, wait until all queued actions have been
                executed before returning.  If False, return immediately
                after queueing.
        """
        raise NotImplementedError

    def is_idle(self) -> bool:
        """Return True if all queued actions have been executed."""
        raise NotImplementedError

    def clear_actions(self) -> int:
        """Drop queued actions that have not been executed yet.

        Returns how many were dropped.  The scheduler calls this at
        every mode transition so the new mode takes effect now instead
        of after the in-flight chunk drains; the robot holds its last
        commanded target until new actions arrive.  Already-executed
        actions stay (they are the action history served as
        ``master_state``).

        Controllers with no queued future have nothing to drop; the
        default reports 0.
        """
        return 0

    def set_action_source(self, source: str):
        """Declare where the actions being executed come from.

        ``"idle"`` / ``"teleop"`` / ``"autonomous"`` — scheduler-side
        truth, published as telemetry so a recorded episode carries the
        provenance of every frame.  Controllers that do not record
        ignore it; the default is a no-op.
        """

    def get_robot_pose(self) -> Dict[str, float]:
        """Read optional whole-robot posture controls (lift/head)."""
        raise NotImplementedError("This controller does not support robot pose control")

    def set_robot_pose(self, lift, head_yaw, head_pitch) -> Dict[str, float]:
        """Set optional whole-robot posture controls (lift/head)."""
        raise NotImplementedError("This controller does not support robot pose control")

    def get_controller_gains(self) -> Dict[str, Any]:
        """Read optional runtime arm-controller Kp/Kd state."""
        raise NotImplementedError("This controller does not support controller gain tuning")

    def adjust_controller_gains(self, gain: str, delta_percent: int) -> Dict[str, Any]:
        """Adjust all arm axes by one allowed factory-baseline percentage step."""
        raise NotImplementedError("This controller does not support controller gain tuning")

    def reset_controller_gains(self) -> Dict[str, Any]:
        """Restore optional runtime arm-controller gains to factory baselines."""
        raise NotImplementedError("This controller does not support controller gain tuning")

    def start_recording(self, episode_name=None, record_dir=None) -> str:
        """Start recording a new episode.  Returns the episode directory path.

        Args:
            episode_name: Optional name for the episode.  If None,
                auto-generates ``episode_YYYYMMDD_HHMMSS``.
            record_dir: Optional directory for the recording.  If None,
                uses the controller's default.

        Not all controllers support recording.  The default
        implementation raises ``NotImplementedError``.
        """
        raise NotImplementedError("This controller does not support recording")

    def stop_recording(self) -> dict:
        """Stop recording and finalize files.

        Returns a dict with ``episode_dir`` and ``duration``, plus
        ``archive`` (path to the packed ``.tar``, or None) for
        controllers that archive finished episodes.
        Not all controllers support recording.  The default
        implementation raises ``NotImplementedError``.
        """
        raise NotImplementedError("This controller does not support recording")

    def is_recording(self) -> bool:
        """Return True if recording is in progress.

        Controllers that do not support recording return False.
        """
        return False

    def homing(self):
        """Move the robot to its home/reset pose (blocking)."""
        raise NotImplementedError

    def back(self, operation_id: str) -> Dict[str, Any]:
        """Begin optional asynchronous trajectory recovery; clear_actions cancels it."""
        raise NotImplementedError("This controller does not support back")

    def back_status(self) -> Dict[str, Any]:
        raise NotImplementedError("This controller does not support back")

    def shutdown(self):
        """Release resources (worker processes, streams, file handles).

        Called by the server on shutdown.  The default implementation
        does nothing; controllers that own threads, processes, or open
        handles must override it.
        """

    # ------------------------------------------------------------------
    # Optional methods for teleop / master arm support
    # ------------------------------------------------------------------

    def set_mode(self, mode: str):
        """Switch the controller's operating mode.

        The mode string is controller-specific.  For example, the master
        controller accepts ``"teleop"``, ``"end_pose"``, ``"idle"``.

        Not all controllers support mode switching.  The default
        implementation raises ``NotImplementedError``.
        """
        raise NotImplementedError("This controller does not support set_mode")

    def push_action(self, master_ts: float, action):
        """Push a single action with a pre-assigned timestamp (UDP teleop).

        The timestamp is in the master's clock domain; the controller
        converts it to local time via DelayEstimator.  Only the slave
        controller needs this.

        The default implementation raises ``NotImplementedError``.
        """
        raise NotImplementedError("This controller does not support push_action")

    def on_udp(self, msg: dict, addr: tuple):
        """Callback for a decoded UDP datagram (push stream, no response).

        Deliberately not ``handle_``-prefixed: that prefix is the WS
        command surface (request -> response dict); this is a stream
        sink the server subscribes to the UDP listener.

        The default implementation raises ``NotImplementedError``.
        """
        raise NotImplementedError("This controller does not support on_udp")

    def start_state_push(self, addr: str, port: int, hz: float = 100.0):
        """Start pushing state to a remote UDP address.

        Only the master controller needs this.  The default
        implementation raises ``NotImplementedError``.
        """
        raise NotImplementedError("This controller does not support start_state_push")

    def stop_state_push(self):
        """Stop pushing state via UDP.

        The default implementation raises ``NotImplementedError``.
        """
        raise NotImplementedError("This controller does not support stop_state_push")
