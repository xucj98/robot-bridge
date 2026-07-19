"""Base class for robot controllers.

A controller encapsulates the robot-specific logic for collecting
observations and executing actions.  Different robots (x2robot, mock,
dataset replay) implement this interface.

The server (``robot_bridge.robot.server``) is generic and works with
any controller that implements ``RobotControllerBase``.

The observation and action formats are not fixed by this interface —
they are a contract between the scheduler and the controller.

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

        ``{"action_queue_remaining": N}`` — wait until the number of
        actions remaining in the execution queue (with ts > now) is ≤ N.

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
                satisfied before querying.  See module docstring for
                supported conditions.  If None, returns immediately.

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

        Returns a dict with ``episode_dir`` and ``duration``.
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
        raise NotImplementedError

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

    def handle_udp(self, msg: dict, addr: tuple):
        """Handle a decoded UDP message (server dispatch).

        The default implementation raises ``NotImplementedError``.
        """
        raise NotImplementedError("This controller does not support handle_udp")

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
