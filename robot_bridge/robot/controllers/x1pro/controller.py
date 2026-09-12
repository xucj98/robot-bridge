"""X1 Pro controller — wraps the x2robot SDK for the X1 Pro robot.

Uses a multiprocess architecture to avoid Python GIL contention:

  - **Exec process** (``exec_worker``): owns its own SDK connection,
    receives actions via a multiprocessing.Queue, executes them at
    scheduled timestamps.  No GIL competition from stream workers.

  - **Stream process** (``stream_worker``): owns its own SDK connection,
    runs state sensor stream threads (pose, gripper).  State data is sent
    back to the main process via a multiprocessing.Queue as
    ``(stream_name, ts, data)`` tuples.

  - **Main process** (this controller): runs a consumer thread that
    reads state data from the stream queue, plus 3 image stream threads
    that write JPEG data directly to local buffers (bypassing IPC to
    avoid large data blocking the queue).  ``get_obs``, recorder, and
    action queue management all happen here.

Gripper data uses ``time.time()`` as timestamp (no
``GripperTimestampMatcher``), eliminating 6 matcher threads.

Config params:
    sdk_url: x2robot connection URL.
    state_buffer_size: buffer capacity for state data (default 1000).
    image_buffer_size: buffer capacity for image data (default 120).
    action_buffer_size: max queued actions (default 2000).
    recorder: optional dict with ``output_dir`` and ``fps``.
"""


import logging
import multiprocessing as mp
import queue as _queue
import re
import shlex
import subprocess
import threading
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

import numpy as np

from robot_bridge.robot.controllers.base import RobotControllerBase

from .buffers import TimestampedBuffer
from .delay_estimator import DelayEstimator
from .gains import ControllerGainManager
from .helpers import (
    decode_jpeg_bytes,
)
from .source_publisher import (
    ACTION_SOURCE_TOPIC,
    ActionSourcePublisher,
    spawn_in_container,
)
from .stream_worker import (
    STREAM_GRIPPER_L,
    STREAM_GRIPPER_R,
    STREAM_IMAGE_FACE,
    STREAM_IMAGE_LEFT,
    STREAM_IMAGE_RIGHT,
    STREAM_POSE_L,
    STREAM_POSE_R,
)

logger = logging.getLogger(__name__)


class X1ProController(RobotControllerBase):
    """Controller for the X1 Pro robot via x2robot SDK streaming APIs.

    Uses two child processes (exec + stream) to avoid GIL contention.

    Config params:
        sdk_url: x2robot connection URL.
        state_buffer_size: buffer size for state data (default 1000).
        image_buffer_size: buffer size for image data (default 120).
        action_buffer_size: max queued actions (default 2000).
        recorder: optional dict with ``output_dir`` and ``fps``.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._config = config
        sdk_url = config.get("sdk_url", "x2://192.168.31.174:50051")
        self._sdk_url = sdk_url
        self._robot_pose_lock = threading.Lock()
        self._robot_pose_client = None
        self._controller_gain_lock = threading.Lock()
        self._controller_gain_busy = False
        self._controller_gain_fail_closed = False
        self._controller_gain_udp_drop_logged = False
        self._back_lock = threading.RLock()
        self._back_state = {"phase": "idle", "operation_id": None}
        self._back_results = {}
        from .backtrack import BacktrackHistory
        self._back_config = dict(config.get("back") or {})
        BacktrackHistory(self.control_hz, **self._back_config)  # Validate before starting hardware workers.
        gain_config = config.get("gain_tuning") or {}
        self._controller_gain_manager = (
            ControllerGainManager(gain_config) if gain_config.get("enabled", False) else None
        )
        state_buf_size = config.get("state_buffer_size", 1000)
        image_buf_size = config.get("image_buffer_size", 120)
        action_buf_size = config.get("action_buffer_size", 2000)

        # --- Local timestamped buffers (populated from stream process) ---
        self._buffers: Dict[str, TimestampedBuffer] = {
            STREAM_POSE_L: TimestampedBuffer(state_buf_size),
            STREAM_POSE_R: TimestampedBuffer(state_buf_size),
            STREAM_GRIPPER_L: TimestampedBuffer(state_buf_size),
            STREAM_GRIPPER_R: TimestampedBuffer(state_buf_size),
            STREAM_IMAGE_FACE: TimestampedBuffer(image_buf_size),
            STREAM_IMAGE_LEFT: TimestampedBuffer(image_buf_size),
            STREAM_IMAGE_RIGHT: TimestampedBuffer(image_buf_size),
        }

        # Convenience aliases
        self._pose_l = self._buffers[STREAM_POSE_L]
        self._pose_r = self._buffers[STREAM_POSE_R]
        self._gripper_l = self._buffers[STREAM_GRIPPER_L]
        self._gripper_r = self._buffers[STREAM_GRIPPER_R]
        self._image_face = self._buffers[STREAM_IMAGE_FACE]
        self._image_left = self._buffers[STREAM_IMAGE_LEFT]
        self._image_right = self._buffers[STREAM_IMAGE_RIGHT]

        # Action queue (timestamped, for master_state query)
        self._action_queue = TimestampedBuffer(action_buf_size)
        self._dt = 1.0 / self.control_hz

        # Delay estimator for UDP teleop (converts master_ts → slave_ts)
        self._delay_estimator = DelayEstimator(
            buffer_delay=config.get("buffer_delay_ms", 50) / 1000.0,
            alpha=config.get("delay_ema_alpha", 0.9999),
        )

        # --- Multiprocess IPC ---
        ctx = mp.get_context("spawn")
        self._mp_ctx = ctx
        self._stream_data_queue: mp.Queue = ctx.Queue()
        self._action_exec_queue: mp.Queue = ctx.Queue()
        self._back_status_queue: mp.Queue = ctx.Queue()
        self._stop_event: mp.Event = ctx.Event()
        self._stream_ready: mp.Event = ctx.Event()
        self._exec_ready: mp.Event = ctx.Event()

        # Start stream worker process
        from .stream_worker import stream_worker_main
        self._stream_proc = ctx.Process(
            target=stream_worker_main,
            args=(sdk_url, self._stream_data_queue, self._stop_event, self._stream_ready),
            name="stream_worker",
            daemon=True,
        )
        self._stream_proc.start()

        # Start exec worker process
        from .exec_worker import exec_worker_main
        self._exec_proc = ctx.Process(
            target=exec_worker_main,
            args=(sdk_url, self._action_exec_queue, self._stop_event, self._exec_ready, self.control_hz,
                  self._back_status_queue, self._back_config),
            name="exec_worker",
            daemon=True,
        )
        self._exec_proc.start()

        # Wait for both processes to be ready
        timeout = 30.0
        if not self._stream_ready.wait(timeout):
            raise RuntimeError("Stream worker did not become ready within %ds" % timeout)
        if not self._exec_ready.wait(timeout):
            raise RuntimeError("Exec worker did not become ready within %ds" % timeout)
        logger.info("Both worker processes ready")

        # Start local consumer thread (reads from stream_data_queue → buffers)
        self._consumer_stop = threading.Event()
        self._consumer_thread = threading.Thread(
            target=self._consume_stream_data, name="stream_consumer", daemon=True
        )
        self._consumer_thread.start()

        # Start image stream threads in main process (avoid IPC for large JPEG data)
        self._local_threads: List[threading.Thread] = []
        self._local_stop = threading.Event()
        self._start_image_streams(sdk_url)

        logger.info("X1ProController started (multiprocess mode)")

        # ROS2 bag recording state
        self._default_record_dir = config.get(
            "recorder", {}).get("output_dir", "/home/xr/bagfiles/bags")
        self._recording_proc: Optional[subprocess.Popen] = None
        self._recording_dir: Optional[str] = None
        self._recording_start: Optional[float] = None

        # Action-source telemetry (recorded into the bag).  Runs from
        # startup so the topic exists whenever recording starts.
        self._source_pub = ActionSourcePublisher(
            spawn=lambda: spawn_in_container(self._RECORDER_CONTAINER),
        )

    # ------------------------------------------------------------------
    # Stream data consumer (runs in main process)
    # ------------------------------------------------------------------
    def _consume_stream_data(self):
        """Read (stream_name, ts, data) tuples from the queue and append to buffers."""
        while not self._consumer_stop.is_set():
            try:
                item = self._stream_data_queue.get(timeout=0.01)
            except _queue.Empty:
                continue
            stream_name, ts, data = item
            buf = self._buffers.get(stream_name)
            if buf is not None:
                buf.append(ts, data)

    # ------------------------------------------------------------------
    # Image stream threads (run in main process)
    # ------------------------------------------------------------------
    def _start_image_streams(self, sdk_url: str):
        """Start image stream threads in the main process.

        Image data (JPEG bytes) is written directly to local buffers,
        bypassing the IPC queue to avoid blocking state data transfer.
        """
        from x2robot import connect

        self._image_robot = connect(sdk_url)
        logger.info("Image streams: connected to %s", sdk_url)

        from .helpers import extract_ts

        def _image_worker(stream, buffer: TimestampedBuffer):
            try:
                for msg in stream:
                    if self._local_stop.is_set():
                        break
                    ts = extract_ts(msg)
                    if ts is None:
                        continue
                    buffer.append(ts, bytes(msg.data))
            except Exception as e:
                logger.warning("Image stream error: %s", e)

        streams = [
            ("image_face", self._image_robot.head_camera.get_rgb_video_stream, self._image_face),
            ("image_left", self._image_robot.left_arm_camera.get_video_stream, self._image_left),
            ("image_right", self._image_robot.right_arm_camera.get_video_stream, self._image_right),
        ]

        for name, factory, buf in streams:
            stream = factory()
            t = threading.Thread(target=_image_worker, args=(stream, buf), name=name, daemon=True)
            t.start()
            self._local_threads.append(t)

        logger.info("Image streams: %d threads started", len(self._local_threads))

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def handle_configure(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Reject runtime ``control_hz`` changes.

        ``control_hz`` is baked into ``self._dt`` and the already-spawned
        exec worker process at init; updating only ``self.control_hz``
        would half-apply (timestamps and the worker keep the old rate)
        while reporting success.  Set ``control_hz`` in the robot config
        instead.
        """
        hz = request.get("control_hz")
        if hz is not None and float(hz) != self.control_hz:
            return {
                "status": "error",
                "message": (
                    f"x1pro control_hz is fixed at startup (current: "
                    f"{self.control_hz}); set it in the robot config"
                ),
            }
        return super().handle_configure(request)

    def handle_capabilities(self, request: Dict[str, Any]) -> Dict[str, Any]:
        result = super().handle_capabilities(request)
        # X1Pro implements the methods even when a deployment deliberately
        # leaves the hazardous feature disabled.  Advertise runtime config,
        # not merely method overriding, as the actual capability.
        result["capabilities"]["controller_gains"] = (
            self._controller_gain_manager is not None
        )
        return result

    def handle_adjust_controller_gains(self, request: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return super().handle_adjust_controller_gains(request)
        except Exception as exc:
            manager = self._controller_gain_manager
            if manager is not None and manager.fault:
                return {
                    "status": "error",
                    "message": str(exc),
                    "gains": {**manager.snapshot(), "reconfiguring": False},
                }
            raise

    def handle_reset_controller_gains(self, request: Dict[str, Any]) -> Dict[str, Any]:
        try:
            return super().handle_reset_controller_gains(request)
        except Exception as exc:
            manager = self._controller_gain_manager
            if manager is not None and manager.fault:
                return {
                    "status": "error",
                    "message": str(exc),
                    "gains": {**manager.snapshot(), "reconfiguring": False},
                }
            raise

    def get_obs(self, slave_state_ts: Optional[List[float]] = None,
                master_state_ts: Optional[List[float]] = None,
                image_ts: Optional[List[float]] = None,
                image_format: Optional[Dict[str, Any]] = None,
                wait_condition: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Query observations by timestamp.

        Args:
            slave_state_ts: offsets relative to latest state timestamp.
                e.g. [-0.1, -0.08, ..., 0.0].  If None, not included.
            master_state_ts: offsets relative to min(latest_ts, queue_end).
                See RobotControllerBase docstring for the rationale.
                If None, not included.
            image_ts: offsets relative to latest state timestamp.
                If None, not included.
            image_format: if given, controls image encoding and resize.
                See RobotControllerBase docstring for supported options.
            wait_condition: if given, block until the condition is
                satisfied before querying.  Supported:
                {"action_queue_remaining": N} — wait until the number
                of actions with ts > now is <= N.

        Returns:
            dict with keys:
                slave_state: (len(slave_state_ts), 14) float32
                master_state: (len(master_state_ts), 14) float32
                images: dict of {name: (len(image_ts), H, W, 3) uint8}
                    or dict of {name: list[bytes]} if image_format
                    specifies jpeg encoding.
                obs_lag_ms: diagnostic — age of the observation
                    (now - latest_ts) in milliseconds.
        """
        # t=0 = latest timestamp that ALL *needed* buffers have reached.
        def _collect_needed():
            names = ["pose_l", "pose_r"]
            ts_list = [self._pose_l.latest_ts(), self._pose_r.latest_ts()]
            if slave_state_ts is not None or image_ts is not None:
                ts_list += [self._gripper_l.latest_ts(), self._gripper_r.latest_ts()]
                names += ["gripper_l", "gripper_r"]
            if image_ts is not None:
                ts_list += [self._image_face.latest_ts(), self._image_left.latest_ts(),
                            self._image_right.latest_ts()]
                names += ["image_face", "image_left", "image_right"]
            return names, ts_list

        if wait_condition is not None:
            self._wait(wait_condition, _collect_needed)

        # Wait for buffers to be populated (stream worker may still be starting)
        deadline = time.time() + 10.0
        buffer_names, needed_ts = _collect_needed()
        while any(t is None for t in needed_ts):
            if time.time() > deadline:
                missing = [name for name, ts in zip(buffer_names, needed_ts) if ts is None]
                raise ValueError(
                    "Buffers not yet populated after 10s, missing: %s" % ", ".join(missing)
                )
            time.sleep(0.05)
            buffer_names, needed_ts = _collect_needed()
        latest_ts = min(needed_ts)

        now = time.time()
        lag_ms = (now - latest_ts) * 1000

        # Per-stream lag for diagnosis
        stream_lags = {}
        for name, ts in zip(buffer_names, needed_ts):
            if ts is not None:
                stream_lags[name] = round((now - ts) * 1000, 1)
        # Find the slowest stream (the one determining latest_ts)
        slowest = max(stream_lags, key=stream_lags.get) if stream_lags else None

        if lag_ms > 100:
            logger.warning(
                "OBS LAG: %.1fms (slowest=%s: %.1fms, all=%s)",
                lag_ms, slowest, stream_lags.get(slowest, 0), stream_lags,
            )
        else:
            logger.debug("OBS LAG: %.1fms (slowest=%s)", lag_ms, slowest)

        result = {}

        # Query slave state
        if slave_state_ts is not None:
            abs_slave_ts = [latest_ts + offset for offset in slave_state_ts]
            slave_states = []
            for t in abs_slave_ts:
                _, pose_l = self._pose_l.lookup_nearest(t)
                _, pose_r = self._pose_r.lookup_nearest(t)
                _, gripper_l = self._gripper_l.lookup_nearest(t)
                _, gripper_r = self._gripper_r.lookup_nearest(t)

                slave_state = np.concatenate([
                    pose_l, [gripper_l],
                    pose_r, [gripper_r],
                ]).astype(np.float32)
                slave_states.append(slave_state)

            result["slave_state"] = np.stack(slave_states)

        # Query master state from action queue.
        if master_state_ts is not None:
            queue_end = self._action_queue.latest_ts()
            if queue_end is not None:
                master_base = min(latest_ts, queue_end)
            else:
                master_base = latest_ts
            abs_master_ts = [master_base + offset for offset in master_state_ts]
            master_states = []
            for t in abs_master_ts:
                try:
                    _, master_action = self._action_queue.lookup_nearest(t)
                    master_states.append(master_action.astype(np.float32))
                except ValueError:
                    _, pose_l = self._pose_l.lookup_nearest(latest_ts)
                    _, pose_r = self._pose_r.lookup_nearest(latest_ts)
                    _, gripper_l = self._gripper_l.lookup_nearest(latest_ts)
                    _, gripper_r = self._gripper_r.lookup_nearest(latest_ts)
                    master_states.append(np.concatenate([
                        pose_l, [gripper_l],
                        pose_r, [gripper_r],
                    ]).astype(np.float32))

            result["master_state"] = np.stack(master_states)

        # Query images
        if image_ts is not None:
            abs_image_ts = [latest_ts + offset for offset in image_ts]

            image_keys = {
                "face_view": self._image_face,
                "left_wrist_view": self._image_left,
                "right_wrist_view": self._image_right,
            }

            images = {}
            for i, t in enumerate(abs_image_ts):
                for name, buf in image_keys.items():
                    _, img_bytes = buf.lookup_nearest(t)
                    img = decode_jpeg_bytes(img_bytes)
                    if i == 0:
                        images[name] = [img]
                    else:
                        images[name].append(img)

            from robot_bridge.utils.image import process_images
            result["images"] = process_images(images, image_format)

        result["obs_lag_ms"] = lag_ms
        return result

    def execute(self, actions: Dict[str, np.ndarray], blocking: bool = False):
        """Push an action sequence into the execution queue.

        Timestamps start from the later of (current wall time, last queued
        action time), spaced by 1/control_hz.

        Args:
            blocking: if True, wait until all queued actions have been
                executed before returning.
        """
        if not self._controller_gain_lock.acquire(blocking=False):
            raise RuntimeError("controller gain reconfiguration is in progress")
        try:
            if self.back_status()["phase"] in {"queued", "running"}:
                raise RuntimeError("back is in progress; normal actions are locked")
            if self._controller_gain_fail_closed:
                raise RuntimeError(
                    "controller gain rollback failed; robot actions are locked "
                    "until the bottom controller is recovered"
                )
            arms = np.asarray(actions["arms"], dtype=np.float32)

            now = time.time()
            last = self._action_queue.latest()
            if last is not None:
                base = max(now, last[0])
            else:
                base = now

            for i in range(len(arms)):
                ts = base + (i + 1) * self._dt
                self._action_queue.insert(ts, arms[i])
                self._action_exec_queue.put((ts, arms[i]))
        finally:
            self._controller_gain_lock.release()

        if blocking:
            while not self._stop_event.is_set():
                if self._action_queue.first_after(time.time()) is None:
                    break
                time.sleep(0.002)

    def is_idle(self) -> bool:
        """Return True if no actions are scheduled in the future."""
        if self.back_status()["phase"] in {"queued", "running"}:
            return False
        now = time.time()
        return self._action_queue.first_after(now) is None

    def clear_actions(self) -> int:
        """Drop not-yet-executed actions; the arm holds its last target.

        Called at every scheduler mode transition so a takeover takes
        effect immediately instead of after the in-flight chunk drains
        (~1s at 100 Hz).  The exec worker owns its own copy of the
        buffer in another process, so the cut travels its queue as a
        marker ``(cut_ts, None)``: FIFO ordering guarantees actions
        enqueued before the cut are dropped even if the worker has not
        drained them yet.

        Only the future is dropped.  The executed history stays — it is
        what ``get_obs(master_state_ts)`` serves the policy — and it
        keeps the worker's interpolation anchor, so the next action
        (e.g. the first teleop packet) is approached from the pose the
        arm was actually commanded to, not jumped to.
        """
        with self._back_lock:
            cut = time.time()
            dropped = self._action_queue.drop_after(cut)
            self._action_exec_queue.put((cut, None))
        logger.info("clear_actions: dropped %d queued actions", dropped)
        return dropped

    def handle_back(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "ok", "back": self.back(request["operation_id"], policy_hz=request.get("policy_hz"))}

    def back(self, operation_id: str, *, policy_hz=None) -> Dict[str, Any]:
        if not isinstance(operation_id, str) or not operation_id or len(operation_id) > 128:
            raise ValueError("back operation_id must be nonempty text (maximum 128 characters)")
        if not self._controller_gain_lock.acquire(blocking=False):
            raise RuntimeError("controller reconfiguration is in progress")
        try:
            with self._back_lock:
                state = self.back_status()
                if state.get("operation_id") == operation_id:
                    return state  # Never replay a repeated request.
                if operation_id in self._back_results:
                    return dict(self._back_results[operation_id])
                if state["phase"] in {"queued", "running"}:
                    raise RuntimeError("back is already in progress")
                if self._controller_gain_fail_closed:
                    raise RuntimeError("robot actions are locked after controller gain failure")
                if state.get("operation_id"):
                    self._back_results[state["operation_id"]] = dict(state)
                self.clear_actions()
                self._back_state = {"phase": "queued", "operation_id": operation_id}
                command = {"cmd": "back", "operation_id": operation_id}
                if policy_hz is not None:
                    command["policy_hz"] = policy_hz
                self._action_exec_queue.put(command)
                return dict(self._back_state)
        finally:
            self._controller_gain_lock.release()

    def back_status(self) -> Dict[str, Any]:
        with self._back_lock:
            while True:
                try:
                    state = self._back_status_queue.get_nowait()
                except _queue.Empty:
                    break
                if state.get("operation_id") != self._back_state.get("operation_id"):
                    continue
                self._back_state = state
                if state["phase"] == "completed":
                    # Future policy context must start at the recovered pose.
                    self._action_queue.clear()
                    self._action_queue.insert(time.time(), np.asarray(state["target"], dtype=np.float32))
            if self._back_state["phase"] in {"queued", "running"} and not self._exec_proc.is_alive():
                self._back_state = {**self._back_state, "phase": "failed", "error": "exec worker stopped"}
            return dict(self._back_state)

    def _pose_client(self):
        if self._robot_pose_client is None:
            from x2robot import connect
            self._robot_pose_client = connect(self._sdk_url)
        return self._robot_pose_client

    def get_robot_pose(self) -> Dict[str, float]:
        from robot_bridge.robot.x1pro_pose import read_pose
        with self._robot_pose_lock:
            return read_pose(self._pose_client()).as_dict()

    def set_robot_pose(self, lift, head_yaw, head_pitch) -> Dict[str, float]:
        """Set lift/head after the scheduler has entered its safe paused state."""
        if not self._controller_gain_lock.acquire(blocking=False):
            raise RuntimeError("controller gain reconfiguration is in progress")
        try:
            if self.back_status()["phase"] in {"queued", "running"}:
                raise RuntimeError("back is in progress")
            if self._controller_gain_fail_closed:
                raise RuntimeError(
                    "controller gain rollback failed; robot actions are locked "
                    "until the bottom controller is recovered"
                )
            from robot_bridge.robot.x1pro_pose import apply_pose, validate_pose
            pose = validate_pose(lift, head_yaw, head_pitch)
            # Protect direct API callers too: no stale arm target should survive the
            # temporary switch to joint-position mode.
            self.clear_actions()
            self._action_exec_queue.put({"cmd": "back_history"})
            with self._robot_pose_lock:
                current = apply_pose(self._pose_client(), pose)
            logger.info("Emergency robot pose applied: %s", current.as_dict())
            return current.as_dict()
        finally:
            self._controller_gain_lock.release()

    def set_action_source(self, source: str):
        """Publish the current action source for the recorder."""
        if source == "teleop" and self._source_pub.current() != "teleop":
            self._action_exec_queue.put({"cmd": "back_history"})
        self._source_pub.set(source)

    # ------------------------------------------------------------------
    # Closed-source bottom-controller gain tuning
    # ------------------------------------------------------------------

    def _require_gain_manager(self) -> ControllerGainManager:
        if self._controller_gain_manager is None:
            raise RuntimeError("controller gain tuning is disabled for this deployment")
        return self._controller_gain_manager

    def get_controller_gains(self) -> Dict[str, Any]:
        manager = self._require_gain_manager()
        if self._controller_gain_busy:
            return {**manager.snapshot(), "reconfiguring": True}
        status = manager.status()
        return {**status, "reconfiguring": self._controller_gain_busy}

    def _change_controller_gains(self, change) -> Dict[str, Any]:
        manager = self._require_gain_manager()
        if not self._controller_gain_lock.acquire(blocking=False):
            raise RuntimeError("controller gain reconfiguration is already in progress")
        self._controller_gain_busy = True
        try:
            if self._controller_gain_fail_closed or manager.fault:
                self._controller_gain_fail_closed = True
                raise RuntimeError(
                    manager.fault or "controller gain rollback failed; actions remain locked"
                )
            if self._source_pub.current() != "idle":
                raise RuntimeError("controller gains may only be changed while action source is idle")
            if not self.is_idle():
                raise RuntimeError("controller gains may only be changed when the action queue is empty")

            # A second cut marker closes the tiny interval between the idle
            # check and the start of the controller transaction.  The lock
            # prevents TCP actions; push_action drops UDP while it is held.
            self.clear_actions()
            if not self.is_idle():
                raise RuntimeError("action queue did not become idle")
            result = change(manager)
            self._controller_gain_udp_drop_logged = False
            return {**result, "reconfiguring": False}
        except Exception:
            if manager.fault:
                self._controller_gain_fail_closed = True
            raise
        finally:
            self._controller_gain_busy = False
            self._controller_gain_lock.release()

    def adjust_controller_gains(self, gain: str, delta_percent: int) -> Dict[str, Any]:
        return self._change_controller_gains(
            lambda manager: manager.adjust(gain, delta_percent)
        )

    def reset_controller_gains(self) -> Dict[str, Any]:
        return self._change_controller_gains(lambda manager: manager.reset())

    # ------------------------------------------------------------------
    # UDP teleop support
    # ------------------------------------------------------------------

    def push_action(self, master_ts: float, action):
        """Push a single action with master-side timestamp (UDP teleop).

        The DelayEstimator converts master_ts to the slave's clock domain
        and adds the jitter buffer delay.  The resulting exec_ts is pushed
        to the exec worker's queue.
        """
        if not self._controller_gain_lock.acquire(blocking=False):
            if not self._controller_gain_udp_drop_logged:
                logger.warning("Dropping UDP action during controller gain reconfiguration")
                self._controller_gain_udp_drop_logged = True
            return False
        try:
            if self.back_status()["phase"] in {"queued", "running"}:
                return False
            if self._controller_gain_fail_closed:
                if not self._controller_gain_udp_drop_logged:
                    logger.critical("Dropping UDP actions: controller gain rollback failed")
                    self._controller_gain_udp_drop_logged = True
                return False
            slave_recv_ts = time.time()
            exec_ts = self._delay_estimator.convert(master_ts, slave_recv_ts)
            action = np.asarray(action, dtype=np.float32)
            self._action_queue.insert(exec_ts, action)
            self._action_exec_queue.put((exec_ts, action))
            return True
        finally:
            self._controller_gain_lock.release()

    def on_udp(self, msg: dict, addr: tuple):
        """Handle a decoded UDP message from the server's UDP listener."""
        cmd = msg.get("cmd")
        if cmd in ("execute", "state"):
            self.push_action(msg["ts"], np.array(msg["action"], dtype=np.float32))

    def _wait(self, condition: Dict[str, Any], collect_needed):
        """Block until *condition* holds — measured on the obs time base.

        ``{"action_queue_remaining": N}`` waits until at most N queued
        command steps lie after t=0 (the slowest needed stream's head,
        the same base the subsequent query uses).  Deliberately NOT
        wall clock: the obs base lags wall time by the slowest stream,
        so a wall-clock count would return an observation that still
        has N + lag steps ahead of its own t=0 — silently inflating
        the effective pipeline latency and time-shifting every executed
        chunk by the lag.

        ``count_after(base)`` counts executed-but-after-base grid
        points too — correct: the condition is about the command
        timeline relative to t=0 (queue_end - t0 <= N steps), not
        about what is still pending in wall time.
        """
        if "action_queue_remaining" in condition:
            threshold = int(condition["action_queue_remaining"])
            deadline = time.time() + 30.0
            while not self._stop_event.is_set():
                _, needed_ts = collect_needed()
                if all(t is not None for t in needed_ts):
                    base = min(needed_ts)
                    if self._action_queue.count_after(base) <= threshold:
                        return
                if time.time() > deadline:
                    raise ValueError(
                        "wait_condition not satisfied within 30s — is a "
                        "sensor stream stalled? (obs base stopped advancing)"
                    )
                time.sleep(0.002)

    # ------------------------------------------------------------------
    # ROS2 bag recording
    # ------------------------------------------------------------------

    _RECORD_TOPICS = [
        "/left_arm/end_pose",
        "/right_arm/end_pose",
        "/left_gripper/joint_states",
        "/right_gripper/joint_states",
        "/left_arm/joint_states",
        "/right_arm/joint_states",
        "/head/joint_states",
        "/lift/joint_states",
        "/odom",
        "/camera_head_front/color/image_raw/compressed",
        "/camera1/usb_cam1/image_raw/image_compressed",
        "/camera3/usb_cam3/image_raw/image_compressed",
        "/left_arm_cartesian_controller/pose_cmd",
        "/right_arm_cartesian_controller/pose_cmd",
        "/left_gripper_controller/commands",
        "/right_gripper_controller/commands",
        ACTION_SOURCE_TOPIC,
    ]

    _RECORDER_CONTAINER = "ex001-recorder-1"

    def start_recording(
        self,
        episode_name: Optional[str] = None,
        record_dir: Optional[str] = None,
    ) -> str:
        """Start ROS2 bag recording in the recorder container.

        Args:
            episode_name: Optional name for the episode directory.
                If None, auto-generates ``episode_YYYYMMDD_HHMMSS``.
            record_dir: Optional base directory (inside the container).
                Defaults to ``/home/xr/bagfiles/bags``.

        Returns:
            The episode directory path.
        """
        if self._recording_proc is not None:
            raise RuntimeError("Recording already in progress")

        if episode_name is None:
            episode_name = f"episode_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        elif not re.fullmatch(r'[\w@\-]+', episode_name):
            # \w is unicode (collector names may be Chinese); '@' is the
            # scheduler's field separator.  No '/', '.', or whitespace —
            # the name is a single path component.
            raise ValueError(
                "episode_name may only contain word characters, '@', and '-'"
            )
        if record_dir is None:
            record_dir = self._default_record_dir

        episode_dir = f"{record_dir}/{episode_name}"

        cmd = [
            "docker", "exec", self._RECORDER_CONTAINER,
            "bash", "-c",
            "source /opt/ros/*/setup.bash 2>/dev/null; "
            f"exec ros2 bag record -o {shlex.quote(episode_dir)} --topics {' '.join(self._RECORD_TOPICS)}",
        ]
        self._recording_proc = subprocess.Popen(
            cmd,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        self._recording_dir = episode_dir
        self._recording_start = time.time()
        logger.info("Recording started: %s (pid=%d)", episode_dir, self._recording_proc.pid)
        return episode_dir

    def _archive_episode(self, episode_dir: str) -> Optional[str]:
        """Pack a finished episode directory into ``<episode_dir>.tar``.

        Runs inside the recorder container (the bag lives on the
        container's filesystem).  Written to ``.tar.partial`` first and
        renamed only on success, so an interrupted pack can never look
        like a complete archive.  The directory is removed afterwards —
        the tar is the artifact.

        No compression: the bag is mostly JPEG, so gzip would burn CPU
        for almost nothing while ``stop_recording`` waits.

        Waits for the pack to finish — no timeout.  A timeout would be a
        lie: ``docker exec`` does not forward signals, so killing the
        client leaves the container-side ``tar`` running to completion
        (rename and ``rm -rf`` included), and we would report a failure
        the disk contradicts a minute later.

        Returns the tar path, or None if packing failed (in which case
        the episode directory is left untouched).
        """
        parent, _, name = episode_dir.rpartition("/")
        if not parent or not name:
            logger.error("Cannot archive episode dir: %s", episode_dir)
            return None

        tar_path = f"{episode_dir}.tar"
        q_parent, q_name = shlex.quote(parent), shlex.quote(name)
        script = (
            f"set -e; cd {q_parent}; "
            f"tar -cf {q_name}.tar.partial {q_name}; "
            f"mv {q_name}.tar.partial {q_name}.tar; "
            f"rm -rf {q_name}"
        )
        started = time.time()
        proc = subprocess.run(
            ["docker", "exec", self._RECORDER_CONTAINER, "bash", "-c", script],
            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        )
        if proc.returncode != 0:
            logger.error(
                "Archiving %s failed (rc=%d): %s",
                episode_dir, proc.returncode,
                (proc.stderr or b"").decode(errors="replace").strip(),
            )
            return None
        logger.info(
            "Episode archived: %s (%.1fs)", tar_path, time.time() - started
        )
        return tar_path

    def stop_recording(self) -> Dict[str, Any]:
        """Stop ROS2 bag recording and finalize the bag file.

        Returns only after the episode directory has been packed into
        ``<episode_dir>.tar`` and removed; the tar path is returned as
        ``archive``.
        """
        if self._recording_proc is None:
            return {"episode_dir": None, "duration": 0.0, "archive": None}

        proc = self._recording_proc
        episode_dir = self._recording_dir

        # docker exec doesn't forward signals to the process inside the
        # container.  We send SIGINT directly via a second docker exec
        # so ros2 bag record can write metadata.yaml gracefully.
        subprocess.run(
            ["docker", "exec", self._RECORDER_CONTAINER,
             "bash", "-c", "kill -SIGINT $(pgrep -f 'ros2 bag record') 2>/dev/null"],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=5,
        )
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()

        self._recording_proc = None
        self._recording_dir = None
        duration = time.time() - self._recording_start if self._recording_start else 0.0
        self._recording_start = None
        logger.info("Recording stopped: %s", episode_dir)

        archive = self._archive_episode(episode_dir) if episode_dir else None
        return {
            "episode_dir": episode_dir,
            "duration": duration,
            "archive": archive,
        }

    def is_recording(self) -> bool:
        """Return True if recording is in progress."""
        return self._recording_proc is not None

    def homing(self):
        """Open grippers, move slave arms to zero pose, then close grippers."""
        if self.back_status()["phase"] in {"queued", "running"}:
            raise RuntimeError("cancel back and wait for completion before homing")
        self._action_exec_queue.put({"cmd": "back_history", "recording": False})
        now = time.time()
        _, pose_l = self._pose_l.lookup_nearest(now)
        _, pose_r = self._pose_r.lookup_nearest(now)
        _, gripper_l = self._gripper_l.lookup_nearest(now)
        _, gripper_r = self._gripper_r.lookup_nearest(now)

        current = np.concatenate([
            pose_l, [gripper_l],
            pose_r, [gripper_r],
        ]).astype(np.float32)

        open_gripper = 4.5
        closed_gripper = 0.0
        open_duration = 0.5
        open_wait_duration = 2.0
        reset_duration = 3.0
        close_duration = 0.5

        opened = current.copy()
        opened[6] = open_gripper
        opened[13] = open_gripper

        reset_open = np.zeros(14, dtype=np.float32)
        reset_open[6] = open_gripper
        reset_open[13] = open_gripper

        reset_closed = reset_open.copy()
        reset_closed[6] = closed_gripper
        reset_closed[13] = closed_gripper

        def segment(start, end, duration):
            n_steps = max(2, int(duration / self._dt))
            return np.linspace(start, end, n_steps, endpoint=True, dtype=np.float32)

        actions = np.concatenate([
            segment(current, opened, open_duration),
            segment(opened, opened, open_wait_duration)[1:],
            segment(opened, reset_open, reset_duration)[1:],
            segment(reset_open, reset_closed, close_duration)[1:],
        ], axis=0)
        logger.info(
            "Homing: open grippers %.2f -> wait %.1fs -> reset arms -> close grippers %.2f (%d steps)",
            open_gripper, open_wait_duration, closed_gripper, len(actions),
        )
        self.execute(actions={"arms": actions}, blocking=True)

        # Homing is a task reset: drop the commanded-action history so
        # master_state queries fall back to the measured slave pose —
        # exactly the fresh-start state.  Without this the queue tail
        # (commanded zero pose + gripper open/close ramp) would be
        # served as an out-of-distribution master context.
        self._action_queue.clear()
        self._action_exec_queue.put({"cmd": "back_history", "recording": True})
        logger.info("Homing done, action queue cleared")

    def shutdown(self):
        """Stop all child processes and threads."""
        # Stop recording if in progress
        if self._recording_proc is not None:
            self.stop_recording()

        self._stop_event.set()
        self._consumer_stop.set()
        self._local_stop.set()

        # Wait for image stream threads
        for t in self._local_threads:
            t.join(timeout=2.0)

        # Wait for consumer thread
        if self._consumer_thread is not None:
            self._consumer_thread.join(timeout=5.0)

        # Wait for child processes
        if self._exec_proc is not None:
            self._exec_proc.join(timeout=5.0)
        if self._stream_proc is not None:
            self._stream_proc.join(timeout=5.0)

        # Close main-process SDK connection
        if hasattr(self, "_image_robot"):
            self._image_robot.close()
        if self._robot_pose_client is not None:
            self._robot_pose_client.close()

        self._source_pub.close()

        logger.info("X1ProController shut down")
