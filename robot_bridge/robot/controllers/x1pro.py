"""X1 Pro controller — wraps the x2robot SDK for the X1 Pro robot.

Uses streaming APIs for all sensor data.  Each stream runs in its own
background thread, writing timestamped data into bounded buffers.  The
``get_obs`` method queries these buffers by timestamp.

Gripper data has no SDK timestamp, so it is matched FIFO against the
same-side end_pose stream timestamps.

Config params:
    sdk_url: x2robot connection URL.
    state_buffer_size: buffer capacity for state data (default 1000).
    image_buffer_size: buffer capacity for image data (default 120).
"""


import bisect
import logging
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

from robot_bridge.robot.controllers.base import RobotControllerBase

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Conversion helpers
# ---------------------------------------------------------------------------

def _pose_to_array(pose) -> np.ndarray:
    """Convert x2robot Pose → [x, y, z, r, p, y] (6,)."""
    pos = [pose.position.x, pose.position.y, pose.position.z]
    quat = [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]

    norm = np.linalg.norm(quat)
    if norm < 1e-6 or np.any(np.isnan(quat)) or np.any(np.isinf(quat)):
        quat = [0.0, 0.0, 0.0, 1.0]
    else:
        quat = (np.array(quat) / norm).tolist()

    euler = R.from_quat(quat).as_euler("xyz").tolist()
    return np.array(pos + euler, dtype=np.float32)


def _pose_stamped_to_array(pose_stamped) -> np.ndarray:
    """Convert x2robot PoseStamped → [x, y, z, r, p, y] (6,)."""
    pose = pose_stamped.pose if hasattr(pose_stamped, "pose") else pose_stamped
    return _pose_to_array(pose)


def _extract_ts(msg) -> Optional[float]:
    """Extract SDK timestamp from header.stamp."""
    if hasattr(msg, "header") and msg.header is not None:
        if hasattr(msg.header, "stamp") and msg.header.stamp is not None:
            return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) / 1e9
    return None


def _decode_jpeg_bytes(data: bytes) -> np.ndarray:
    """Decode JPEG bytes → (H, W, 3) uint8 RGB."""
    np_arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def _array_to_pose_msg(arr: np.ndarray):
    """Convert [x, y, z, r, p, y] → x2robot Pose."""
    from x2robot.geometry_msgs import Pose, Point, Quaternion

    pos = arr[:3]
    euler = arr[3:6]
    quat = R.from_euler("xyz", euler).as_quat().tolist()
    return Pose(
        position=Point(x=float(pos[0]), y=float(pos[1]), z=float(pos[2])),
        orientation=Quaternion(
            x=float(quat[0]), y=float(quat[1]), z=float(quat[2]), w=float(quat[3])
        ),
    )


def _clip_gripper(value: float, lo: float = 0.0, hi: float = 4.5) -> float:
    return float(max(lo, min(hi, value)))


# ---------------------------------------------------------------------------
# Timestamped bounded buffer with bisect lookup
# ---------------------------------------------------------------------------

class TimestampedBuffer:
    """A bounded buffer of (timestamp, data) pairs with bisect-based lookup.

    Uses plain Python lists internally so that bisect runs in true
    O(log n) without copying.  Eviction is lazy: the list may grow up
    to 2× maxlen before being trimmed back.  Queries use bisect's
    ``lo`` parameter to restrict the search to the last *maxlen*
    entries, so results are always identical to a strictly-bounded
    buffer.

    Thread-safe for one producer + one consumer via a lock.
    """

    def __init__(self, maxlen: int):
        self._timestamps: list = []
        self._data: list = []
        self._maxlen = maxlen
        self._lock = threading.Lock()

    def _trim(self):
        if len(self._timestamps) > self._maxlen:
            keep = -self._maxlen
            del self._timestamps[:keep]
            del self._data[:keep]

    def _valid_lo(self) -> int:
        return max(0, len(self._timestamps) - self._maxlen)

    def append(self, ts: float, data: Any):
        with self._lock:
            self._timestamps.append(ts)
            self._data.append(data)
            if len(self._timestamps) > self._maxlen * 2:
                self._trim()

    def latest_ts(self) -> Optional[float]:
        with self._lock:
            if not self._timestamps:
                return None
            return self._timestamps[-1]

    def latest(self) -> Optional[Tuple[float, Any]]:
        with self._lock:
            if not self._timestamps:
                return None
            return self._timestamps[-1], self._data[-1]

    def lookup_nearest(self, ts: float) -> Tuple[float, Any]:
        """Find the entry with timestamp closest to *ts*.

        If *ts* is before/after the buffer range, returns the nearest
        endpoint (clamping, not error).
        """
        with self._lock:
            if not self._timestamps:
                raise ValueError("buffer is empty")
            n = len(self._timestamps)
            lo = self._valid_lo()
            idx = bisect.bisect_left(self._timestamps, ts, lo=lo, hi=n)

            if idx == lo:
                return self._timestamps[lo], self._data[lo]
            if idx == n:
                return self._timestamps[-1], self._data[-1]

            before = self._timestamps[idx - 1]
            after = self._timestamps[idx]
            if abs(ts - before) <= abs(ts - after):
                return before, self._data[idx - 1]
            else:
                return after, self._data[idx]

    def first_after(self, ts: float) -> Optional[Tuple[float, Any]]:
        """Return the first entry with timestamp > *ts*, or None."""
        with self._lock:
            if not self._timestamps:
                return None
            n = len(self._timestamps)
            lo = self._valid_lo()
            idx = bisect.bisect_right(self._timestamps, ts, lo=lo, hi=n)
            if idx < n:
                return self._timestamps[idx], self._data[idx]
            return None

    def count_after(self, ts: float) -> int:
        """Return the number of entries with timestamp > *ts*."""
        with self._lock:
            if not self._timestamps:
                return 0
            n = len(self._timestamps)
            lo = self._valid_lo()
            return n - bisect.bisect_right(self._timestamps, ts, lo=lo, hi=n)


# ---------------------------------------------------------------------------
# Gripper timestamp matcher (3-thread FIFO)
# ---------------------------------------------------------------------------

class GripperTimestampMatcher:
    """Matches gripper frames (no timestamp) to pose timestamps (FIFO).

    Three threads:
      - pose_ts_producer: pushes pose SDK timestamps into a queue.
      - gripper_producer: pushes gripper positions into a raw queue.
      - matcher: while both queues non-empty, pops one each and writes
        (ts, gripper_pos) into the output deque.

    The output deque is the same one ``get_obs`` queries.
    """

    def __init__(self, output_buffer: TimestampedBuffer):
        self._output = output_buffer
        self._pose_ts_queue: deque = deque()
        self._gripper_queue: deque = deque()
        self._lock = threading.Lock()
        self._cv = threading.Condition(self._lock)
        self._stop = threading.Event()

    def stop(self):
        self._stop.set()
        with self._cv:
            self._cv.notify_all()

    def pose_ts_thread(self, pose_stream):
        """Consume pose stream, push SDK timestamps."""
        try:
            for msg in pose_stream:
                if self._stop.is_set():
                    break
                ts = _extract_ts(msg)
                if ts is None:
                    continue
                with self._cv:
                    self._pose_ts_queue.append(ts)
                    self._cv.notify()
        except Exception as e:
            logger.warning("GripperMatcher pose_ts thread error: %s", e)

    def gripper_thread(self, gripper_stream):
        """Consume gripper stream, push positions into raw queue."""
        try:
            for msg in gripper_stream:
                if self._stop.is_set():
                    break
                pos = msg.position
                with self._cv:
                    self._gripper_queue.append(pos)
                    self._cv.notify()
        except Exception as e:
            logger.warning("GripperMatcher gripper thread error: %s", e)

    def matcher_thread(self):
        """Match pose timestamps with gripper positions (FIFO)."""
        try:
            while not self._stop.is_set():
                with self._cv:
                    while not (self._pose_ts_queue and self._gripper_queue):
                        if self._stop.is_set():
                            return
                        self._cv.wait(timeout=0.1)
                        if self._stop.is_set():
                            return

                    ts = self._pose_ts_queue.popleft()
                    pos = self._gripper_queue.popleft()

                self._output.append(ts, pos)
        except Exception as e:
            logger.warning("GripperMatcher matcher thread error: %s", e)


# ---------------------------------------------------------------------------
# Controller
# ---------------------------------------------------------------------------

class X1ProController(RobotControllerBase):
    """Controller for the X1 Pro robot via x2robot SDK streaming APIs.

    Config params:
        sdk_url: x2robot connection URL.
        state_buffer_size: buffer size for state data (default 1000).
        image_buffer_size: buffer size for image data (default 120).
        action_buffer_size: max queued actions (default 2000).
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        sdk_url = config.get("sdk_url", "x2://192.168.31.174:50051")
        state_buf_size = config.get("state_buffer_size", 1000)
        image_buf_size = config.get("image_buffer_size", 120)
        action_buf_size = config.get("action_buffer_size", 2000)

        from x2robot import connect
        from x2robot.sdk import (
            RobotModeParam,
            RobotWorkMode,
            ManipulatorControlMode,
            ManipulatorControlModeParam,
        )

        self._robot = connect(sdk_url)
        logger.info("Connected to robot at %s", sdk_url)
        logger.info("Robot model: %s", self._robot.get_robot_model())

        self._robot.system.set_work_mode(RobotModeParam(mode=RobotWorkMode.SDK))
        self._robot.robot_control.set_manipulator_control_mode(
            ManipulatorControlModeParam(mode=ManipulatorControlMode.MANIPULATOR_END_POSE)
        )
        logger.info("Robot in SDK mode, END_POSE control")

        # Timestamped buffers
        self._pose_l = TimestampedBuffer(state_buf_size)
        self._pose_r = TimestampedBuffer(state_buf_size)
        self._gripper_l = TimestampedBuffer(state_buf_size)
        self._gripper_r = TimestampedBuffer(state_buf_size)
        self._image_face = TimestampedBuffer(image_buf_size)
        self._image_left = TimestampedBuffer(image_buf_size)
        self._image_right = TimestampedBuffer(image_buf_size)

        # Action queue (timestamped, for execution + master_state query)
        self._action_queue = TimestampedBuffer(action_buf_size)
        self._dt = 1.0 / self.control_hz

        # Gripper matchers (3 threads each)
        self._gripper_matcher_l = GripperTimestampMatcher(self._gripper_l)
        self._gripper_matcher_r = GripperTimestampMatcher(self._gripper_r)

        # Start all background threads
        self._threads: List[threading.Thread] = []
        self._stop_event = threading.Event()

        self._start_stream(
            "pose_l",
            self._robot.left_arm.get_end_pose_stream,
            self._pose_stream_worker,
            args=(self._pose_l,),
        )
        self._start_stream(
            "pose_r",
            self._robot.right_arm.get_end_pose_stream,
            self._pose_stream_worker,
            args=(self._pose_r,),
        )

        # Gripper matcher threads (left)
        self._start_stream(
            "gripper_l_pose_ts",
            self._robot.left_arm.get_end_pose_stream,
            self._gripper_matcher_l.pose_ts_thread,
        )
        self._start_stream(
            "gripper_l_raw",
            self._robot.left_gripper.get_position_stream,
            self._gripper_matcher_l.gripper_thread,
        )
        self._start_thread(
            "gripper_l_matcher",
            self._gripper_matcher_l.matcher_thread,
        )

        # Gripper matcher threads (right)
        self._start_stream(
            "gripper_r_pose_ts",
            self._robot.right_arm.get_end_pose_stream,
            self._gripper_matcher_r.pose_ts_thread,
        )
        self._start_stream(
            "gripper_r_raw",
            self._robot.right_gripper.get_position_stream,
            self._gripper_matcher_r.gripper_thread,
        )
        self._start_thread(
            "gripper_r_matcher",
            self._gripper_matcher_r.matcher_thread,
        )

        # Image streams
        self._start_stream(
            "image_face",
            self._robot.head_camera.get_rgb_video_stream,
            self._image_stream_worker,
            args=(self._image_face,),
        )
        self._start_stream(
            "image_left",
            self._robot.left_arm_camera.get_video_stream,
            self._image_stream_worker,
            args=(self._image_left,),
        )
        self._start_stream(
            "image_right",
            self._robot.right_arm_camera.get_video_stream,
            self._image_stream_worker,
            args=(self._image_right,),
        )

        # Execution thread
        self._start_thread("exec", self._exec_thread)

        logger.info("All stream threads started (%d threads)", len(self._threads))

    # ------------------------------------------------------------------
    # Thread management
    # ------------------------------------------------------------------
    def _start_stream(self, name, stream_factory, worker_fn, args=()):
        """Start a thread that consumes a stream via a worker function."""
        stream = stream_factory()

        def _wrapper():
            try:
                worker_fn(stream, *args)
            except Exception as e:
                logger.warning("Stream %s error: %s", name, e)

        t = threading.Thread(target=_wrapper, name=name, daemon=True)
        t.start()
        self._threads.append(t)

    def _start_thread(self, name, target):
        t = threading.Thread(target=target, name=name, daemon=True)
        t.start()
        self._threads.append(t)

    # ------------------------------------------------------------------
    # Stream workers
    # ------------------------------------------------------------------
    def _pose_stream_worker(self, stream, buffer: TimestampedBuffer):
        for msg in stream:
            if self._stop_event.is_set():
                break
            ts = _extract_ts(msg)
            if ts is None:
                continue
            pose_arr = _pose_stamped_to_array(msg)
            buffer.append(ts, pose_arr)

    def _image_stream_worker(self, stream, buffer: TimestampedBuffer):
        for msg in stream:
            if self._stop_event.is_set():
                break
            ts = _extract_ts(msg)
            if ts is None:
                continue
            buffer.append(ts, bytes(msg.data))

    # ------------------------------------------------------------------
    # Execution thread
    # ------------------------------------------------------------------
    def _exec_thread(self):
        """Background thread that executes queued actions at scheduled times.

        Each tick:
          1. Find the first action with ts > now.
          2. If found, sleep until its ts, execute it, repeat.
          3. If none, sleep briefly and retry.
        """
        was_nonempty = False
        while not self._stop_event.is_set():
            now = time.time()
            entry = self._action_queue.first_after(now)
            if entry is None:
                if was_nonempty:
                    logger.warning("Action queue drained")
                    was_nonempty = False
                time.sleep(0.002)
                continue

            was_nonempty = True
            ts, action = entry
            remaining = ts - time.time()
            if remaining > 0:
                time.sleep(remaining)

            try:
                self._execute_action(action)
            except Exception as e:
                logger.warning("Execute action at ts=%.6f failed: %s", ts, e)

    def _execute_action(self, action: np.ndarray):
        """Send a single (14,) action to the robot SDK."""
        from x2robot.sdk import GripperPosition

        left = action[:7]
        right = action[7:14]

        self._robot.left_arm.set_end_pose(_array_to_pose_msg(left[:6]))
        self._robot.right_arm.set_end_pose(_array_to_pose_msg(right[:6]))
        self._robot.left_gripper.set_position(
            GripperPosition(position=_clip_gripper(left[6]))
        )
        self._robot.right_gripper.set_position(
            GripperPosition(position=_clip_gripper(right[6]))
        )

    def _wait(self, condition: Dict[str, Any]):
        """Block until *condition* is satisfied.

        Supported conditions:
            {"action_queue_remaining": N} — wait until the number of
            actions with ts > now is ≤ N.
        """
        if "action_queue_remaining" in condition:
            threshold = int(condition["action_queue_remaining"])
            while not self._stop_event.is_set():
                remaining = self._action_queue.count_after(time.time())
                if remaining <= threshold:
                    return
                time.sleep(0.002)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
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
                of actions with ts > now is ≤ N.

        Returns:
            dict with keys:
                slave_state: (len(slave_state_ts), 14) float32
                master_state: (len(master_state_ts), 14) float32
                images: dict of {name: (len(image_ts), H, W, 3) uint8}
                    or dict of {name: list[bytes]} if image_format
                    specifies jpeg encoding.
        """
        if wait_condition is not None:
            self._wait(wait_condition)

        # t=0 = latest timestamp that ALL *needed* buffers have reached.
        needed_ts = [self._pose_l.latest_ts(), self._pose_r.latest_ts()]
        if slave_state_ts is not None or image_ts is not None:
            needed_ts.append(self._gripper_l.latest_ts())
            needed_ts.append(self._gripper_r.latest_ts())
        if image_ts is not None:
            needed_ts.append(self._image_face.latest_ts())
            needed_ts.append(self._image_left.latest_ts())
            needed_ts.append(self._image_right.latest_ts())
        if any(t is None for t in needed_ts):
            raise ValueError("Buffers not yet populated")
        latest_ts = min(needed_ts)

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
                    img = _decode_jpeg_bytes(img_bytes)
                    if i == 0:
                        images[name] = [img]
                    else:
                        images[name].append(img)

            from robot_bridge.utils.image import process_images
            result["images"] = process_images(images, image_format)

        return result

    def execute(self, actions: Dict[str, np.ndarray], blocking: bool = False):
        """Push an action sequence into the execution queue.

        Timestamps start from the later of (current wall time, last queued
        action time), spaced by 1/control_hz.

        Args:
            blocking: if True, wait until all queued actions have been
                executed before returning.
        """
        arms = np.asarray(actions["arms"], dtype=np.float32)

        now = time.time()
        last = self._action_queue.latest()
        if last is not None:
            base = max(now, last[0] + self._dt)
        else:
            base = now

        for i in range(len(arms)):
            ts = base + i * self._dt
            self._action_queue.append(ts, arms[i])

        if blocking:
            while not self._stop_event.is_set():
                if self._action_queue.first_after(time.time()) is None:
                    break
                time.sleep(0.002)

    def is_idle(self) -> bool:
        """Return True if no actions are scheduled in the future."""
        now = time.time()
        return self._action_queue.first_after(now) is None

    def homing(self):
        self._robot.robot_control.homing()

    def shutdown(self):
        """Stop all background threads."""
        self._stop_event.set()
        self._gripper_matcher_l.stop()
        self._gripper_matcher_r.stop()
        for t in self._threads:
            t.join(timeout=2.0)
        logger.info("All stream threads stopped.")
