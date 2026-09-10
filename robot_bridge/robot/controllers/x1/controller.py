"""X1 (turtle2) controller — drives the robot via ROS1 topics.

Runs *inside* the robot's docker container (ROS Noetic, Python 3.8):
unlike the X1 Pro there is no network SDK, the control surface is the
ROS graph itself (the same topics ``socket2ros_async.py`` uses via
``Turtle2Controller``):

    state:   /follow1_pos_back, /follow2_pos_back   (arm_control/PosCmd,
             [x,y,z,roll,pitch,yaw,gripper] per arm)
    images:  /camera1/usb_cam1/image_raw  (left wrist)
             /camera2/usb_cam2/image_raw  (face)
             /camera3/usb_cam3/image_raw  (right wrist)
    control: publish PosCmd to /follow_pos_cmd_1, /follow_pos_cmd_2

Single process, threads only — rospy callbacks are lightweight (no
gRPC streams competing for the GIL like the x2robot SDK), and the
native ``socket2ros_async.py`` runs its whole 60 Hz pipeline in one
process too.  This module must stay Python 3.8 compatible.

Threads:
  - rospy subscriber callbacks → append to ``TimestampedBuffer``s
    (images JPEG-encoded in the callback; ``cv2.imencode`` releases
    the GIL).
  - exec thread: ticks at ``control_hz``, samples the action buffer
    (interpolating between the entries around *now*, same strategy as
    the x1pro exec worker) and publishes PosCmd pairs.
  - running_mode poller: caches ``/running_mode`` from the parameter
    server; the exec thread only publishes while it is 1.  This is the
    switch the native stack uses to hand the arms between teleop and
    model control — respecting it means we can never fight the
    on-robot teleop.

Config params:
    control_hz: exec tick rate (default 60 — matches the native
        socket2ros pipeline; policy at 20 Hz → interpolate factor 3).
    state_buffer_size / image_buffer_size / action_buffer_size:
        buffer capacities (defaults 1000 / 120 / 2000).
    gripper_min / gripper_max: clip range for published gripper values
        (defaults 0.0 / 4.0 — the native stack's max-open is 4.0).
    wait_ready_s: how long to wait for the first arm state at startup
        (default 10; failing means the robot is not in slave mode).
"""

import logging
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from robot_bridge.robot.controllers.base import RobotControllerBase
from robot_bridge.robot.controllers.execution_progress import ExecutionProgressTracker
from robot_bridge.robot.controllers.x1pro.buffers import TimestampedBuffer

logger = logging.getLogger(__name__)

# Camera topic → observation key, fixed by the training data layout
# (camera1=left wrist, camera2=face, camera3=right wrist — the order
# x2robot_infer_seq.py reads them in).
_CAMERA_TOPICS = {
    "left_wrist_view": "/camera1/usb_cam1/image_raw",
    "face_view": "/camera2/usb_cam2/image_raw",
    "right_wrist_view": "/camera3/usb_cam3/image_raw",
}

_STATE_TOPICS = ("/follow1_pos_back", "/follow2_pos_back")
_CMD_TOPICS = ("/follow_pos_cmd_1", "/follow_pos_cmd_2")


class X1Controller(RobotControllerBase):
    """Controller for the X1 (turtle2) robot via ROS1 topics."""

    control_hz = 60.0

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._config = config
        state_buf_size = config.get("state_buffer_size", 1000)
        image_buf_size = config.get("image_buffer_size", 120)
        action_buf_size = config.get("action_buffer_size", 2000)
        self._gripper_min = float(config.get("gripper_min", 0.0))
        self._gripper_max = float(config.get("gripper_max", 4.0))

        self._dt = 1.0 / self.control_hz
        self._stop = threading.Event()

        # --- Timestamped buffers ---
        self._pose_l = TimestampedBuffer(state_buf_size)
        self._pose_r = TimestampedBuffer(state_buf_size)
        self._images = {
            name: TimestampedBuffer(image_buf_size) for name in _CAMERA_TOPICS
        }
        # One queue serves both roles: the exec thread samples it by
        # wall time, and get_obs(master_state_ts) queries its history.
        # (x1pro needed two copies only because of its process split.)
        self._action_queue = TimestampedBuffer(action_buf_size)
        self._execution_progress = ExecutionProgressTracker()
        # ``clear_actions`` must not race an already-sampled interpolation:
        # otherwise an overdue proposal can be published after the cut and
        # become the next anchor.  The lock is held only around one cheap ROS
        # publish pair and the queue/cut update.
        self._action_execution_lock = threading.Lock()
        self._last_executed_action: Optional[np.ndarray] = None

        # --- ROS ---
        import rospy
        from arm_control.msg import PosCmd
        from sensor_msgs.msg import Image
        from cv_bridge import CvBridge

        self._rospy = rospy
        self._PosCmd = PosCmd
        self._cv_bridge = CvBridge()

        # disable_signals: the server process owns SIGINT.
        rospy.init_node(
            config.get("node_name", "rb_x1_robot_server"), disable_signals=True
        )
        # rospy.init_node applies a logging fileConfig that replaces the
        # root handlers (dropping our stdout/file/ring handlers) and
        # disables all pre-existing loggers, silencing the whole
        # robot_bridge tree.  Rebuild our logging setup on top of it.
        from robot_bridge.utils.logging import configure_logging
        configure_logging()
        for name in list(logging.root.manager.loggerDict):
            logging.getLogger(name).disabled = False

        self._subs = [
            rospy.Subscriber(
                _STATE_TOPICS[0], PosCmd, self._make_pose_cb(self._pose_l),
                queue_size=10,
            ),
            rospy.Subscriber(
                _STATE_TOPICS[1], PosCmd, self._make_pose_cb(self._pose_r),
                queue_size=10,
            ),
        ]
        for name, topic in _CAMERA_TOPICS.items():
            self._subs.append(
                rospy.Subscriber(
                    topic, Image, self._make_image_cb(self._images[name]),
                    queue_size=1, buff_size=2 ** 24,
                )
            )

        self._pub_l = rospy.Publisher(_CMD_TOPICS[0], PosCmd, queue_size=10)
        self._pub_r = rospy.Publisher(_CMD_TOPICS[1], PosCmd, queue_size=10)

        # Arm state must be flowing before we accept work — no data
        # means the robot is not in slave mode yet (main-system UI).
        wait_ready = float(config.get("wait_ready_s", 10.0))
        deadline = time.time() + wait_ready
        while self._pose_l.latest_ts() is None or self._pose_r.latest_ts() is None:
            if time.time() > deadline:
                raise RuntimeError(
                    "No arm state on %s within %.0fs — is the robot in "
                    "slave mode? (main-system UI)" % (_STATE_TOPICS, wait_ready)
                )
            time.sleep(0.1)
        logger.info("Arm state flowing on %s", list(_STATE_TOPICS))

        # --- running_mode gate ---
        self._running_mode_ok = True
        self._mode_thread = threading.Thread(
            target=self._poll_running_mode, name="running_mode_poller", daemon=True
        )
        self._mode_thread.start()

        # --- exec thread ---
        self._exec_thread = threading.Thread(
            target=self._exec_loop, name="exec_loop", daemon=True
        )
        self._exec_thread.start()

        logger.info(
            "X1Controller started (control_hz=%.0f, gripper clip [%.1f, %.1f])",
            self.control_hz, self._gripper_min, self._gripper_max,
        )

    # ------------------------------------------------------------------
    # ROS callbacks
    # ------------------------------------------------------------------
    def _make_pose_cb(self, buffer: TimestampedBuffer):
        def _cb(msg):
            # PosCmd carries no header; stamp with arrival time.
            buffer.append(
                time.time(),
                np.array(
                    [msg.x, msg.y, msg.z, msg.roll, msg.pitch, msg.yaw, msg.gripper],
                    dtype=np.float32,
                ),
            )
        return _cb

    def _make_image_cb(self, buffer: TimestampedBuffer):
        import cv2

        def _cb(msg):
            ts = msg.header.stamp.to_sec() if msg.header.stamp else 0.0
            if ts <= 0.0:
                ts = time.time()
            try:
                bgr = self._cv_bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
                ok, buf = cv2.imencode(".jpg", bgr)
                if ok:
                    buffer.append(ts, buf.tobytes())
            except Exception as e:
                logger.warning("Image callback error: %s", e)
        return _cb

    # ------------------------------------------------------------------
    # running_mode gate
    # ------------------------------------------------------------------
    def _poll_running_mode(self):
        """Cache ``/running_mode`` (param-server RPC, so not per-tick)."""
        while not self._stop.is_set():
            try:
                ok = self._rospy.get_param("/running_mode", 1) == 1
            except Exception:
                ok = True  # param server hiccup must not freeze the arm
            if ok != self._running_mode_ok:
                logger.warning(
                    "running_mode %s — %s publishing actions",
                    "→ 1" if ok else "≠ 1", "resuming" if ok else "pausing",
                )
                self._running_mode_ok = ok
            time.sleep(0.2)

    # ------------------------------------------------------------------
    # Exec loop (same tick/sample/interpolate strategy as x1pro)
    # ------------------------------------------------------------------
    def _exec_loop(self):
        target_interval_ms = 1000.0 / self.control_hz
        jitter_threshold_ms = target_interval_ms * 2
        next_tick = time.time()
        last_exec_time = None

        while not self._stop.is_set():
            time.sleep(max(0.0, next_tick - time.time()))
            next_tick += self._dt
            now = time.time()

            with self._action_execution_lock:
                before = self._action_queue.last_at_or_before(now)
                after = self._action_queue.first_strictly_after(now)

                if before is None:
                    # Queue empty: hold last target. Once per drain event —
                    # expected at startup/pauses, a pipeline stall
                    # (inference not keeping up) when continuous.
                    if last_exec_time is not None:
                        last_exec_time = None
                        logger.warning("Exec loop: action queue drained")
                    continue

                if after is None:
                    # Interpolation consumes ``before`` while it has a later
                    # endpoint. At an accepted chunk's end there is no such
                    # endpoint, but the final command still needs one real
                    # hand-off before synchronous feedback consumes its row.
                    # A retained cut anchor is not tracker-pending and stays
                    # a hold pose, so it cannot make fresh feedback.
                    if not self._execution_progress.is_pending(before[0]):
                        if last_exec_time is not None:
                            last_exec_time = None
                            logger.warning("Exec loop: action queue drained")
                        continue
                    action = before[1]
                else:
                    alpha = (now - before[0]) / max(after[0] - before[0], 1e-9)
                    action = before[1] * (1 - alpha) + after[1] * alpha

                if not self._running_mode_ok:
                    continue

                exec_start = time.time()
                try:
                    self._publish_action(action)
                except Exception as e:
                    logger.warning("Exec loop: publish failed: %s", e)
                else:
                    # A scheduled timestamp alone is not execution evidence:
                    # only this successful exec-thread hand-off may consume a
                    # controller command.  Use the completion time, not the
                    # tick start, for the sensor-time snapshot.
                    self._execution_progress.mark_processed(before[0], time.time())
                    self._last_executed_action = np.array(action, dtype=np.float32, copy=True)

                if last_exec_time is not None:
                    interval_ms = (exec_start - last_exec_time) * 1000
                    if interval_ms > jitter_threshold_ms:
                        logger.warning(
                            "EXEC jitter: %.1fms (threshold=%.1fms)",
                            interval_ms, jitter_threshold_ms,
                        )
                last_exec_time = exec_start

    def _publish_action(self, action: np.ndarray):
        """Publish one (14,) action as a PosCmd pair."""
        self._pub_l.publish(self._pose_to_msg(action[:7]))
        self._pub_r.publish(self._pose_to_msg(action[7:14]))

    def _pose_to_msg(self, pose: np.ndarray):
        msg = self._PosCmd()
        msg.x = float(pose[0])
        msg.y = float(pose[1])
        msg.z = float(pose[2])
        msg.roll = float(pose[3])
        msg.pitch = float(pose[4])
        msg.yaw = float(pose[5])
        msg.gripper = float(
            min(max(pose[6], self._gripper_min), self._gripper_max)
        )
        return msg

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def handle_configure(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Reject runtime ``control_hz`` changes (same rationale as
        x1pro: it is baked into ``self._dt`` and the running exec
        thread; set it in the robot config instead)."""
        hz = request.get("control_hz")
        if hz is not None and float(hz) != self.control_hz:
            return {
                "status": "error",
                "message": (
                    "x1 control_hz is fixed at startup (current: %s); "
                    "set it in the robot config" % self.control_hz
                ),
            }
        return super().handle_configure(request)

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "capabilities": {
                "execution_progress": {
                    "observation": "execution_progress",
                    "completed": "completed",
                    "queued": "queued",
                    "unit": "control_commands",
                },
            },
        }

    def get_obs(self, slave_state_ts: Optional[List[float]] = None,
                master_state_ts: Optional[List[float]] = None,
                image_ts: Optional[List[float]] = None,
                image_format: Optional[Dict[str, Any]] = None,
                wait_condition: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        """Query observations by timestamp.  See RobotControllerBase."""
        # t=0 = latest timestamp that ALL *needed* buffers have reached.
        def _collect_needed():
            names = ["pose_l", "pose_r"]
            ts_list = [self._pose_l.latest_ts(), self._pose_r.latest_ts()]
            if image_ts is not None:
                for name, buf in self._images.items():
                    names.append(name)
                    ts_list.append(buf.latest_ts())
            return names, ts_list

        if wait_condition is not None:
            self._wait(wait_condition, _collect_needed)

        deadline = time.time() + 10.0
        buffer_names, needed_ts = _collect_needed()
        while any(t is None for t in needed_ts):
            if time.time() > deadline:
                missing = [n for n, t in zip(buffer_names, needed_ts) if t is None]
                raise ValueError(
                    "Buffers not yet populated after 10s, missing: %s"
                    % ", ".join(missing)
                )
            time.sleep(0.05)
            buffer_names, needed_ts = _collect_needed()
        latest_ts = min(needed_ts)

        now = time.time()
        lag_ms = (now - latest_ts) * 1000

        stream_lags = {
            name: round((now - ts) * 1000, 1)
            for name, ts in zip(buffer_names, needed_ts)
        }
        slowest = max(stream_lags, key=stream_lags.get) if stream_lags else None
        if lag_ms > 100:
            logger.warning(
                "OBS LAG: %.1fms (slowest=%s: %.1fms, all=%s)",
                lag_ms, slowest, stream_lags.get(slowest, 0), stream_lags,
            )
        else:
            logger.debug("OBS LAG: %.1fms (slowest=%s)", lag_ms, slowest)

        result = {
            "execution_progress": self._execution_progress.observe(latest_ts),
        }

        if slave_state_ts is not None:
            slave_states = []
            for offset in slave_state_ts:
                t = latest_ts + offset
                _, pose_l = self._pose_l.lookup_nearest(t)
                _, pose_r = self._pose_r.lookup_nearest(t)
                slave_states.append(
                    np.concatenate([pose_l, pose_r]).astype(np.float32)
                )
            result["slave_state"] = np.stack(slave_states)

        if master_state_ts is not None:
            queue_end = self._action_queue.latest_ts()
            master_base = min(latest_ts, queue_end) if queue_end is not None else latest_ts
            master_states = []
            for offset in master_state_ts:
                t = master_base + offset
                try:
                    _, master_action = self._action_queue.lookup_nearest(t)
                    master_states.append(master_action.astype(np.float32))
                except ValueError:
                    # Empty queue: fall back to the measured slave pose.
                    _, pose_l = self._pose_l.lookup_nearest(latest_ts)
                    _, pose_r = self._pose_r.lookup_nearest(latest_ts)
                    master_states.append(
                        np.concatenate([pose_l, pose_r]).astype(np.float32)
                    )
            result["master_state"] = np.stack(master_states)

        if image_ts is not None:
            from robot_bridge.robot.controllers.x1pro.helpers import decode_jpeg_bytes
            from robot_bridge.utils.image import process_images

            images: Dict[str, List[np.ndarray]] = {}
            for offset in image_ts:
                t = latest_ts + offset
                for name, buf in self._images.items():
                    _, jpeg = buf.lookup_nearest(t)
                    images.setdefault(name, []).append(decode_jpeg_bytes(jpeg))
            result["images"] = process_images(images, image_format)

        result["obs_lag_ms"] = lag_ms
        return result

    def execute(self, actions: Dict[str, np.ndarray], blocking: bool = False):
        """Push an action sequence into the execution queue.

        Timestamps start from the later of (now, last queued action
        time), spaced by 1/control_hz.
        """
        arms = np.asarray(actions["arms"], dtype=np.float32)

        with self._action_execution_lock:
            now = time.time()
            last = self._action_queue.latest()
            base = max(now, last[0]) if last is not None else now

            timestamps = []
            for i in range(len(arms)):
                timestamp = base + (i + 1) * self._dt
                self._action_queue.insert(timestamp, arms[i])
                timestamps.append(timestamp)
            self._execution_progress.enqueue(timestamps)

        if blocking:
            while not self._stop.is_set():
                if self._action_queue.first_after(time.time()) is None:
                    break
                time.sleep(0.002)

    def is_idle(self) -> bool:
        return self._action_queue.first_after(time.time()) is None

    def clear_actions(self) -> int:
        """Drop not-yet-executed actions; the arm holds its last target.

        The execution/cut lock prevents a sampled old interpolation from
        publishing after this call.  Every unprocessed proposal is removed,
        including an overdue one; only the last action actually published is
        retained as the next interpolation anchor.
        """
        with self._action_execution_lock:
            cut = time.time()
            # ``cut`` cannot mean just timestamps in the future: a lagging
            # exec thread may not have touched an overdue proposal yet.  Keep
            # only the last action it really handed off as the next
            # interpolation anchor.
            dropped = self._execution_progress.clear_pending()
            anchor = self._last_executed_action
            self._action_queue.clear()
            if anchor is not None:
                self._action_queue.insert(cut, anchor)
        logger.info("clear_actions: dropped %d queued actions", dropped)
        return dropped

    def _wait(self, condition: Dict[str, Any], collect_needed):
        """Block until *condition* holds — measured on the obs time base.

        ``{"action_queue_remaining": N}`` waits until at most N queued
        command steps lie after t=0 (the slowest needed stream's head,
        the same base the subsequent query uses).  Deliberately NOT
        wall clock: the obs base lags wall time by the slowest stream
        (~100ms of face-camera latency on x1), so a wall-clock count
        would return an observation that still has N + lag steps ahead
        of its own t=0 — silently inflating the effective pipeline
        latency and time-shifting every executed chunk by the lag.

        ``count_after(base)`` counts executed-but-after-base grid
        points too — correct: the condition is about the command
        timeline relative to t=0 (queue_end - t0 <= N steps), not
        about what is still pending in wall time.

        A zero-row drain additionally waits for a successful transport
        hand-off through the returned observation's time base. An expired
        timestamp is not evidence that the execution thread published it.
        Nonzero pipeline waits deliberately keep their existing time-queue
        semantics so inference can overlap the remaining actions.
        """
        if "action_queue_remaining" in condition:
            threshold = int(condition["action_queue_remaining"])
            deadline = time.time() + 30.0
            while not self._stop.is_set():
                _, needed_ts = collect_needed()
                if all(t is not None for t in needed_ts):
                    base = min(needed_ts)
                    if threshold != 0:
                        if self._action_queue.count_after(base) <= threshold:
                            return
                    else:
                        with self._action_execution_lock:
                            scheduled_remaining = self._action_queue.count_after(base)
                            handoff_pending = self._execution_progress.observe(base)["queued"]
                        if scheduled_remaining == 0 and handoff_pending == 0:
                            return
                if time.time() > deadline:
                    raise ValueError(
                        "wait_condition not satisfied within 30s — is a "
                        "sensor stream stalled? (obs base stopped advancing)"
                    )
                time.sleep(0.002)

    def homing(self):
        """Open grippers, move arms to zero pose, then close grippers."""
        now = time.time()
        _, pose_l = self._pose_l.lookup_nearest(now)
        _, pose_r = self._pose_r.lookup_nearest(now)
        current = np.concatenate([pose_l, pose_r]).astype(np.float32)

        open_gripper = float(self._config.get("homing_gripper_open", self._gripper_max))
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
            "Homing: open grippers %.2f -> wait %.1fs -> reset arms -> "
            "close grippers %.2f (%d steps)",
            open_gripper, open_wait_duration, closed_gripper, len(actions),
        )
        self.execute(actions={"arms": actions}, blocking=True)

        # Task reset: drop the commanded-action history so master_state
        # queries fall back to the measured slave pose (same rationale
        # as x1pro).
        with self._action_execution_lock:
            self._action_queue.clear()
            self._execution_progress.clear_pending()
            self._last_executed_action = None
        logger.info("Homing done, action queue cleared")

    def shutdown(self):
        """Stop threads and shut the ROS node down."""
        self._stop.set()
        self._exec_thread.join(timeout=2.0)
        self._mode_thread.join(timeout=2.0)
        for sub in self._subs:
            try:
                sub.unregister()
            except Exception:
                pass
        try:
            self._rospy.signal_shutdown("robot server shutdown")
        except Exception:
            pass
        logger.info("X1Controller shut down")
