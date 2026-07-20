"""X1 Pro Master controller — wraps the x2robot SDK for the master arm.

Runs on x1pro-m (the master arm device).  Provides:

  - ``get_obs(master_state_ts)`` — read master arm pose + gripper
    (gripper is the raw 0-1 button travel; the task-level mapping to
    slave gripper units lives in the scheduler, not here)
  - ``execute(actions, blocking)`` — TOPPRA alignment to a target pose
  - ``set_mode(mode)`` — switch between teleop / end_pose / idle via ROS2 service
  - ``start_state_push / stop_state_push`` — UDP state push for teleop

Architecture:
  - Stream worker process: 4 threads (pose_l/r, gripper_l/r) via master SDK stubs
  - Main process: consumer thread, get_obs, execute (align thread), set_mode, state push

No exec_worker — the master arm doesn't execute policy actions.  During
teleop, the master is read-only (human drives it).
"""

import logging
import math
import multiprocessing as mp
import queue as _queue
import shlex
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from robot_bridge.robot.controllers.base import RobotControllerBase
from robot_bridge.robot.controllers.x1pro.buffers import TimestampedBuffer
from robot_bridge.transport import UDPClient

from .stream_worker import (
    STREAM_GRIPPER_L,
    STREAM_GRIPPER_R,
    STREAM_POSE_L,
    STREAM_POSE_R,
)

logger = logging.getLogger(__name__)

# ROS2 controller mode values (EnumControllerMode)
_MODE_MAP = {
    "idle": 1,
    "teleop": 2,      # TELEOPERATION — gravity compensation
    "end_pose": 19,   # MASTER_ARM_POSE — SDK end-pose control
}

_ROS2_CONTAINER = "ex001_master-debug-1"


class X1ProMasterController(RobotControllerBase):
    """Controller for the X1 Pro master arm."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._config = config
        sdk_url = config.get("sdk_url", "x2://127.0.0.1:50051")
        state_buf_size = config.get("state_buffer_size", 1000)
        self._align_rate_hz = config.get("align_rate_hz", 200.0)

        # --- Buffers ---
        self._pose_l = TimestampedBuffer(state_buf_size)
        self._pose_r = TimestampedBuffer(state_buf_size)
        self._gripper_l = TimestampedBuffer(state_buf_size)
        self._gripper_r = TimestampedBuffer(state_buf_size)

        # --- Multiprocess IPC ---
        ctx = mp.get_context("spawn")
        self._mp_ctx = ctx
        self._stream_data_queue: mp.Queue = ctx.Queue()
        self._stop_event: mp.Event = ctx.Event()
        self._stream_ready: mp.Event = ctx.Event()

        from .stream_worker import stream_worker_main
        self._stream_proc = ctx.Process(
            target=stream_worker_main,
            args=(sdk_url, self._stream_data_queue, self._stop_event, self._stream_ready),
            name="master_stream_worker",
            daemon=True,
        )
        self._stream_proc.start()

        if not self._stream_ready.wait(30.0):
            raise RuntimeError("Master stream worker did not become ready within 30s")
        logger.info("Master stream worker ready")

        # --- Consumer thread ---
        self._consumer_stop = threading.Event()
        self._consumer_thread = threading.Thread(
            target=self._consume_stream_data, name="master_stream_consumer", daemon=True,
        )
        self._consumer_thread.start()

        # --- Alignment state ---
        self._align_thread: Optional[threading.Thread] = None

        # --- State push state ---
        self._push_thread: Optional[threading.Thread] = None
        self._push_stop = threading.Event()
        self._push_client: Optional[UDPClient] = None

        logger.info("X1ProMasterController started")

    # ------------------------------------------------------------------
    # Stream data consumer
    # ------------------------------------------------------------------
    def _consume_stream_data(self):
        while not self._consumer_stop.is_set():
            try:
                item = self._stream_data_queue.get(timeout=0.01)
            except _queue.Empty:
                continue
            if item is None:
                break
            stream_name, ts, data = item
            if stream_name == STREAM_POSE_L:
                self._pose_l.append(ts, data)
            elif stream_name == STREAM_POSE_R:
                self._pose_r.append(ts, data)
            elif stream_name == STREAM_GRIPPER_L:
                self._gripper_l.append(ts, data)
            elif stream_name == STREAM_GRIPPER_R:
                self._gripper_r.append(ts, data)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def get_obs(
        self,
        slave_state_ts: Optional[List[float]] = None,
        master_state_ts: Optional[List[float]] = None,
        image_ts: Optional[List[float]] = None,
        image_format: Optional[Dict[str, Any]] = None,
        wait_condition: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Query master arm state by timestamp offsets.

        The master arm has no slave sensors, cameras, or action queue,
        so only ``master_state_ts`` is served; requesting any other
        field fails loudly instead of being silently ignored.

        Returns ``master_state`` as (N, 14) float32:
            [pose_l(6), gripper_l(1), pose_r(6), gripper_r(1)]
        Gripper values are raw master button travel (0-1), unmapped.
        """
        unsupported = [
            name
            for name, value in (
                ("slave_state_ts", slave_state_ts),
                ("image_ts", image_ts),
                ("wait_condition", wait_condition),
            )
            if value is not None
        ]
        if unsupported:
            raise ValueError(
                f"master controller only serves master_state_ts, got: {unsupported}"
            )
        if master_state_ts is None:
            return {}

        # Wait for buffers
        deadline = time.time() + 10.0
        needed = [
            self._pose_l, self._pose_r,
            self._gripper_l, self._gripper_r,
        ]
        while any(b.latest_ts() is None for b in needed):
            if time.time() > deadline:
                raise ValueError("Master buffers not populated after 10s")
            time.sleep(0.05)

        latest_ts = min(b.latest_ts() for b in needed)
        now = time.time()
        lag_ms = (now - latest_ts) * 1000

        if lag_ms > 100:
            logger.warning("Master OBS LAG: %.1fms", lag_ms)

        abs_ts = [latest_ts + offset for offset in master_state_ts]
        states = []
        for t in abs_ts:
            _, pose_l = self._pose_l.lookup_nearest(t)
            _, pose_r = self._pose_r.lookup_nearest(t)
            _, gripper_l = self._gripper_l.lookup_nearest(t)
            _, gripper_r = self._gripper_r.lookup_nearest(t)
            states.append(np.concatenate([
                pose_l, [gripper_l],
                pose_r, [gripper_r],
            ]).astype(np.float32))

        return {
            "master_state": np.stack(states),
            "obs_lag_ms": lag_ms,
        }

    def execute(self, actions: Dict[str, np.ndarray], blocking: bool = False):
        """Move master arm to a target pose via TOPPRA.

        actions: ``{"arms": (1, 14)}`` — [pose_l(6), gripper_l(1), pose_r(6), gripper_r(1)]
        """
        arms = np.asarray(actions["arms"], dtype=np.float32)
        target = arms[-1]  # take the last row as target

        if self._align_thread is not None and self._align_thread.is_alive():
            logger.warning("Align already in progress, waiting...")
            self._align_thread.join(timeout=30.0)

        done_event = threading.Event()
        self._align_thread = threading.Thread(
            target=self._run_alignment,
            args=(target, done_event),
            name="master_align",
            daemon=True,
        )
        self._align_thread.start()

        if blocking:
            if not done_event.wait(timeout=60.0):
                raise TimeoutError("Alignment did not complete within 60s")

    def is_idle(self) -> bool:
        return self._align_thread is None or not self._align_thread.is_alive()

    def homing(self):
        """Move master arm to zero pose via TOPPRA."""
        target = np.zeros((1, 14), dtype=np.float32)
        self.execute(actions={"arms": target}, blocking=True)

    # ------------------------------------------------------------------
    # Mode switching
    # ------------------------------------------------------------------
    def set_mode(self, mode: str):
        """Switch master arm mode via ROS2 service.

        mode: "teleop" (gravity comp), "end_pose" (SDK control), "idle"
        """
        if mode not in _MODE_MAP:
            raise ValueError(f"Unknown mode: {mode!r}, valid: {list(_MODE_MAP)}")

        ros2_mode = _MODE_MAP[mode]
        cmd = (
            f"docker exec {_ROS2_CONTAINER} bash -c "
            f"'source /opt/ros/jazzy/setup.bash && "
            f"source /opt/xr/bot/setup.bash && "
            f"ros2 service call /realtime_controller_manager/switch_controller_mode "
            f"protocol/srv/SwitchControllerMode \"{{mode: {ros2_mode}}}\"'"
        )
        logger.info("set_mode(%s) → ros2 mode %d", mode, ros2_mode)
        result = subprocess.run(
            ["bash", "-c", cmd],
            capture_output=True, text=True, timeout=15.0,
        )
        output = result.stdout + result.stderr
        if result.returncode != 0:
            raise RuntimeError(
                f"ROS2 service call failed (mode={mode}): {output}"
            )
        # Check for status=1 (success) in output — ros2 service call
        # prints to stderr, format: "SwitchControllerMode_Response(status=1)"
        if "status=1" not in output:
            raise RuntimeError(
                f"ROS2 service call returned non-success: {output}"
            )
        logger.info("set_mode(%s) success", mode)

    # ------------------------------------------------------------------
    # State push (UDP)
    # ------------------------------------------------------------------
    def start_state_push(self, addr: str, port: int, hz: float = 100.0):
        """Start pushing master_state to addr:port via UDP."""
        if self._push_thread is not None and self._push_thread.is_alive():
            logger.warning("State push already running")
            return

        self._push_stop.clear()
        self._push_client = UDPClient()
        self._push_thread = threading.Thread(
            target=self._push_loop,
            args=(addr, port, hz),
            name="master_state_push",
            daemon=True,
        )
        self._push_thread.start()
        logger.info("State push started: %s:%d @ %.0fHz", addr, port, hz)

    def stop_state_push(self):
        """Stop pushing state via UDP."""
        self._push_stop.set()
        if self._push_thread is not None:
            self._push_thread.join(timeout=3.0)
            self._push_thread = None
        if self._push_client is not None:
            self._push_client.close()
            self._push_client = None
        logger.info("State push stopped")

    def _push_loop(self, addr: str, port: int, hz: float):
        dt = 1.0 / hz
        seq = 0
        while not self._push_stop.is_set():
            try:
                latest_l = self._pose_l.latest()
                latest_r = self._pose_r.latest()
                latest_gl = self._gripper_l.latest()
                latest_gr = self._gripper_r.latest()
                if None in (latest_l, latest_r, latest_gl, latest_gr):
                    time.sleep(dt)
                    continue

                ts, pose_l = latest_l
                _, pose_r = latest_r
                _, gripper_l = latest_gl
                _, gripper_r = latest_gr

                state = np.concatenate([
                    pose_l, [gripper_l],
                    pose_r, [gripper_r],
                ]).astype(np.float32)

                self._push_client.send(addr, port, {
                    "cmd": "state",
                    "seq": seq,
                    "ts": ts,
                    "action": state.tolist(),
                })
                seq += 1
            except Exception as e:
                logger.warning("State push error: %s", e)
            time.sleep(dt)

    # ------------------------------------------------------------------
    # Alignment (TOPPRA)
    # ------------------------------------------------------------------
    def _run_alignment(self, target: np.ndarray, done_event: threading.Event):
        """Move master arm to target pose using TOPPRA + SLERP.

        target: [pose_l(6), gripper_l(1), pose_r(6), gripper_r(1)]
        """
        robot = None
        try:
            self._set_ros2_mode_raw(_MODE_MAP["end_pose"])

            from x2robot import connect
            from x2robot.geometry_msgs import Point, Pose, Quaternion
            from x2robot.sdk import ManipulatorControlMode, ManipulatorControlModeParam

            sdk_url = self._config.get("sdk_url", "x2://127.0.0.1:50051")
            robot = connect(sdk_url)

            robot.master_left_arm.set_control_mode(
                ManipulatorControlModeParam(mode=ManipulatorControlMode.MANIPULATOR_END_POSE)
            )
            robot.master_right_arm.set_control_mode(
                ManipulatorControlModeParam(mode=ManipulatorControlMode.MANIPULATOR_END_POSE)
            )
            logger.info("Alignment: END_POSE mode set")

            target_l = target[:6]
            target_r = target[7:13]

            for arm_name, master_arm, target_pose in [
                ("left", robot.master_left_arm, target_l),
                ("right", robot.master_right_arm, target_r),
            ]:
                self._move_arm_toppra(master_arm, target_pose, arm_name)
                logger.info("Alignment: %s arm done", arm_name)

            logger.info("Alignment complete")
        except Exception:
            logger.exception("Alignment failed")
        finally:
            # done_event.set() must run even if close() fails, or a
            # blocking execute() would hang until its 60s timeout.
            if robot is not None:
                try:
                    robot.close()
                except Exception:
                    logger.exception("Alignment: failed to close SDK connection")
            done_event.set()

    def _move_arm_toppra(self, master_arm, target_pose: np.ndarray, arm_name: str):
        """Move one master arm to target_pose [x,y,z,r,p,y] via TOPPRA."""
        from scipy.spatial.transform import Rotation as Rot
        from scipy.spatial.transform import Slerp

        start_msg = master_arm.get_end_pose()
        start_pose = start_msg.pose

        p_start = np.array([
            start_pose.position.x, start_pose.position.y, start_pose.position.z
        ], dtype=float)
        p_end = np.array(target_pose[:3], dtype=float)

        q_start = [
            start_pose.orientation.x, start_pose.orientation.y,
            start_pose.orientation.z, start_pose.orientation.w,
        ]
        q_end = Rot.from_euler("xyz", target_pose[3:6]).as_quat().tolist()

        # Normalize quaternions
        q_start = np.array(q_start, dtype=float)
        q_start = q_start / np.linalg.norm(q_start)
        q_end = np.array(q_end, dtype=float)
        q_end = q_end / np.linalg.norm(q_end)

        path_len = float(np.linalg.norm(p_end - p_start))
        if path_len < 1e-6:
            logger.info("Alignment %s: already at target", arm_name)
            return

        try:
            import toppra as ta
            import toppra.algorithm as algo
            import toppra.constraint as constraint

            path = ta.SplineInterpolator([0, 1], np.array([[0], [path_len]]))
            pc_vel = constraint.JointVelocityConstraint([2.2])
            pc_acc = constraint.JointAccelerationConstraint([0.3])
            instance = algo.TOPPRA([pc_vel, pc_acc], path)
            traj = instance.compute_trajectory(0, 0)

            if traj is None:
                logger.warning("TOPPRA failed for %s, using linear interpolation", arm_name)
                traj = None
        except ImportError:
            logger.warning("toppra not available, using linear interpolation")
            traj = None

        dt = 1.0 / self._align_rate_hz
        from x2robot.geometry_msgs import Pose as GeoPose, Point as GeoPoint, Quaternion as GeoQuat

        if traj is not None:
            duration = traj.duration
            slerp = Slerp([0, duration], Rot.from_quat([q_start, q_end]))
            for t in np.arange(0, duration, dt):
                s_t = float(traj(t)[0])
                alpha = float(np.clip(s_t / path_len, 0, 1))
                pose = GeoPose(
                    position=GeoPoint(
                        x=float(p_start[0] + (p_end[0] - p_start[0]) * alpha),
                        y=float(p_start[1] + (p_end[1] - p_start[1]) * alpha),
                        z=float(p_start[2] + (p_end[2] - p_start[2]) * alpha),
                    ),
                    orientation=GeoQuat(*slerp(t).as_quat().tolist()),
                )
                master_arm.set_end_pose(pose)
                time.sleep(dt)
        else:
            # Linear fallback
            n_steps = max(1, int(path_len / 0.01))
            for i in range(n_steps + 1):
                alpha = i / n_steps
                pose = GeoPose(
                    position=GeoPoint(
                        x=float(p_start[0] + (p_end[0] - p_start[0]) * alpha),
                        y=float(p_start[1] + (p_end[1] - p_start[1]) * alpha),
                        z=float(p_start[2] + (p_end[2] - p_start[2]) * alpha),
                    ),
                    orientation=GeoQuat(
                        *(q_start * (1 - alpha) + q_end * alpha).tolist()
                    ),
                )
                master_arm.set_end_pose(pose)
                time.sleep(dt)

        # Final pose
        master_arm.set_end_pose(GeoPose(
            position=GeoPoint(x=float(p_end[0]), y=float(p_end[1]), z=float(p_end[2])),
            orientation=GeoQuat(*q_end.tolist()),
        ))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------
    def _set_ros2_mode_raw(self, ros2_mode: int):
        """Call ROS2 switch_controller_mode directly (no validation)."""
        cmd = (
            f"docker exec {_ROS2_CONTAINER} bash -c "
            f"'source /opt/ros/jazzy/setup.bash && "
            f"source /opt/xr/bot/setup.bash && "
            f"ros2 service call /realtime_controller_manager/switch_controller_mode "
            f"protocol/srv/SwitchControllerMode \"{{mode: {ros2_mode}}}\"'"
        )
        result = subprocess.run(
            ["bash", "-c", cmd],
            capture_output=True, text=True, timeout=15.0,
        )
        output = result.stdout + result.stderr
        if result.returncode != 0 or "status=1" not in output:
            raise RuntimeError(f"ROS2 mode switch failed: {output}")
        logger.info("ROS2 mode %d set", ros2_mode)

    # ------------------------------------------------------------------
    # Shutdown
    # ------------------------------------------------------------------
    def shutdown(self):
        """Stop all threads and processes."""
        self.stop_state_push()

        self._stop_event.set()
        self._consumer_stop.set()
        self._stream_data_queue.put(None)

        if self._consumer_thread is not None:
            self._consumer_thread.join(timeout=5.0)
        if self._stream_proc is not None:
            self._stream_proc.join(timeout=5.0)

        if self._align_thread is not None:
            self._align_thread.join(timeout=5.0)

        logger.info("X1ProMasterController shut down")
