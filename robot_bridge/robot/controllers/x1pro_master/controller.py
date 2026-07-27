"""X1 Pro Master controller — wraps the x2robot SDK for the master arm.

Runs on x1pro-m (the master arm device).  The master is a pure
"mode + chunk executor" (master-follow-takeover.md §2):

  - ``get_obs(master_state_ts)`` — read master arm pose + gripper
    (gripper is the raw 0-1 button travel; the task-level mapping to
    slave gripper units lives in the scheduler, not here)
  - ``execute(actions, blocking)`` — x1pro-style chunk execution:
    timestamps assigned locally (base = max(now, last_queued)), a
    resident worker ticks at control_hz and interpolates.  Requires
    ``end_pose`` mode.  The scheduler uses this for follow mirroring
    and alignment trajectories alike; "follow" itself is a scheduler
    concept the master never sees.
  - ``set_mode(mode)`` — teleop (gravity comp) / end_pose (executable)
    / idle via ROS2 service.  ``end_pose`` opens the worker gate;
    the other modes clear the action buffer and close it.
  - ``start_state_push / stop_state_push`` — UDP state push for teleop

Architecture:
  - Stream worker process: 4 threads (pose_l/r, gripper_l/r) via master SDK stubs
  - Main process: consumer thread, exec worker thread (own SDK
    connection), get_obs, set_mode, state push
  - ROS2 mode switches go through a persistent ``docker exec`` shell
    (~0.1-0.2s) with a one-shot fallback (~1-2s).
"""

import logging
import queue as _queue
import multiprocessing as mp
import subprocess
import threading
import time
from typing import Any, Dict, List, Optional

import numpy as np

from robot_bridge.robot.controllers.base import RobotControllerBase
from robot_bridge.robot.controllers.x1pro.buffers import TimestampedBuffer
from robot_bridge.robot.controllers.x1pro.helpers import array_to_pose_msg
from robot_bridge.transport import UDPClient
from robot_bridge.utils.trajectory import linear_trajectory

from .exec_worker import exec_worker_loop
from .ros2_channel import Ros2ChannelError, Ros2SwitchChannel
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
_ROS2_SETUP = (
    "source /opt/ros/jazzy/setup.bash && source /opt/xr/bot/setup.bash"
)

# Homing move speed (m/s).  Fixed behaviour, not config — same
# rationale as the scheduler-side alignment speed constant.
_HOMING_SPEED = 0.15


def _switch_mode_cmd(ros2_mode: int) -> str:
    return (
        "ros2 service call /realtime_controller_manager/switch_controller_mode "
        f'protocol/srv/SwitchControllerMode "{{mode: {ros2_mode}}}"'
    )


class X1ProMasterController(RobotControllerBase):
    """Controller for the X1 Pro master arm."""

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._config = config
        self._sdk_url = config.get("sdk_url", "x2://127.0.0.1:50051")
        state_buf_size = config.get("state_buffer_size", 1000)
        action_buf_size = config.get("action_buffer_size", 2000)
        self._dt = 1.0 / self.control_hz

        # --- State buffers ---
        self._pose_l = TimestampedBuffer(state_buf_size)
        self._pose_r = TimestampedBuffer(state_buf_size)
        self._gripper_l = TimestampedBuffer(state_buf_size)
        self._gripper_r = TimestampedBuffer(state_buf_size)

        # --- Execution: shared buffer + gate, consumed by the worker ---
        self._exec_buffer = TimestampedBuffer(action_buf_size)
        self._gate = threading.Event()          # set = end_pose active
        self._worker_stop = threading.Event()
        self._worker_ready = threading.Event()

        # --- ROS2 mode switching (persistent channel + fallback) ---
        self._ros2_channel = Ros2SwitchChannel(
            command=["docker", "exec", "-i", _ROS2_CONTAINER, "bash"],
            setup_cmd=_ROS2_SETUP,
        )
        try:
            self._ros2_channel.ensure()
        except Exception as e:
            # Prewarm failure must not block server startup; switches
            # will retry the channel and fall back to one-shot.
            logger.warning("ROS2 channel prewarm failed (%s); will retry on use", e)

        # --- Multiprocess IPC (stream worker) ---
        ctx = mp.get_context("spawn")
        self._mp_ctx = ctx
        self._stream_data_queue: mp.Queue = ctx.Queue()
        self._stop_event: mp.Event = ctx.Event()
        self._stream_ready: mp.Event = ctx.Event()

        from .stream_worker import stream_worker_main
        self._stream_proc = ctx.Process(
            target=stream_worker_main,
            args=(self._sdk_url, self._stream_data_queue, self._stop_event, self._stream_ready),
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

        # --- Exec worker thread (own SDK connection) ---
        self._worker_thread = threading.Thread(
            target=self._run_exec_worker, name="master_exec_worker", daemon=True,
        )
        self._worker_thread.start()
        if not self._worker_ready.wait(30.0):
            raise RuntimeError("Master exec worker did not become ready within 30s")
        logger.info("Master exec worker ready")

        # --- State push state ---
        self._push_thread: Optional[threading.Thread] = None
        self._push_stop = threading.Event()
        self._push_client: Optional[UDPClient] = None

        logger.info("X1ProMasterController started")

    # ------------------------------------------------------------------
    # Configure
    # ------------------------------------------------------------------
    def handle_configure(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Reject runtime ``control_hz`` changes — it is baked into
        ``self._dt`` and the running worker at init, and it must match
        the scheduler's (mirrored chunks are interpolated at the
        scheduler's control_hz)."""
        hz = request.get("control_hz")
        if hz is not None and float(hz) != self.control_hz:
            return {
                "status": "error",
                "message": (
                    f"master control_hz is fixed at startup (current: "
                    f"{self.control_hz}); set it in the robot config"
                ),
            }
        return super().handle_configure(request)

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
    # Exec worker (thread, own SDK connection)
    # ------------------------------------------------------------------
    def _run_exec_worker(self):
        try:
            from x2robot import connect
            robot = connect(self._sdk_url)
        except Exception:
            logger.exception("Master exec worker: SDK connect failed")
            return  # ready never set → __init__ raises

        logger.info("Master exec worker: connected to %s", self._sdk_url)
        self._worker_ready.set()

        def send(cmd_l: np.ndarray, cmd_r: np.ndarray):
            robot.master_left_arm.set_end_pose(array_to_pose_msg(cmd_l))
            robot.master_right_arm.set_end_pose(array_to_pose_msg(cmd_r))

        def on_gate_open():
            from x2robot.sdk import ManipulatorControlMode, ManipulatorControlModeParam
            param = ManipulatorControlModeParam(
                mode=ManipulatorControlMode.MANIPULATOR_END_POSE
            )
            robot.master_left_arm.set_control_mode(param)
            robot.master_right_arm.set_control_mode(param)
            logger.info("Master exec: END_POSE control mode set")

        def get_measured():
            latest_l = self._pose_l.latest()
            latest_r = self._pose_r.latest()
            if latest_l is None or latest_r is None:
                return None
            return latest_l[1], latest_r[1]

        try:
            exec_worker_loop(
                buffer=self._exec_buffer,
                gate=self._gate,
                stop=self._worker_stop,
                send=send,
                on_gate_open=on_gate_open,
                get_measured=get_measured,
                control_hz=self.control_hz,
            )
        finally:
            try:
                robot.close()
            except Exception:
                logger.exception("Master exec worker: failed to close SDK connection")
            logger.info("Master exec worker: stopped")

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
        """Queue a chunk for timestamped execution (x1pro semantics).

        actions: ``{"arms": (N, 14)}`` — [pose_l(6), gripper_l(1),
        pose_r(6), gripper_r(1)].  Gripper columns are accepted but
        never executed (the master gripper is a button, not an
        actuator).  Timestamps start from max(now, last queued),
        spaced by 1/control_hz — identical to the slave, so a chunk
        mirrored by the scheduler plays on the same timeline.

        Requires ``end_pose`` mode (the worker gate); anything else
        would silently queue commands the arm never executes.
        """
        if not self._gate.is_set():
            raise RuntimeError(
                "master execute requires end_pose mode "
                "(call set_mode('end_pose') first)"
            )
        arms = np.asarray(actions["arms"], dtype=np.float32)
        if arms.ndim != 2 or arms.shape[1] != 14:
            raise ValueError(f"expected actions['arms'] of shape (N, 14), got {arms.shape}")

        now = time.time()
        last = self._exec_buffer.latest()
        base = max(now, last[0]) if last is not None else now
        for i in range(len(arms)):
            self._exec_buffer.insert(base + (i + 1) * self._dt, arms[i])

        if blocking:
            while not self._worker_stop.is_set():
                if self._exec_buffer.first_after(time.time()) is None:
                    break
                time.sleep(0.002)

    def is_idle(self) -> bool:
        """True when no queued action lies in the future."""
        return self._exec_buffer.first_after(time.time()) is None

    def clear_actions(self) -> int:
        """Drop not-yet-executed actions; the arm holds its last target.

        The scheduler calls this on both arms at every mode transition:
        the slave stops mid-chunk, so a master still finishing the
        mirrored copy of that chunk would drift ahead of it and turn a
        seamless takeover into an alignment move.  The worker shares
        this buffer (a thread, not a process), so no marker is needed;
        the executed past stays as the interpolation anchor.
        """
        dropped = self._exec_buffer.drop_after(time.time())
        logger.info("clear_actions: dropped %d queued actions", dropped)
        return dropped

    def homing(self):
        """Move the master arm to the zero pose (blocking).

        Reads the measured pose and executes a speed-capped linear
        trajectory through the normal chunk path.  Enters ``end_pose``
        mode if not already there (and stays in it — the caller's
        mode machine decides what comes next).
        """
        if not self._gate.is_set():
            self.set_mode("end_pose")

        deadline = time.time() + 10.0
        while self._pose_l.latest() is None or self._pose_r.latest() is None:
            if time.time() > deadline:
                raise RuntimeError("Master pose buffers not populated after 10s")
            time.sleep(0.05)

        _, pose_l = self._pose_l.latest()
        _, pose_r = self._pose_r.latest()
        current = np.concatenate([
            pose_l, [0.0], pose_r, [0.0],
        ]).astype(np.float32)
        target = np.zeros(14, dtype=np.float32)

        traj = linear_trajectory(current, target, _HOMING_SPEED, self.control_hz)
        logger.info("Master homing: %d steps @ %.2f m/s", len(traj), _HOMING_SPEED)
        self.execute({"arms": traj}, blocking=True)
        logger.info("Master homing done")

    # ------------------------------------------------------------------
    # Mode switching
    # ------------------------------------------------------------------
    def set_mode(self, mode: str):
        """Switch master arm mode via ROS2 service.

        mode: "end_pose" (executable — opens the worker gate),
        "teleop" (gravity comp), "idle".  Leaving end_pose clears the
        action buffer first so no residual command survives into the
        next executable stretch.
        """
        if mode not in _MODE_MAP:
            raise ValueError(f"Unknown mode: {mode!r}, valid: {list(_MODE_MAP)}")

        if mode == "end_pose":
            self._switch_ros2_mode(_MODE_MAP[mode])
            self._gate.set()
        else:
            self._gate.clear()
            self._exec_buffer.clear()
            self._switch_ros2_mode(_MODE_MAP[mode])
        logger.info("set_mode(%s) success", mode)

    def _switch_ros2_mode(self, ros2_mode: int):
        """Persistent channel first, one-shot docker exec as fallback."""
        cmd = _switch_mode_cmd(ros2_mode)
        try:
            output = self._ros2_channel.run(cmd)
        except Ros2ChannelError as e:
            logger.warning(
                "ROS2 channel failed (%s); falling back to one-shot docker exec", e
            )
            output = self._switch_ros2_oneshot(cmd)
        # ros2 service call prints "SwitchControllerMode_Response(status=1)"
        # on success (possibly to stderr, merged into stdout here).
        if "status=1" not in output:
            raise RuntimeError(
                f"ROS2 mode switch returned non-success (mode={ros2_mode}): {output}"
            )
        logger.info("ROS2 mode %d set", ros2_mode)

    def _switch_ros2_oneshot(self, cmd: str) -> str:
        full = f"docker exec {_ROS2_CONTAINER} bash -c '{_ROS2_SETUP} && {cmd}'"
        result = subprocess.run(
            ["bash", "-c", full],
            capture_output=True, text=True, timeout=15.0,
        )
        output = result.stdout + result.stderr
        if result.returncode != 0:
            raise RuntimeError(f"ROS2 service call failed: {output}")
        return output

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
    # Shutdown
    # ------------------------------------------------------------------
    def shutdown(self):
        """Stop all threads and processes."""
        self.stop_state_push()

        self._gate.clear()
        self._worker_stop.set()
        self._stop_event.set()
        self._consumer_stop.set()
        self._stream_data_queue.put(None)

        if self._worker_thread is not None:
            self._worker_thread.join(timeout=5.0)
        if self._consumer_thread is not None:
            self._consumer_thread.join(timeout=5.0)
        if self._stream_proc is not None:
            self._stream_proc.join(timeout=5.0)

        self._ros2_channel.close()

        logger.info("X1ProMasterController shut down")
