"""Exec worker process — tick-based execution with interpolation.

Runs in a separate process to avoid GIL contention.  Owns its own SDK
connection.  Actions arrive via a multiprocessing.Queue as ``(ts, action)``
tuples and are inserted into a local ``TimestampedBuffer``.

The exec loop ticks at ``control_hz``.  Each tick:
  1. Drain the queue (non-blocking) into the buffer.
  2. Sample the buffer at ``now`` — interpolate between the nearest
     ``before`` and ``after`` entries.
  3. If both exist: execute the interpolated action.
  4. If only ``before`` (no future data): skip (slave holds last target).

This unifies TCP (autonomous) and UDP (teleop) execution: both fill the
same buffer, the sampling strategy is identical.  TCP fills sequentially;
UDP may fill with gaps (lost packets) — interpolation fills them.

Logging: child processes spawned via ``multiprocessing.spawn`` do not
inherit the parent's logging configuration.  ``_setup_logging`` is
called at the top of ``exec_worker_main``.
"""

import collections
import logging
import multiprocessing as mp
import os
import queue
import signal
import sys
import time

import numpy as np

from robot_bridge.utils.logging import configure_logging

from .buffers import TimestampedBuffer
from .helpers import array_to_pose_msg, clip_gripper

logger = logging.getLogger(__name__)

INTERVAL_WINDOW = 100


def _setup_logging():
    """Configure logging for the child process (not inherited via spawn)."""
    configure_logging(stream=sys.stderr)


def _do_execute(robot, action):
    """Send one action to the slave arm via SDK."""
    from x2robot.sdk import GripperPosition

    left = action[:7]
    right = action[7:14]
    robot.left_arm.set_end_pose(array_to_pose_msg(left[:6]))
    robot.right_arm.set_end_pose(array_to_pose_msg(right[:6]))
    robot.left_gripper.set_position(
        GripperPosition(position=clip_gripper(left[6]))
    )
    robot.right_gripper.set_position(
        GripperPosition(position=clip_gripper(right[6]))
    )


def exec_worker_main(
    sdk_url: str,
    action_queue: "mp.Queue",
    stop_event: "mp.Event",
    ready_event: "mp.Event",
    control_hz: float = 100.0,
):
    """Main function for the exec worker process.

    Args:
        sdk_url: SDK connection URL.
        action_queue: Queue of ``(ts, action_np)`` tuples —
            execute action at wall-clock time ``ts``.
        stop_event: Set when the controller is shutting down.
        ready_event: Set when the SDK connection is established.
        control_hz: Tick frequency for sampling + execution.
    """
    _setup_logging()

    # Ignore SIGINT so that Ctrl+C is handled only by the main process;
    # this worker exits cleanly when stop_event is set.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    from x2robot import connect
    from x2robot.sdk import (
        JointPositions,
        ManipulatorControlMode,
        ManipulatorControlModeParam,
        RobotModeParam,
        RobotWorkMode,
    )

    target_interval_ms = 1000.0 / control_hz
    jitter_threshold_ms = target_interval_ms * 2
    p95_threshold_ms = target_interval_ms * 1.3

    logger.info("Exec worker: connecting to %s", sdk_url)
    robot = connect(sdk_url)
    logger.info("Exec worker: connected, model=%s", robot.get_robot_model())

    robot.system.set_work_mode(RobotModeParam(mode=RobotWorkMode.SDK))
    robot.robot_control.set_manipulator_control_mode(
        ManipulatorControlModeParam(mode=ManipulatorControlMode.MANIPULATOR_END_POSE)
    )
    logger.info("Exec worker: SDK mode, END_POSE (control_hz=%.0f, target=%.1fms)", control_hz, target_interval_ms)

    # --- Homing + priming ---
    robot.robot_control.recover_emergency_stop()
    logger.info("Exec worker: homing ...")
    robot.robot_control.homing()
    logger.info("Exec worker: homing complete")

    logger.info("Exec worker: priming joint controller ...")
    robot.robot_control.set_manipulator_control_mode(
        ManipulatorControlModeParam(mode=ManipulatorControlMode.MANIPULATOR_JOINT_POSITIONS)
    )
    time.sleep(0.3)
    js = robot.left_arm.get_joint_states()
    prime_target = list(js.position)
    prime_target[0] += 0.02
    robot.left_arm.set_joint_positions(JointPositions(positions=prime_target))
    time.sleep(0.5)
    robot.left_arm.set_joint_positions(JointPositions(positions=list(js.position)))
    time.sleep(0.5)
    logger.info("Exec worker: priming done")

    # --- Initial pose: lift elbow + bend forearm downward for table view ---
    #
    # After homing the arms are fully straight.  Two adjustments applied
    # simultaneously in joint space:
    #   joint 1 (shoulder pitch) — positive delta lifts the elbow higher
    #   joint 2 (elbow pitch)    — negative delta bends the forearm down
    # Together the arm ends up in a downward-looking posture with the
    # wrist cameras naturally aimed at the table.
    #
    # The transition is smoothed via cubic ease-in-out interpolation so
    # there is no sudden jerk on startup.
    #
    # Env vars:
    #   RB_INIT_SHOULDER_DELTA  – shoulder joint (index 1) delta, radians
    #                             (default 0.5, positive=lift elbow)
    #   RB_INIT_ELBOW_DELTA     – elbow joint (index 2) delta, radians
    #                             (default -0.25, negative=bend forearm down)
    #   RB_INIT_POSE_STEPS      – interpolation steps (default 20)
    #   RB_INIT_POSE_DURATION   – total duration in seconds (default 1.0)
    _shoulder_delta = float(os.environ.get("RB_INIT_SHOULDER_DELTA", "1.2"))
    _elbow_delta = float(os.environ.get("RB_INIT_ELBOW_DELTA", "-0.45"))
    _pose_steps = int(os.environ.get("RB_INIT_POSE_STEPS", "20"))
    _pose_duration = float(os.environ.get("RB_INIT_POSE_DURATION", "1.0"))

    if _shoulder_delta != 0.0 or _elbow_delta != 0.0:
        logger.info(
            "Exec worker: initial pose "
            "(shoulder_delta=%.3f, elbow_delta=%.3f, steps=%d, duration=%.1fs)",
            _shoulder_delta, _elbow_delta, _pose_steps, _pose_duration,
        )

        left_js = robot.left_arm.get_joint_states()
        right_js = robot.right_arm.get_joint_states()
        left_start = np.array(list(left_js.position), dtype=np.float64)
        right_start = np.array(list(right_js.position), dtype=np.float64)

        left_target = left_start.copy()
        right_target = right_start.copy()
        left_target[1] += _shoulder_delta
        left_target[2] += _elbow_delta
        right_target[1] += _shoulder_delta
        right_target[2] += _elbow_delta

        logger.info(
            "Exec worker: left  start joints: %s",
            [f"{v:.3f}" for v in left_start],
        )
        logger.info(
            "Exec worker: left  target joints: %s",
            [f"{v:.3f}" for v in left_target],
        )

        step_dt = _pose_duration / _pose_steps
        for i in range(1, _pose_steps + 1):
            t = i / _pose_steps
            # Cubic ease-in-out (smoothstep): zero velocity at both ends
            t_smooth = t * t * (3.0 - 2.0 * t)
            left_interp = left_start + (left_target - left_start) * t_smooth
            right_interp = right_start + (right_target - right_start) * t_smooth
            robot.left_arm.set_joint_positions(
                JointPositions(positions=left_interp.tolist())
            )
            robot.right_arm.set_joint_positions(
                JointPositions(positions=right_interp.tolist())
            )
            time.sleep(step_dt)

        logger.info(
            "Exec worker: initial pose done — "
            "left  (j1,j2): (%.3f,%.3f)→(%.3f,%.3f), "
            "right (j1,j2): (%.3f,%.3f)→(%.3f,%.3f)",
            left_start[1], left_start[2], left_target[1], left_target[2],
            right_start[1], right_start[2], right_target[1], right_target[2],
        )

    # Switch back to END_POSE mode for the streaming control loop.
    robot.robot_control.set_manipulator_control_mode(
        ManipulatorControlModeParam(mode=ManipulatorControlMode.MANIPULATOR_END_POSE)
    )
    logger.info("Exec worker: ready (control_hz=%.0f)", control_hz)
    ready_event.set()

    # --- Trajectory logging (controlled by RB_TRAJ_LOG env var) ---
    _traj_log_path = os.environ.get("RB_TRAJ_LOG", "")
    _traj_log: list = []
    _traj_raw: list = []  # raw actions arriving from queue (before buffer)
    if _traj_log_path:
        logger.info("Exec worker: trajectory logging to %s", _traj_log_path)

    def _save_traj_log():
        if _traj_log_path:
            if _traj_log:
                keys = _traj_log[0].keys()
                out = {k: np.array([e[k] for e in _traj_log]) for k in keys}
                np.savez(_traj_log_path.replace(".npz", "_exec.npz"), **out)
                logger.info("Exec worker: saved %d exec points to %s", len(_traj_log), _traj_log_path)
            if _traj_raw:
                out_raw = {
                    "t_recv": np.array([e["t_recv"] for e in _traj_raw]),
                    "ts_sched": np.array([e["ts_sched"] for e in _traj_raw]),
                    "action": np.array([e["action"] for e in _traj_raw]),
                }
                np.savez(_traj_log_path.replace(".npz", "_raw.npz"), **out_raw)
                logger.info("Exec worker: saved %d raw actions to %s", len(_traj_raw), _traj_log_path)

    # --- Smoothing: two-stage low-pass filter on consecutive executed actions ---
    #
    # The scheduler does piecewise-linear interpolation of model actions
    # (policy_hz → control_hz).  At each original policy-step boundary the
    # velocity has a subtle discontinuity — this repeats at policy_hz and
    # sounds/feels like a regular "ticking" stutter.
    #
    # Two-stage filter:
    #   1. Moving-average ring  — suppresses per-frame / per-kink noise
    #   2. EMA (exponential)    — enforces temporal continuity across ticks
    #
    # Tuning (env vars, effective at 200 Hz control):
    #   RB_SMOOTH_WINDOW  = MA window size in ticks  (default 4 = 20 ms)
    #      0 or 1 → disabled.  3-5 → light touch.  8+ → heavy.
    #   RB_SMOOTH_ALPHA   = EMA blending factor       (default 0.30)
    #      1.0 → EMA disabled.  0.15-0.30 → moderate.  0.05 → very smooth.
    #   Both default to passthrough when set to 0 / 1.0 respectively.
    _smooth_window = int(os.environ.get("RB_SMOOTH_WINDOW", "4"))
    _smooth_alpha = float(os.environ.get("RB_SMOOTH_ALPHA", "0.40"))
    _raw_ring: collections.deque = collections.deque(maxlen=max(1, _smooth_window))
    _smoothed_action: np.ndarray | None = None

    buffer = TimestampedBuffer(maxlen=300)  # 3s @ 100Hz
    dt = 1.0 / control_hz
    next_tick = time.time()
    last_exec_time = None
    interval_window = collections.deque(maxlen=INTERVAL_WINDOW)
    action_log_count = 0  # log first N actions after each drain for debugging

    while not stop_event.is_set():
        # 1. Drain queue → buffer (non-blocking)
        while True:
            try:
                item = action_queue.get_nowait()
            except queue.Empty:
                break
            ts, action = item
            buffer.insert(ts, action)
            if _traj_log_path:
                _traj_raw.append({
                    "t_recv": float(time.time()),
                    "ts_sched": float(ts),
                    "action": action.astype(np.float32),
                })

        # 2. Tick at control_hz
        time.sleep(max(0, next_tick - time.time()))
        next_tick += dt
        now = time.time()

        # 3. Sample: interpolate between before and after (with fallbacks)
        before = buffer.last_at_or_before(now)
        after = buffer.first_strictly_after(now)

        if before is not None and after is not None:
            # Both sides available: interpolate.
            alpha = (now - before[0]) / max(after[0] - before[0], 1e-9)
            action = before[1] * (1 - alpha) + after[1] * alpha
        elif after is not None:
            # Only future actions (e.g. first batch just arrived): use first.
            action = after[1]
        elif before is not None:
            # Only past actions: hold last known position.
            action = before[1]
        else:
            # Buffer completely empty.
            if last_exec_time is not None:
                last_exec_time = None
                logger.warning("Exec worker: action queue drained")
            action_log_count = 0  # reset on drain
            _smoothed_action = None  # reset smoother so next batch starts clean
            _raw_ring.clear()
            continue

        if _traj_log_path:
            _traj_log.append({
                "t": float(now),
                "l_x": float(action[0]), "l_y": float(action[1]),
                "l_z": float(action[2]), "l_grip": float(action[6]),
                "r_x": float(action[7]), "r_y": float(action[8]),
                "r_z": float(action[9]), "r_grip": float(action[13]),
            })

        # Log first few actions after each drain for debugging
        if action_log_count < 3:
            logger.info(
                "EXEC[%d] L=[%+.4f %+.4f %+.4f] grip=%+.4f | R=[%+.4f %+.4f %+.4f] grip=%+.4f",
                action_log_count,
                action[0], action[1], action[2], action[6],
                action[7], action[8], action[9], action[13],
            )
            action_log_count += 1

        # --- Two-stage smoothing: moving average → EMA ---
        # Stage 1: moving-average ring (suppresses per-kink velocity jumps)
        if _smooth_window > 1:
            _raw_ring.append(action.copy())
            if len(_raw_ring) == _raw_ring.maxlen:
                action = np.mean(list(_raw_ring), axis=0)
            # else: ring not full yet, use raw action (no averaging)

        # Stage 2: EMA for tick-to-tick continuity
        if _smooth_alpha < 1.0:
            if _smoothed_action is None:
                _smoothed_action = action.astype(np.float32).copy()
            else:
                a = _smooth_alpha
                _smoothed_action = _smoothed_action * (1.0 - a) + action * a
            action = _smoothed_action

        exec_start = time.time()
        try:
            _do_execute(robot, action)
        except Exception as e:
            logger.warning("Exec worker: execute failed: %s", e)

        if last_exec_time is not None:
            interval_ms = (exec_start - last_exec_time) * 1000
            interval_window.append(interval_ms)
            if interval_ms > jitter_threshold_ms:
                logger.warning(
                    "EXEC jitter: %.1fms (threshold=%.1fms)",
                    interval_ms, jitter_threshold_ms,
                )
            if len(interval_window) >= 20:
                sorted_iv = sorted(interval_window)
                idx = min(int(len(sorted_iv) * 0.95), len(sorted_iv) - 1)
                p95 = sorted_iv[idx]
                if p95 > p95_threshold_ms:
                    logger.warning(
                        "EXEC p95=%.1fms (threshold=%.1fms, window=%d)",
                        p95, p95_threshold_ms, len(interval_window),
                    )
        last_exec_time = exec_start

    _save_traj_log()
    logger.info("Exec worker: shutting down")
