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
import queue
import sys
import time

import numpy as np
from scipy.spatial.transform import Rotation as Rot
from scipy.spatial.transform import Slerp

from robot_bridge.utils.logging import configure_logging

from .buffers import TimestampedBuffer
from .helpers import array_to_pose_msg, clip_gripper

logger = logging.getLogger(__name__)

INTERVAL_WINDOW = 100


def _setup_logging():
    """Configure logging for the child process (not inherited via spawn).

    Also writes a DIAG log file so the UDP teleop latency investigation
    (the [DIAG exec] lines below) can be read without chasing child-process
    stderr.  /tmp/x1pro_exec_diag.log on the host running the robot server.
    """
    configure_logging(stream=sys.stderr)
    import os
    diag_path = os.environ.get("X1PRO_DIAG_LOG", "/tmp/x1pro_exec_diag.log")
    fh = logging.FileHandler(diag_path)
    fh.setFormatter(logging.Formatter("%(asctime)s.%(msecs)03d %(message)s",
                                       datefmt="%H:%M:%S"))
    logging.getLogger().addHandler(fh)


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


def _interpolate_action(before: np.ndarray, after: np.ndarray, alpha: float) -> np.ndarray:
    """Interpolate xyz/gripper linearly and each arm orientation with SLERP."""
    alpha = float(np.clip(alpha, 0.0, 1.0))
    action = np.asarray(before, dtype=np.float32) * (1.0 - alpha)
    action += np.asarray(after, dtype=np.float32) * alpha
    for offset in (0, 7):
        start = Rot.from_euler("xyz", before[offset + 3:offset + 6])
        end = Rot.from_euler("xyz", after[offset + 3:offset + 6])
        rotations = Rot.from_quat(np.stack([start.as_quat(), end.as_quat()]))
        interpolated = Slerp([0.0, 1.0], rotations)([alpha])[0]
        action[offset + 3:offset + 6] = interpolated.as_euler("xyz")
    return action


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

    from x2robot import connect
    from x2robot.sdk import (
        RobotModeParam,
        RobotWorkMode,
        ManipulatorControlMode,
        ManipulatorControlModeParam,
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

    ready_event.set()

    buffer = TimestampedBuffer(maxlen=300)  # 3s @ 100Hz
    dt = 1.0 / control_hz
    next_tick = time.time()
    last_exec_time = None
    interval_window = collections.deque(maxlen=INTERVAL_WINDOW)

    while not stop_event.is_set():
        # 1. Drain queue → buffer (non-blocking)
        while True:
            try:
                item = action_queue.get_nowait()
            except queue.Empty:
                break
            ts, action = item
            if action is None:
                # Cut marker (clear_actions): drop everything scheduled
                # after ``ts``.  It travels the same queue as the
                # actions, so anything enqueued before the cut and not
                # yet drained is dropped too.
                dropped = buffer.drop_after(ts)
                logger.info("Exec worker: cut, dropped %d queued actions", dropped)
                continue
            buffer.insert(ts, action)

        # 2. Tick at control_hz
        time.sleep(max(0, next_tick - time.time()))
        next_tick += dt
        now = time.time()

        # 3. Sample: interpolate between before and after
        before = buffer.last_at_or_before(now)
        after = buffer.first_strictly_after(now)

        # --- DIAG: which exec branch fires (throttled) ---
        # Every 50 ticks.  If `interp` stays False and we fall into
        # "before only" or "skip", the arm isn't tracking the hand — exec_ts
        # is mis-aligned to `now` (look at [DIAG push] ahead_by on the
        # controller side).  `buf_count` shows backlog size.
        try:
            dbg_n += 1
        except NameError:
            dbg_n = 1
        if dbg_n % 50 == 1:
            before_ts = before[0] if before else None
            after_ts = after[0] if after else None
            branch = "interp" if (before and after) else ("before-only" if before else "skip")
            logger.info(
                "[DIAG exec] now=%.3f before=%s after=%s branch=%s buf=%d",
                now,
                f"{before_ts:.3f}({now-before_ts:.3f}s ago)" if before_ts else "None",
                f"{after_ts:.3f}(in {after_ts-now:.3f}s)" if after_ts else "None",
                branch, len(buffer._timestamps),
            )

        if before is not None and after is not None:
            alpha = (now - before[0]) / max(after[0] - before[0], 1e-9)
            action = _interpolate_action(before[1], after[1], alpha)
        elif before is not None:
            # No future action queued yet — hold the last commanded action.
            # Without this, single-action senders (e.g. VR teleop) never get
            # executed because there is no "after" point to interpolate to.
            action = before[1]
        else:
            action = None

        if action is not None:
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
        elif last_exec_time is not None:
            last_exec_time = None
            logger.warning("Exec worker: action queue drained")

    logger.info("Exec worker: shutting down")
