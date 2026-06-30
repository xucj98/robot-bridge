"""Exec worker process — runs in a separate process to avoid GIL contention.

This process owns its own SDK connection and executes actions at their
scheduled timestamps.  Actions are received from the main process via
a multiprocessing.Queue as ``(ts, action)`` tuples.

The exec loop:
  1. Receive actions from the queue.
  2. For each action, sleep until its timestamp, then execute it.
  3. Repeat.

Because this is a separate process, the GIL of the main process
(stream workers, get_obs, recorder) does not affect exec timing.

Logging: child processes spawned via ``multiprocessing.spawn`` do not
inherit the parent's logging configuration.  ``_setup_logging`` is
called at the top of ``exec_worker_main`` to configure logging to
stderr (which nohup captures to the same log file as the parent).
"""

import collections
import logging
import multiprocessing as mp
import queue
import sys
import time

from .helpers import array_to_pose_msg, clip_gripper

logger = logging.getLogger(__name__)

# Rolling window for interval statistics.
INTERVAL_WINDOW = 100


def _setup_logging():
    """Configure logging for the child process (not inherited via spawn)."""
    logging.basicConfig(
        level=logging.INFO,
        force=True,
        stream=sys.stderr,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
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
        action_queue: Queue of items.  Each item is either:
            - (ts, action_np): execute action at wall-clock time ts.
            - ("homing",): send homing command immediately.
            - None: shutdown sentinel.
        stop_event: Set when the controller is shutting down.
        ready_event: Set when the SDK connection is established and
            the robot is configured.
        control_hz: Control frequency in Hz.  The target action interval
            is 1000/control_hz ms; jitter warnings fire at 2x that.
    """
    _setup_logging()

    from x2robot import connect
    from x2robot.sdk import (
        RobotModeParam,
        RobotWorkMode,
        ManipulatorControlMode,
        ManipulatorControlModeParam,
        GripperPosition,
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
    logger.info("Exec worker: SDK mode, END_POSE control (control_hz=%.0f, target=%.1fms)", control_hz, target_interval_ms)

    ready_event.set()

    last_exec_time = None
    interval_window = collections.deque(maxlen=INTERVAL_WINDOW)

    while not stop_event.is_set():
        try:
            item = action_queue.get(timeout=0.01)
        except queue.Empty:
            # Queue drained — reset last_exec_time so the next action's
            # interval is not measured across the gap.
            if last_exec_time is not None:
                logger.warning("Exec worker: action queue drained")
                last_exec_time = None
            continue

        if item is None:
            break

        if item == ("homing",):
            try:
                robot.robot_control.homing()
            except Exception as e:
                logger.warning("Exec worker: homing failed: %s", e)
            continue

        ts, action = item
        remaining = ts - time.time()
        if remaining > 0:
            time.sleep(remaining)

        exec_start = time.time()
        try:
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
                sorted_intervals = sorted(interval_window)
                idx = min(int(len(sorted_intervals) * 0.95), len(sorted_intervals) - 1)
                p95 = sorted_intervals[idx]
                if p95 > p95_threshold_ms:
                    logger.warning(
                        "EXEC p95=%.1fms (threshold=%.1fms, window=%d)",
                        p95, p95_threshold_ms, len(interval_window),
                    )
        last_exec_time = exec_start

    logger.info("Exec worker: shutting down")
