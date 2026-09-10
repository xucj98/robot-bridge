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
    execution_event_queue: "mp.Queue | None" = None,
):
    """Main function for the exec worker process.

    Args:
        sdk_url: SDK connection URL.
        action_queue: Queue of ``(ts, action_np, epoch, complete_endpoint)``
            tuples — execute action at wall-clock time ``ts``. A true
            ``complete_endpoint`` makes the worker send the final accepted
            execute command once even without a later interpolation endpoint.
            Two- and three-item legacy tuples remain valid for local tools
            and keep interpolation-only endpoint behavior.
        stop_event: Set when the controller is shutting down.
        ready_event: Set when the SDK connection is established.
        control_hz: Tick frequency for sampling + execution.
        execution_event_queue: Optional queue back to the controller.  A
            successful transport hand-off emits ``(command_ts, handoff_ts,
            action, epoch)`` so scheduler feedback can count actual worker
            processing instead of scheduled timestamps.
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
    last_sent_action = None
    last_terminal_command = None

    while not stop_event.is_set():
        # 1. Drain queue → buffer (non-blocking)
        while True:
            try:
                item = action_queue.get_nowait()
            except queue.Empty:
                break
            if len(item) == 2:
                ts, action = item
                epoch = 0
                complete_endpoint = False
            elif len(item) == 3:
                ts, action, epoch = item
                complete_endpoint = False
            else:
                ts, action, epoch, complete_endpoint = item
            if action is None:
                # Cut marker (clear_actions): a timestamp-only truncation
                # leaves an overdue, unprocessed proposal as ``before`` for
                # the first post-cut interpolation.  Replace every proposed
                # endpoint with the actual action last sent by this worker.
                # The marker travels FIFO with actions, so it also covers
                # commands the worker had not drained before the cut.
                dropped = buffer.count_after(float("-inf"))
                buffer.clear()
                if last_sent_action is not None:
                    buffer.insert(ts, (last_sent_action.copy(), epoch, False))
                last_terminal_command = None
                logger.info("Exec worker: cut, dropped %d queued actions", dropped)
                continue
            buffer.insert(ts, (action, epoch, bool(complete_endpoint)))

        # 2. Tick at control_hz
        time.sleep(max(0, next_tick - time.time()))
        next_tick += dt
        now = time.time()

        # 3. Sample: interpolate between before and after
        before = buffer.last_at_or_before(now)
        after = buffer.first_strictly_after(now)

        if before is not None and after is not None:
            before_action, before_epoch, _ = before[1]
            after_action, _, _ = after[1]
            alpha = (now - before[0]) / max(after[0] - before[0], 1e-9)
            action = before_action * (1 - alpha) + after_action * alpha
            terminal_command = None

        elif before is not None:
            before_action, before_epoch, complete_endpoint = before[1]
            terminal_command = (before[0], before_epoch)
            if not complete_endpoint or terminal_command == last_terminal_command:
                if last_exec_time is not None:
                    last_exec_time = None
                    logger.warning("Exec worker: action queue drained")
                continue
            # The final accepted command lacks an ``after`` endpoint to
            # interpolate toward. Send it once and report the same successful
            # worker hand-off evidence used for earlier rows.
            action = before_action

        else:
            if last_exec_time is not None:
                last_exec_time = None
                logger.warning("Exec worker: action queue drained")
            continue

        if before is not None:
            exec_start = time.time()
            try:
                _do_execute(robot, action)
            except Exception as e:
                logger.warning("Exec worker: execute failed: %s", e)
            else:
                last_sent_action = action.copy()
                if execution_event_queue is not None:
                    # ``before`` identifies the scheduled controller command
                    # whose interval actually reached this worker.  Report a
                    # post-send timestamp so an observation cannot claim it
                    # before the transport call completed.
                    execution_event_queue.put(
                        (before[0], time.time(), last_sent_action, before_epoch)
                    )
                if terminal_command is not None:
                    last_terminal_command = terminal_command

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

    logger.info("Exec worker: shutting down")
