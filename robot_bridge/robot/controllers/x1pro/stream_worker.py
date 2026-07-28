"""Stream worker process — runs in a separate process to avoid GIL contention.

This process owns its own SDK connection and runs all sensor stream
consumer threads.  Sensor data is sent back to the main process via a
multiprocessing.Queue as ``(stream_name, ts, data)`` tuples.

Because this is a separate process, the GIL of the main process (exec,
get_obs, recorder) does not affect stream data collection.  The stream
threads inside this process still share a GIL, but there is no exec
thread competing — and without GripperTimestampMatcher, the thread
count is much lower.

Streams started in this process (minimal 7-stream set):
  - pose_l, pose_r           (SDK timestamped)
  - gripper_l, gripper_r     (wall clock timestamp — no GripperTimestampMatcher)
  - image_face, image_left, image_right  (run in main process, not here)

Total: 4 threads inside this process + 3 image threads in main process = 7 streams.
"""

import logging
import multiprocessing as mp
import signal
import sys
import threading
import time
from typing import Any, Dict, Optional, Tuple

from robot_bridge.utils.logging import configure_logging

from .helpers import extract_ts, pose_stamped_to_array

logger = logging.getLogger(__name__)


def _setup_logging():
    """Configure logging for the child process (not inherited via spawn)."""
    configure_logging(stream=sys.stderr)

# Stream names — used as keys in the data_queue messages.
STREAM_POSE_L = "pose_l"
STREAM_POSE_R = "pose_r"
STREAM_GRIPPER_L = "gripper_l"
STREAM_GRIPPER_R = "gripper_r"
STREAM_IMAGE_FACE = "image_face"
STREAM_IMAGE_LEFT = "image_left"
STREAM_IMAGE_RIGHT = "image_right"


def _pose_stream_worker(stream, stream_name: str, data_queue: "mp.Queue",
                        stop_event: "mp.Event", counters: dict):
    """Consume a PoseStamped stream, push (name, ts, pose_array) to queue."""
    try:
        for msg in stream:
            if stop_event.is_set():
                break
            ts = extract_ts(msg)
            if ts is None:
                continue
            pose_arr = pose_stamped_to_array(msg)
            data_queue.put((stream_name, ts, pose_arr))
            counters[stream_name] = counters.get(stream_name, 0) + 1
    except Exception as e:
        logger.warning("Stream %s error: %s", stream_name, e)


def _gripper_stream_worker(stream, stream_name: str, data_queue: "mp.Queue",
                           stop_event: "mp.Event", counters: dict):
    """Consume gripper position stream (no SDK timestamp — use wall clock)."""
    try:
        for msg in stream:
            if stop_event.is_set():
                break
            ts = time.time()
            data_queue.put((stream_name, ts, float(msg.position)))
            counters[stream_name] = counters.get(stream_name, 0) + 1
    except Exception as e:
        logger.warning("Stream %s error: %s", stream_name, e)


def stream_worker_main(
    sdk_url: str,
    data_queue: "mp.Queue",
    stop_event: "mp.Event",
    ready_event: "mp.Event",
):
    """Main function for the stream worker process.

    Args:
        sdk_url: SDK connection URL.
        data_queue: Queue to send (stream_name, ts, data) tuples back
            to the main process.
        stop_event: Set when the controller is shutting down.
        ready_event: Set when the SDK connection is established and
            all stream threads are started.
    """
    _setup_logging()

    # Ignore SIGINT so that Ctrl+C is handled only by the main process;
    # this worker exits cleanly when stop_event is set.
    signal.signal(signal.SIGINT, signal.SIG_IGN)

    from x2robot import connect
    from x2robot.sdk import (
        RobotModeParam,
        RobotWorkMode,
        ManipulatorControlMode,
        ManipulatorControlModeParam,
    )

    logger.info("Stream worker: connecting to %s", sdk_url)
    robot = connect(sdk_url)
    logger.info("Stream worker: connected, model=%s", robot.get_robot_model())

    robot.system.set_work_mode(RobotModeParam(mode=RobotWorkMode.SDK))

    # Set manipulator control mode with retry: the exec worker may be
    # running homing() concurrently, and the robot rejects control-mode
    # changes while homing is in progress.
    _mode_set = False
    _mode_retries = 0
    _deadline = 15.0
    _mode_deadline = time.time() + _deadline  # generous timeout (homing + priming)
    while not _mode_set and time.time() < _mode_deadline:
        try:
            robot.robot_control.set_manipulator_control_mode(
                ManipulatorControlModeParam(mode=ManipulatorControlMode.MANIPULATOR_END_POSE)
            )
            _mode_set = True
        except Exception as _e:
            _mode_retries += 1
            _err = str(_e)
            if "homing" in _err.lower():
                logger.info(
                    "Stream worker: robot is homing, retrying in 2s (attempt %d) …",
                    _mode_retries,
                )
                time.sleep(2.0)
            else:
                raise
    if not _mode_set:
        raise RuntimeError(
            "Stream worker: could not set control mode within %.0fs (%d retries)"
            % (_deadline, _mode_retries)
        )
    logger.info("Stream worker: SDK mode, END_POSE control")

    # Start all stream threads inside this process.
    threads = []
    local_stop = threading.Event()
    counters: dict = {}

    def start_stream(name, stream_factory, worker_fn):
        stream = stream_factory()
        t = threading.Thread(
            target=worker_fn, args=(stream, name, data_queue, local_stop, counters),
            name=name, daemon=True,
        )
        t.start()
        threads.append(t)

    # Minimal 7-stream set: 4 state streams here + 3 image streams in main process.
    # Extra streams (joint/head/lift/odom) disabled — SDK degrades at 14 streams.
    start_stream(STREAM_POSE_L, robot.left_arm.get_end_pose_stream, _pose_stream_worker)
    start_stream(STREAM_POSE_R, robot.right_arm.get_end_pose_stream, _pose_stream_worker)
    start_stream(STREAM_GRIPPER_L, robot.left_gripper.get_position_stream, _gripper_stream_worker)
    start_stream(STREAM_GRIPPER_R, robot.right_gripper.get_position_stream, _gripper_stream_worker)

    # Image streams run in the main process (not here) to avoid
    # large JPEG data going through the IPC queue.

    logger.info("Stream worker: %d stream threads started", len(threads))
    ready_event.set()
    start_time = time.time()

    # After 5 seconds, check which streams have produced data
    check_done = False
    while not stop_event.is_set():
        if not check_done and time.time() - start_time >= 5.0:
            check_done = True
            silent = [name for name in [t.name for t in threads] if counters.get(name, 0) == 0]
            if silent:
                logger.warning(
                    "Stream worker: no data from streams: %s (possible SDK fault)",
                    ", ".join(silent),
                )
            else:
                logger.info("Stream worker: all streams producing data")
        time.sleep(0.1)

    local_stop.set()
    for t in threads:
        t.join(timeout=2.0)
    logger.info("Stream worker: shutting down")
