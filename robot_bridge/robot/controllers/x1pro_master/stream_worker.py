"""Stream worker for the master arm controller.

Runs in a separate process to avoid GIL contention.  Connects to the
x2robot SDK and streams master arm end pose + gripper position.

Streams:
  - pose_l, pose_r           (SDK timestamped via PoseStamped.header)
  - gripper_l, gripper_r     (wall clock timestamp — GripperPosition has no header)
"""

import logging
import multiprocessing as mp
import sys
import threading
import time

from robot_bridge.robot.controllers.x1pro.helpers import extract_ts, pose_stamped_to_array

logger = logging.getLogger(__name__)

STREAM_POSE_L = "pose_l"
STREAM_POSE_R = "pose_r"
STREAM_GRIPPER_L = "gripper_l"
STREAM_GRIPPER_R = "gripper_r"


def _setup_logging():
    logging.basicConfig(
        level=logging.INFO,
        force=True,
        stream=sys.stderr,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )


def _pose_stream_worker(stream, stream_name, data_queue, stop_event, counters):
    try:
        for msg in stream:
            if stop_event.is_set():
                break
            ts = extract_ts(msg)
            if ts is None:
                ts = time.time()
            pose_arr = pose_stamped_to_array(msg)
            data_queue.put((stream_name, ts, pose_arr))
            counters[stream_name] = counters.get(stream_name, 0) + 1
    except Exception as e:
        logger.warning("Stream %s error: %s", stream_name, e)


def _gripper_stream_worker(stream, stream_name, data_queue, stop_event, counters):
    try:
        for msg in stream:
            if stop_event.is_set():
                break
            ts = time.time()
            data_queue.put((stream_name, ts, float(msg.position)))
            counters[stream_name] = counters.get(stream_name, 0) + 1
    except Exception as e:
        logger.warning("Stream %s error: %s", stream_name, e)


def stream_worker_main(sdk_url, data_queue, stop_event, ready_event):
    _setup_logging()

    from x2robot import connect

    logger.info("Master stream worker: connecting to %s", sdk_url)
    robot = connect(sdk_url)
    logger.info("Master stream worker: connected, model=%s", robot.get_robot_model())

    threads = []
    local_stop = threading.Event()
    counters = {}

    def start_stream(name, stream_factory, worker_fn):
        stream = stream_factory()
        t = threading.Thread(
            target=worker_fn, args=(stream, name, data_queue, local_stop, counters),
            name=name, daemon=True,
        )
        t.start()
        threads.append(t)

    start_stream(STREAM_POSE_L, robot.master_left_arm.get_end_pose_stream, _pose_stream_worker)
    start_stream(STREAM_POSE_R, robot.master_right_arm.get_end_pose_stream, _pose_stream_worker)
    start_stream(STREAM_GRIPPER_L, robot.master_left_arm.get_gripper_state_stream, _gripper_stream_worker)
    start_stream(STREAM_GRIPPER_R, robot.master_right_arm.get_gripper_state_stream, _gripper_stream_worker)

    logger.info("Master stream worker: %d stream threads started", len(threads))
    ready_event.set()
    start_time = time.time()

    check_done = False
    while not stop_event.is_set():
        if not check_done and time.time() - start_time >= 5.0:
            check_done = True
            silent = [name for name in [t.name for t in threads] if counters.get(name, 0) == 0]
            if silent:
                logger.warning(
                    "Master stream worker: no data from streams: %s",
                    ", ".join(silent),
                )
            else:
                logger.info("Master stream worker: all streams producing data")
        time.sleep(0.1)

    local_stop.set()
    for t in threads:
        t.join(timeout=2.0)
    logger.info("Master stream worker: shutting down")
