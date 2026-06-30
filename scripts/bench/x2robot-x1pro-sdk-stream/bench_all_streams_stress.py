#!/usr/bin/env python3
"""Stress test: open all SDK streams simultaneously, measure per-stream stability.

Each stream runs in its own thread on a single SDK connection, mirroring the
real robot server usage.  Collects SDK timestamp intervals (when available)
and wall time intervals for every stream, then reports per-stream stats:

  - FPS (from SDK ts and from wall time)
  - interval mean / p50 / p95 / max / std
  - wall offset (wall - sdk), reflecting transport + processing delay

Usage:
    ssh xr@192.168.31.174
    cd ~/Projects/robot-bridge
    ~/Projects/sdk_robot/.venv/bin/python3 scripts/bench/x2robot-x1pro-sdk-stream/bench_all_streams_stress.py \
        --sdk-url x2://127.0.0.1:50051 --duration 10
"""

import argparse
import threading
import time
from collections import deque

import numpy as np


def extract_ts(msg):
    if hasattr(msg, "header") and msg.header is not None:
        if hasattr(msg.header, "stamp") and msg.header.stamp is not None:
            return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) / 1e9
    return None


class StreamCollector:
    """Collect (wall_ts, sdk_ts) pairs from a single stream in a thread."""

    def __init__(self, name, stream_factory, duration):
        self.name = name
        self.stream_factory = stream_factory
        self.duration = duration
        self.wall_times = []
        self.sdk_times = []
        self._stop = threading.Event()

    def run(self):
        try:
            stream = self.stream_factory()
            t_start = time.time()
            for msg in stream:
                if self._stop.is_set():
                    break
                wall = time.time()
                if wall - t_start > self.duration:
                    break
                sdk = extract_ts(msg)
                self.wall_times.append(wall)
                if sdk is not None:
                    self.sdk_times.append(sdk)
        except Exception as e:
            print(f"  {self.name}: ERROR: {e}")

    def stop(self):
        self._stop.set()


def pct(arr, p):
    if len(arr) == 0:
        return float("nan")
    return float(np.percentile(arr, p))


def report(name, collector):
    wall = collector.wall_times
    sdk = collector.sdk_times
    n = len(wall)

    if n < 2:
        print(f"  {name:30s}: n={n} (insufficient data)")
        return

    wall_intervals = np.diff(wall) * 1000  # ms

    print(f"  {name:30s}: n={n:5d}  "
          f"wall_fps={ (n-1)/(wall[-1]-wall[0]):.1f}  "
          f"wall_intvl p50={pct(wall_intervals,50):.1f} p95={pct(wall_intervals,95):.1f} "
          f"max={wall_intervals.max():.1f} std={wall_intervals.std():.2f}")

    if len(sdk) >= 2:
        sdk_intervals = np.diff(sdk) * 1000
        offsets = [(w - s) * 1000 for w, s in zip(wall, sdk)]
        offsets = np.array(offsets)
        print(f"  {'':30s}  "
              f"sdk_fps={(len(sdk)-1)/(sdk[-1]-sdk[0]):.1f}  "
              f"sdk_intvl p50={pct(sdk_intervals,50):.1f} p95={pct(sdk_intervals,95):.1f} "
              f"max={sdk_intervals.max():.1f} std={sdk_intervals.std():.2f}  "
              f"wall_offset mean={offsets.mean():.1f} p95={pct(offsets,95):.1f}")
    else:
        print(f"  {'':30s}  sdk_ts: not available")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdk-url", default="x2://127.0.0.1:50051")
    parser.add_argument("--duration", type=float, default=10.0)
    parser.add_argument("--level", default="all", choices=["all", "minimal"],
                        help="Stream set: 'all' = 14 streams, 'minimal' = 3 image + 2 pose + 2 gripper")
    args = parser.parse_args()

    from x2robot import connect

    print(f"Connecting to {args.sdk_url} ...")
    robot = connect(args.sdk_url)
    print(f"Connected. Robot model: {robot.get_robot_model()}")
    print(f"Duration: {args.duration}s\n")

    # All streams that the robot server subscribes to
    all_stream_defs = [
        ("pose_l",              robot.left_arm.get_end_pose_stream),
        ("pose_r",              robot.right_arm.get_end_pose_stream),
        ("gripper_l",           robot.left_gripper.get_position_stream),
        ("gripper_r",           robot.right_gripper.get_position_stream),
        ("joint_l",             robot.left_arm.get_joint_states_stream),
        ("joint_r",             robot.right_arm.get_joint_states_stream),
        ("joint_gripper_l",     robot.left_gripper.get_joint_states_stream),
        ("joint_gripper_r",     robot.right_gripper.get_joint_states_stream),
        ("head",                robot.head.get_joint_states_stream),
        ("lift",                robot.lift.get_joint_states_stream),
        ("odom",                robot.chassis.get_odometry_stream),
        ("image_face",          robot.head_camera.get_rgb_video_stream),
        ("image_left",          robot.left_arm_camera.get_video_stream),
        ("image_right",         robot.right_arm_camera.get_video_stream),
    ]

    # Minimal set required for policy inference
    minimal_stream_defs = [
        ("pose_l",              robot.left_arm.get_end_pose_stream),
        ("pose_r",              robot.right_arm.get_end_pose_stream),
        ("gripper_l",           robot.left_gripper.get_position_stream),
        ("gripper_r",           robot.right_gripper.get_position_stream),
        ("image_face",          robot.head_camera.get_rgb_video_stream),
        ("image_left",          robot.left_arm_camera.get_video_stream),
        ("image_right",         robot.right_arm_camera.get_video_stream),
    ]

    level = args.level
    if level == "all":
        stream_defs = all_stream_defs
    elif level == "minimal":
        stream_defs = minimal_stream_defs
    else:
        print(f"Unknown level: {level}, use 'all' or 'minimal'")
        return

    collectors = [StreamCollector(name, factory, args.duration) for name, factory in stream_defs]

    threads = []
    for c in collectors:
        t = threading.Thread(target=c.run, name=c.name, daemon=True)
        t.start()
        threads.append(t)

    print(f"Started {len(threads)} stream threads. Collecting for {args.duration}s ...\n")

    # Wait for all threads to finish (they self-terminate after duration)
    for t in threads:
        t.join(timeout=args.duration + 10)

    print(f"\n{'='*100}")
    print(f"  Results (duration={args.duration}s)")
    print(f"{'='*100}\n")

    for (name, _), c in zip(stream_defs, collectors):
        report(name, c)
        print()

    print("Done.")


if __name__ == "__main__":
    main()
