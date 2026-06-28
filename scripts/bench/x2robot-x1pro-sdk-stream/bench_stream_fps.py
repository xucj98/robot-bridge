#!/usr/bin/env python3
"""Benchmark x2robot SDK streaming APIs — measure frame rates and timestamps.

Tests the following streams for ~5 seconds each:
  - left_arm.get_end_pose_stream()
  - right_arm.get_end_pose_stream()
  - left_gripper.get_joint_states_stream()
  - right_gripper.get_joint_states_stream()
  - head_camera.get_rgb_video_stream()
  - left_arm_camera.get_video_stream()
  - right_arm_camera.get_video_stream()
  - left_arm.get_joint_states_stream()
  - right_arm.get_joint_states_stream()

Reports: count, mean interval, mean FPS, timestamp stats.

Usage:
    python scripts/bench/x2robot-x1pro-sdk-stream/bench_stream_fps.py --sdk-url x2://192.168.31.174:50051
"""

import argparse
import statistics
import time

import numpy as np


def extract_ts(msg):
    """Extract ROS timestamp from header.stamp."""
    if hasattr(msg, "header") and hasattr(msg.header, "stamp"):
        return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) / 1e9
    return None


def bench_stream(name, stream_factory, duration=5.0):
    """Benchmark a single stream for a given duration.

    Args:
        name: human-readable label.
        stream_factory: callable that returns a fresh iterator.
        duration: how long to collect frames (wall-clock seconds).
    """
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    wall_times = []
    sdk_times = []
    sizes = []

    t_start = time.time()
    stream = stream_factory()

    try:
        for msg in stream:
            t_now = time.time()
            if t_now - t_start > duration:
                break

            wall_times.append(t_now)
            ts = extract_ts(msg)
            if ts is not None:
                sdk_times.append(ts)

            if hasattr(msg, "data"):
                sizes.append(len(msg.data))
            elif hasattr(msg, "pose"):
                sizes.append(None)
            elif hasattr(msg, "position"):
                sizes.append(len(msg.position) if msg.position else 0)

    except Exception as e:
        print(f"  ERROR: {e}")
        return

    n = len(wall_times)
    if n < 2:
        print(f"  Not enough frames: {n}")
        return

    wall_intervals = [
        wall_times[i + 1] - wall_times[i] for i in range(len(wall_times) - 1)
    ]
    wall_elapsed = wall_times[-1] - wall_times[0]
    wall_fps = (n - 1) / wall_elapsed if wall_elapsed > 0 else 0

    print(f"  frames:         {n}")
    print(f"  wall elapsed:   {wall_elapsed:.3f}s")
    print(f"  wall FPS:       {wall_fps:.1f}")
    print(f"  wall interval:  mean={statistics.mean(wall_intervals)*1000:.2f}ms"
          f"  min={min(wall_intervals)*1000:.2f}ms"
          f"  max={max(wall_intervals)*1000:.2f}ms"
          f"  std={statistics.stdev(wall_intervals)*1000:.2f}ms")

    if len(sdk_times) >= 2:
        sdk_intervals = [
            sdk_times[i + 1] - sdk_times[i] for i in range(len(sdk_times) - 1)
        ]
        sdk_elapsed = sdk_times[-1] - sdk_times[0]
        sdk_fps = (len(sdk_times) - 1) / sdk_elapsed if sdk_elapsed > 0 else 0

        print(f"  sdk timestamp:  present={len(sdk_times)}/{n}")
        print(f"  sdk elapsed:    {sdk_elapsed:.3f}s")
        print(f"  sdk FPS:        {sdk_fps:.1f}")
        print(f"  sdk interval:   mean={statistics.mean(sdk_intervals)*1000:.2f}ms"
              f"  min={min(sdk_intervals)*1000:.2f}ms"
              f"  max={max(sdk_intervals)*1000:.2f}ms"
              f"  std={statistics.stdev(sdk_intervals)*1000:.2f}ms")

        # Check clock offset between SDK timestamp and wall clock
        offsets = [w - s for w, s in zip(wall_times, sdk_times)]
        print(f"  clock offset:   mean={statistics.mean(offsets)*1000:.2f}ms"
              f"  std={statistics.stdev(offsets)*1000:.2f}ms"
              f"  (wall - sdk)")
    else:
        print(f"  sdk timestamp:  NOT available ({len(sdk_times)}/{n})")

    if sizes and sizes[0] is not None:
        valid_sizes = [s for s in sizes if s is not None]
        if valid_sizes:
            print(f"  data size:      mean={statistics.mean(valid_sizes):.0f} bytes"
                  f"  min={min(valid_sizes)} max={max(valid_sizes)}")


def main():
    parser = argparse.ArgumentParser(description="Benchmark x2robot stream APIs")
    parser.add_argument("--sdk-url", default="x2://127.0.0.1:50051")
    parser.add_argument("--duration", type=float, default=5.0, help="Seconds per stream")
    args = parser.parse_args()

    from x2robot import connect

    print(f"Connecting to {args.sdk_url} ...")
    robot = connect(args.sdk_url)
    print(f"Connected. Robot model: {robot.get_robot_model()}")
    print(f"Duration per stream: {args.duration}s")

    D = args.duration

    # --- End pose streams ---
    bench_stream(
        "left_arm.get_end_pose_stream()",
        robot.left_arm.get_end_pose_stream,
        D,
    )
    bench_stream(
        "right_arm.get_end_pose_stream()",
        robot.right_arm.get_end_pose_stream,
        D,
    )

    # --- Gripper joint states streams ---
    bench_stream(
        "left_gripper.get_joint_states_stream()",
        robot.left_gripper.get_joint_states_stream,
        D,
    )
    bench_stream(
        "right_gripper.get_joint_states_stream()",
        robot.right_gripper.get_joint_states_stream,
        D,
    )

    # --- Arm joint states streams ---
    bench_stream(
        "left_arm.get_joint_states_stream()",
        robot.left_arm.get_joint_states_stream,
        D,
    )
    bench_stream(
        "right_arm.get_joint_states_stream()",
        robot.right_arm.get_joint_states_stream,
        D,
    )

    # --- Camera streams ---
    bench_stream(
        "head_camera.get_rgb_video_stream()",
        robot.head_camera.get_rgb_video_stream,
        D,
    )
    bench_stream(
        "left_arm_camera.get_video_stream()",
        robot.left_arm_camera.get_video_stream,
        D,
    )
    bench_stream(
        "right_arm_camera.get_video_stream()",
        robot.right_arm_camera.get_video_stream,
        D,
    )

    print("\nDone.")


if __name__ == "__main__":
    main()
