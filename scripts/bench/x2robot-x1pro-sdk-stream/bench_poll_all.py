#!/usr/bin/env python3
"""Benchmark single-shot (poll) APIs for all data sources at a target frequency.

Instead of streaming, each data source is polled at a fixed frequency (default
60Hz) using the non-streaming get_*() methods.  This avoids opening 14
concurrent gRPC streams, which can overwhelm the SDK on the robot.

Reports per-source: achieved FPS, wall interval stats, latency (call time).

Usage:
    ~/Projects/sdk_robot/.venv/bin/python3 scripts/bench/x2robot-x1pro-sdk-stream/bench_poll_all.py \
        --sdk-url x2://192.168.31.174:50051 --hz 60 --duration 10
"""

import argparse
import threading
import time

import numpy as np


def extract_ts(msg):
    if hasattr(msg, "header") and msg.header is not None:
        if hasattr(msg.header, "stamp") and msg.header.stamp is not None:
            return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) / 1e9
    return None


def poll_worker(name, getter, hz, duration, results):
    """Poll a single getter at target frequency, record timings."""
    dt = 1.0 / hz
    wall_times = []
    call_times = []  # time spent in the getter call
    sdk_times = []

    deadline = time.time() + duration
    while time.time() < deadline:
        t0 = time.time()
        try:
            msg = getter()
        except Exception as e:
            print(f"  {name}: error: {e}")
            time.sleep(dt)
            continue
        t1 = time.time()

        wall_times.append(t1)
        call_times.append((t1 - t0) * 1000)
        ts = extract_ts(msg)
        if ts is not None:
            sdk_times.append(ts)

        # Sleep to maintain target frequency
        remaining = dt - (t1 - t0)
        if remaining > 0:
            time.sleep(remaining)

    results[name] = {
        "wall_times": wall_times,
        "call_times": call_times,
        "sdk_times": sdk_times,
    }


def pct(arr, p):
    if len(arr) == 0:
        return float("nan")
    return float(np.percentile(arr, p))


def report(name, data):
    wall = data["wall_times"]
    calls = data["call_times"]
    sdk = data["sdk_times"]
    n = len(wall)

    if n < 2:
        print(f"  {name:30s}: n={n} (insufficient data)")
        return

    wall_intervals = np.diff(wall) * 1000

    print(f"  {name:30s}: n={n:5d}  "
          f"fps={ (n-1)/(wall[-1]-wall[0]):.1f}  "
          f"wall_intvl p50={pct(wall_intervals,50):.1f} p95={pct(wall_intervals,95):.1f} "
          f"max={wall_intervals.max():.1f}  "
          f"call_time p50={pct(calls,50):.1f} p95={pct(calls,95):.1f}ms")

    if len(sdk) >= 2:
        sdk_intervals = np.diff(sdk) * 1000
        offsets = np.array([(w - s) * 1000 for w, s in zip(wall, sdk)])
        print(f"  {'':30s}  "
              f"sdk_intvl p50={pct(sdk_intervals,50):.1f} p95={pct(sdk_intervals,95):.1f} "
              f"std={sdk_intervals.std():.2f}  "
              f"wall_offset mean={offsets.mean():.1f} p95={pct(offsets,95):.1f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sdk-url", default="x2://127.0.0.1:50051")
    parser.add_argument("--hz", type=float, default=60.0, help="Target poll frequency")
    parser.add_argument("--duration", type=float, default=10.0)
    args = parser.parse_args()

    from x2robot import connect

    print(f"Connecting to {args.sdk_url} ...")
    robot = connect(args.sdk_url)
    print(f"Connected. Robot model: {robot.get_robot_model()}")
    print(f"Target: {args.hz}Hz, Duration: {args.duration}s\n")

    poll_defs = [
        ("pose_l",          robot.left_arm.get_end_pose),
        ("pose_r",          robot.right_arm.get_end_pose),
        ("gripper_l",       robot.left_gripper.get_position),
        ("gripper_r",       robot.right_gripper.get_position),
        ("joint_l",         robot.left_arm.get_joint_states),
        ("joint_r",         robot.right_arm.get_joint_states),
        ("head",            robot.head.get_pose),
        ("lift",            robot.lift.get_lift_position),
        ("odom",            robot.chassis.get_odometry),
        ("image_face",      robot.head_camera.get_rgb_image),
        ("image_left",      robot.left_arm_camera.get_raw_image),
        ("image_right",     robot.right_arm_camera.get_raw_image),
    ]

    results = {}
    threads = []
    for name, getter in poll_defs:
        t = threading.Thread(
            target=poll_worker,
            args=(name, getter, args.hz, args.duration, results),
            name=name,
            daemon=True,
        )
        t.start()
        threads.append(t)

    print(f"Started {len(threads)} poll threads at {args.hz}Hz. Collecting for {args.duration}s ...\n")

    for t in threads:
        t.join(timeout=args.duration + 10)

    print(f"\n{'='*100}")
    print(f"  Results ({args.hz}Hz target, {args.duration}s)")
    print(f"{'='*100}\n")

    for name, _ in poll_defs:
        data = results.get(name)
        if data:
            report(name, data)
            print()

    print("Done.")


if __name__ == "__main__":
    main()
