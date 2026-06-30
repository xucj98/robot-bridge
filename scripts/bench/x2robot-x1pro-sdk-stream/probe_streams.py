#!/usr/bin/env python3
"""Probe all available x2robot SDK streams on X1 Pro.

For each stream, collect ~5 seconds of data and report:
- Message type and attributes
- Data dimensions
- Whether timestamp is available
- Frame count and measured frequency

Usage:
    python scripts/bench/x2robot-x1pro-sdk-stream/probe_streams.py --sdk-url x2://192.168.31.174:50051
"""

import argparse
import time
import threading
from collections import defaultdict


def extract_ts(msg):
    """Extract ROS timestamp from header.stamp."""
    if hasattr(msg, "header") and msg.header is not None:
        if hasattr(msg.header, "stamp") and msg.header.stamp is not None:
            return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) / 1e9
    return None


def describe_msg(msg, prefix="  "):
    """Describe a message's attributes and types."""
    lines = []
    for attr in sorted(dir(msg)):
        if attr.startswith("_"):
            continue
        try:
            val = getattr(msg, attr)
        except Exception:
            continue
        if callable(val):
            continue
        if attr in ("header",):
            ts = extract_ts(msg)
            lines.append(f"{prefix}{attr}: (timestamp={ts})")
            continue
        # Describe value
        if hasattr(val, "position") and hasattr(val, "orientation"):
            lines.append(f"{prefix}{attr}: Pose(position={val.position}, orientation={val.orientation})")
        elif hasattr(val, "position") and isinstance(val.position, (list, tuple)):
            lines.append(f"{prefix}{attr}: positions={list(val.position)}")
        elif hasattr(val, "position") and isinstance(val.position, (int, float)):
            lines.append(f"{prefix}{attr}: position={val.position}")
        elif isinstance(val, (list, tuple)):
            lines.append(f"{prefix}{attr}: list[{len(val)}] = {list(val)[:5]}...")
        elif isinstance(val, (int, float, str, bool)):
            lines.append(f"{prefix}{attr}: {type(val).__name__} = {val}")
        elif hasattr(val, "data"):
            lines.append(f"{prefix}{attr}: data(len={len(val.data) if hasattr(val, '__len__') else '?'})")
        elif hasattr(val, "x") or hasattr(val, "y"):
            parts = []
            for c in ["x", "y", "z", "w"]:
                if hasattr(val, c):
                    parts.append(f"{c}={getattr(val, c)}")
            lines.append(f"{prefix}{attr}: {parts}")
        else:
            lines.append(f"{prefix}{attr}: {type(val).__name__}")
    return lines


def probe_stream(name, stream_factory, duration=5.0):
    """Probe a single stream for a given duration."""
    print(f"\n{'='*60}")
    print(f"  {name}")
    print(f"{'='*60}")

    try:
        stream = stream_factory()
    except Exception as e:
        print(f"  [SKIP] Cannot create stream: {e}")
        return

    frames = []
    timestamps = []
    first_msg_desc = []
    started = False

    try:
        for msg in stream:
            if not started:
                started = True
                first_msg_desc = describe_msg(msg)
            ts = extract_ts(msg)
            timestamps.append(ts)
            frames.append(msg)
            if len(frames) >= 2 and time.time() - start_time > duration:
                break
            if len(frames) == 1:
                start_time = time.time()
    except Exception as e:
        print(f"  [ERROR] Stream iteration failed: {e}")
        return

    if not frames:
        print("  [SKIP] No frames received")
        return

    elapsed = time.time() - start_time if started else 0
    count = len(frames)
    fps = count / elapsed if elapsed > 0 else 0

    print(f"  Frames received : {count}")
    print(f"  Elapsed         : {elapsed:.2f} s")
    print(f"  Measured FPS    : {fps:.1f}")
    print(f"  Has timestamp   : {timestamps[0] is not None}")
    if timestamps[0] is not None:
        valid_ts = [t for t in timestamps if t is not None]
        if len(valid_ts) >= 2:
            intervals = [valid_ts[i+1] - valid_ts[i] for i in range(len(valid_ts)-1)]
            avg_interval = sum(intervals) / len(intervals)
            print(f"  Avg interval    : {avg_interval*1000:.2f} ms")
            print(f"  SDK FPS         : {1.0/avg_interval:.1f}" if avg_interval > 0 else "")
            print(f"  First ts        : {valid_ts[0]:.6f}")
            print(f"  Last ts         : {valid_ts[-1]:.6f}")

    if first_msg_desc:
        print(f"\n  First message attributes:")
        for line in first_msg_desc[:30]:
            print(line)


def main():
    p = argparse.ArgumentParser(description="Probe x2robot SDK streams on X1 Pro")
    p.add_argument("--sdk-url", default="x2://127.0.0.1:50051")
    p.add_argument("--duration", type=float, default=5.0)
    args = p.parse_args()

    from x2robot import connect
    robot = connect(args.sdk_url)
    print(f"Connected to robot model: {robot.get_robot_model()}")

    # List all available components
    components = []
    for attr in sorted(dir(robot)):
        if attr.startswith("_"):
            continue
        val = getattr(robot, attr, None)
        if val is None or callable(val):
            continue
        components.append(attr)
    print(f"\nAvailable components: {components}")

    # Define streams to probe
    streams = {}

    # Arm streams
    if hasattr(robot, "left_arm"):
        streams["left_arm.get_end_pose_stream"] = lambda: robot.left_arm.get_end_pose_stream()
        streams["left_arm.get_joint_states_stream"] = lambda: robot.left_arm.get_joint_states_stream()
    if hasattr(robot, "right_arm"):
        streams["right_arm.get_end_pose_stream"] = lambda: robot.right_arm.get_end_pose_stream()
        streams["right_arm.get_joint_states_stream"] = lambda: robot.right_arm.get_joint_states_stream()

    # Gripper streams
    if hasattr(robot, "left_gripper"):
        streams["left_gripper.get_joint_states_stream"] = lambda: robot.left_gripper.get_joint_states_stream()
        if hasattr(robot.left_gripper, "get_position_stream"):
            streams["left_gripper.get_position_stream"] = lambda: robot.left_gripper.get_position_stream()
    if hasattr(robot, "right_gripper"):
        streams["right_gripper.get_joint_states_stream"] = lambda: robot.right_gripper.get_joint_states_stream()
        if hasattr(robot.right_gripper, "get_position_stream"):
            streams["right_gripper.get_position_stream"] = lambda: robot.right_gripper.get_position_stream()

    # Head streams
    if hasattr(robot, "head"):
        if hasattr(robot.head, "get_joint_states_stream"):
            streams["head.get_joint_states_stream"] = lambda: robot.head.get_joint_states_stream()
        if hasattr(robot.head, "get_end_pose_stream"):
            streams["head.get_end_pose_stream"] = lambda: robot.head.get_end_pose_stream()

    # Lift streams
    if hasattr(robot, "lift"):
        if hasattr(robot.lift, "get_lift_position_stream"):
            streams["lift.get_lift_position_stream"] = lambda: robot.lift.get_lift_position_stream()
        if hasattr(robot.lift, "get_joint_states_stream"):
            streams["lift.get_joint_states_stream"] = lambda: robot.lift.get_joint_states_stream()

    # Camera streams
    if hasattr(robot, "head_camera"):
        if hasattr(robot.head_camera, "get_video_stream"):
            streams["head_camera.get_video_stream"] = lambda: robot.head_camera.get_video_stream()
        if hasattr(robot.head_camera, "get_rgb_video_stream"):
            streams["head_camera.get_rgb_video_stream"] = lambda: robot.head_camera.get_rgb_video_stream()
    if hasattr(robot, "left_arm_camera"):
        if hasattr(robot.left_arm_camera, "get_video_stream"):
            streams["left_arm_camera.get_video_stream"] = lambda: robot.left_arm_camera.get_video_stream()
        if hasattr(robot.left_arm_camera, "get_rgb_video_stream"):
            streams["left_arm_camera.get_rgb_video_stream"] = lambda: robot.left_arm_camera.get_rgb_video_stream()
    if hasattr(robot, "right_arm_camera"):
        if hasattr(robot.right_arm_camera, "get_video_stream"):
            streams["right_arm_camera.get_video_stream"] = lambda: robot.right_arm_camera.get_video_stream()
        if hasattr(robot.right_arm_camera, "get_rgb_video_stream"):
            streams["right_arm_camera.get_rgb_video_stream"] = lambda: robot.right_arm_camera.get_rgb_video_stream()

    # Chassis streams
    if hasattr(robot, "chassis"):
        for method in ["get_odometry_stream", "get_imu_stream", "get_pose_stream"]:
            if hasattr(robot.chassis, method):
                streams[f"chassis.{method}"] = getattr(robot.chassis, method)

    # Wrench streams
    if hasattr(robot, "left_arm"):
        if hasattr(robot.left_arm, "get_wrench_ext_world_stream"):
            streams["left_arm.get_wrench_ext_world_stream"] = lambda: robot.left_arm.get_wrench_ext_world_stream()
        if hasattr(robot.left_arm, "get_wrench_ext_local_stream"):
            streams["left_arm.get_wrench_ext_local_stream"] = lambda: robot.left_arm.get_wrench_ext_local_stream()
    if hasattr(robot, "right_arm"):
        if hasattr(robot.right_arm, "get_wrench_ext_world_stream"):
            streams["right_arm.get_wrench_ext_world_stream"] = lambda: robot.right_arm.get_wrench_ext_world_stream()
        if hasattr(robot.right_arm, "get_wrench_ext_local_stream"):
            streams["right_arm.get_wrench_ext_local_stream"] = lambda: robot.right_arm.get_wrench_ext_local_stream()

    print(f"\nFound {len(streams)} potential streams to probe")
    print(f"Duration per stream: {args.duration}s")

    for name, factory in streams.items():
        probe_stream(name, factory, args.duration)

    print(f"\n{'='*60}")
    print("Done.")


if __name__ == "__main__":
    main()
