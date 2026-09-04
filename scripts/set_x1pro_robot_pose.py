#!/usr/bin/env python3
"""部署阶段设置 X1 Pro 的腰高与头部姿态。"""

import argparse
import json

from robot_bridge.robot.x1pro_pose import apply_pose, validate_pose


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sdk-url", default="x2://127.0.0.1:50051")
    parser.add_argument("--lift", required=True, type=float, help="腰高，m")
    parser.add_argument("--head-yaw", required=True, type=float, help="头部 yaw，rad")
    parser.add_argument("--head-pitch", required=True, type=float, help="头部 pitch，rad")
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args()

    pose = validate_pose(args.lift, args.head_yaw, args.head_pitch)
    from x2robot import connect

    robot = connect(args.sdk_url)
    current = apply_pose(robot, pose, timeout=args.timeout)
    print(json.dumps({"target": pose.as_dict(), "current": current.as_dict()}))


if __name__ == "__main__":
    main()
