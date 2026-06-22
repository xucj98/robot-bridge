#!/usr/bin/env python3
"""Thin entry point for the robot server.

Usage:
    python scripts/run_robot_server.py \
        --config configs/robot_controllers/x2robot.yaml \
        --host 0.0.0.0 \
        --port 9000 \
        --overrides \
            params.sdk_url=x2://192.168.31.174:50051
"""

import argparse
import logging
import sys

from robot_bridge.config import load_config, apply_overrides


def main():
    p = argparse.ArgumentParser(description="Robot server")
    p.add_argument("--config", required=True, help="Path to controller config YAML")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--overrides", nargs="*", default=[], help="Config overrides: key=value (YAML-parsed)")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        force=True,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    config = load_config(args.config)
    config = apply_overrides(config, args.overrides)

    controller_name = config["controller"]
    params = config.get("params", {})

    if controller_name == "x2robot":
        from robot_bridge.robot.controllers.x2robot import X2RobotController
        controller = X2RobotController(params)
    elif controller_name == "x2robot_offline":
        from robot_bridge.robot.controllers.x2robot_offline import X2RobotOfflineController
        controller = X2RobotOfflineController(params)
    elif controller_name == "mock":
        from robot_bridge.robot.controllers.mock import MockRobotController
        controller = MockRobotController(params)
    else:
        print(f"Unknown controller: {controller_name}", file=sys.stderr)
        sys.exit(1)

    from robot_bridge.robot.server import create_robot_server

    server = create_robot_server(controller, host=args.host, port=args.port)

    logging.getLogger(__name__).info(
        "Robot server starting (controller=%s, port=%d, control_hz=%s)",
        controller_name, args.port, controller.control_hz,
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
