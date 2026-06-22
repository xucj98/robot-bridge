#!/usr/bin/env python3
"""Thin entry point for the robot server."""

import argparse
import logging


def main():
    logging.basicConfig(
        level=logging.INFO,
        force=True,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    p = argparse.ArgumentParser(description="Robot server")
    p.add_argument("--controller", default="x2robot", choices=["x2robot", "mock"])
    p.add_argument("--sdk-url", default="x2://192.168.31.174:50051")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--control-hz", type=float, default=200.0)
    p.add_argument("--blocking-execute", action="store_true")
    args = p.parse_args()

    if args.controller == "x2robot":
        from robot_bridge.robot.controllers.x2robot import X2RobotController
        controller = X2RobotController(sdk_url=args.sdk_url)
    elif args.controller == "mock":
        from robot_bridge.robot.controllers.mock import MockRobotController
        controller = MockRobotController()
    else:
        raise ValueError(f"Unknown controller: {args.controller}")

    from robot_bridge.robot.server import create_robot_server, RobotServerArgs

    server = create_robot_server(
        controller,
        RobotServerArgs(
            host=args.host,
            port=args.port,
            control_hz=args.control_hz,
            blocking_execute=args.blocking_execute,
        ),
    )

    logging.getLogger(__name__).info(
        "Robot server starting (controller=%s, port=%d)", args.controller, args.port
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
