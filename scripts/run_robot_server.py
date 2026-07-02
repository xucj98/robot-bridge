#!/usr/bin/env python3
"""Thin entry point for the robot server.

Usage:
    python scripts/run_robot_server.py \
        --config configs/robot_controllers/x1pro.yaml \
        --host 0.0.0.0 \
        --port 9000 \
        --overrides \
            params.sdk_url=x2://192.168.31.174:50051
"""

import argparse
import logging

from robot_bridge.config import load_config, apply_overrides
from robot_bridge.robot.server import create_robot_server_from_config


def main():
    p = argparse.ArgumentParser(description="Robot server")
    p.add_argument("--config", required=True, help="Path to controller config YAML")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=9000)
    p.add_argument("--udp-port", type=int, default=None, help="UDP listen port (for teleop push_action)")
    p.add_argument("--overrides", nargs="*", default=[], help="Config overrides: key=value (YAML-parsed)")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        force=True,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    config = load_config(args.config)
    config = apply_overrides(config, args.overrides)

    server = create_robot_server_from_config(config, host=args.host, port=args.port, udp_port=args.udp_port)

    logging.getLogger(__name__).info(
        "Robot server starting (controller=%s, port=%d, udp_port=%s)",
        config["controller"], args.port,
        args.udp_port if args.udp_port else "off",
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
