#!/usr/bin/env python3
"""Thin entry point for the policy server.

Usage:
    python scripts/run_policy_server.py \
        --config configs/policy_backends/openpi.yaml \
        --host 0.0.0.0 \
        --port 8000 \
        --overrides \
            params.policy_config=config-name \
            params.policy_dir=/path/to/checkpoint/
"""

import argparse
import logging

from robot_bridge.config import load_config, apply_overrides
from robot_bridge.policy.server import create_policy_server_from_config


def main():
    p = argparse.ArgumentParser(description="Policy server")
    p.add_argument("--config", required=True, help="Path to backend config YAML")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--overrides", nargs="*", default=[], help="Config overrides: key=value (YAML-parsed)")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        force=True,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    config = load_config(args.config)
    config = apply_overrides(config, args.overrides)

    server = create_policy_server_from_config(config, host=args.host, port=args.port)

    logging.getLogger(__name__).info(
        "Policy server starting (backend=%s, port=%d)", config["backend"], args.port
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
