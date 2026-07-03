#!/usr/bin/env python3
"""Start the policy server. 

Backend-specific env vars are declared in the config yaml's env_map.

Usage:
    python scripts/run_policy_server.py --config configs/policy_backends/openpi.yaml
"""

import argparse
import logging
import os

from robot_bridge.config import load_config, apply_overrides
from robot_bridge.policy.server import create_policy_server_from_config


def _env_int(name, default=None):
    v = os.environ.get(name)
    return int(v) if v is not None else default


def main():
    p = argparse.ArgumentParser(description="Policy server")
    p.add_argument("--config", required=True, help="Path to backend config YAML")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=_env_int("RB_POLICY_PORT", 8000))
    p.add_argument("--overrides", nargs="*", default=[], help="Config overrides: key=value (YAML-parsed)")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        force=True,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    config = load_config(args.config)
    env_map = config.pop("env_map", {})
    config = apply_overrides(config, overrides=args.overrides, env_map=env_map)

    server = create_policy_server_from_config(config, host=args.host, port=args.port)

    logging.getLogger(__name__).info(
        "Policy server starting (backend=%s, port=%d)", config["backend"], args.port
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()


if __name__ == "__main__":
    main()
