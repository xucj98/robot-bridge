#!/usr/bin/env python3
"""Thin entry point for the policy server.

Usage:
    python scripts/run_policy_server.py \
        --config configs/policy_backends/openpi.yaml \
        --host 0.0.0.0 \
        --port 8000 \
        --overrides \
            params.policy_config=config_name \
            params.policy_dir=/path/to/checkpoints/
"""

import argparse
import logging
import sys

from robot_bridge.config import load_config, apply_overrides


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

    backend_name = config["backend"]
    params = config.get("params", {})

    if backend_name == "openpi":
        from robot_bridge.policy.backends.openpi import OpenPiBackend
        backend = OpenPiBackend(params)
    elif backend_name == "mock":
        from robot_bridge.policy.backends.mock import MockPolicyBackend
        backend = MockPolicyBackend(params)
    else:
        print(f"Unknown backend: {backend_name}", file=sys.stderr)
        sys.exit(1)

    from robot_bridge.policy.server import create_policy_server, PolicyServerArgs

    server = create_policy_server(
        backend,
        PolicyServerArgs(host=args.host, port=args.port),
    )

    logging.getLogger(__name__).info(
        "Policy server starting (backend=%s, port=%d)", backend_name, args.port
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
