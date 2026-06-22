#!/usr/bin/env python3
"""Thin entry point for the policy server."""

import argparse
import logging


def main():
    logging.basicConfig(
        level=logging.INFO,
        force=True,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    p = argparse.ArgumentParser(description="Policy server")
    p.add_argument("--backend", default="openpi", choices=["openpi", "mock"])
    p.add_argument("--policy-config", default="pick_sm2sm")
    p.add_argument("--policy-dir", default="")
    p.add_argument("--default-prompt", default=None)
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--action-horizon", type=int, default=30)
    p.add_argument("--action-dim", type=int, default=28)
    args = p.parse_args()

    if args.backend == "openpi":
        if not args.policy_dir:
            p.error("--policy-dir is required for openpi backend")
        from robot_bridge.policy.backends.openpi import OpenPiBackend
        backend = OpenPiBackend(
            policy_config=args.policy_config,
            policy_dir=args.policy_dir,
            default_prompt=args.default_prompt,
        )
    elif args.backend == "mock":
        from robot_bridge.policy.backends.mock import MockPolicyBackend
        backend = MockPolicyBackend(
            action_horizon=args.action_horizon,
            action_dim=args.action_dim,
        )
    else:
        raise ValueError(f"Unknown backend: {args.backend}")

    from robot_bridge.policy.server import create_policy_server, PolicyServerArgs

    server = create_policy_server(
        backend,
        PolicyServerArgs(host=args.host, port=args.port),
    )

    import logging as _log
    _log.getLogger(__name__).info(
        "Policy server starting (backend=%s, port=%d)", args.backend, args.port
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        server.shutdown()


if __name__ == "__main__":
    main()
