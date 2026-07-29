#!/usr/bin/env python3
"""Start the policy manager (checkpoint sync + policy server lifecycle + web UI).

Backend roots are declared in the config yaml; the yaml value doubles
as format reference and default, per-machine values come in via env_map
(RB_OPENPI_CKPT_ROOT).  Train servers are not config — they are runtime
state under ckpt_root, added/removed from the web page.

Usage:
    python scripts/run_policy_manager.py --config configs/policy_manager.yaml
    # --port defaults to RB_POLICY_MANAGER_PORT, else 8100
"""

import argparse
import logging
import os

from robot_bridge.config import load_config, apply_overrides
from robot_bridge.utils.logging import configure_logging
from robot_bridge.policy_manager.server import PolicyManager, ManagerServer


def _env_int(name, default=None):
    v = os.environ.get(name)
    return int(v) if v is not None else default


def main():
    p = argparse.ArgumentParser(description="Policy manager")
    p.add_argument("--config", default="configs/policy_manager.yaml")
    p.add_argument("--host", default="0.0.0.0")
    p.add_argument("--port", type=int, default=_env_int("RB_POLICY_MANAGER_PORT", 8100))
    p.add_argument("--overrides", nargs="*", default=[],
                   help="Config overrides: key=value (YAML-parsed)")
    args = p.parse_args()

    configure_logging()

    config = load_config(args.config)
    env_map = config.pop("env_map", {})
    config = apply_overrides(config, overrides=args.overrides, env_map=env_map)

    manager = PolicyManager(config)
    server = ManagerServer(manager, host=args.host, port=args.port)

    logging.getLogger(__name__).info(
        "Policy manager starting (backends=%s, port=%d)",
        ",".join(config.get("backends", {})), args.port,
    )

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop()
        # The managed policy server is our child: it dies with the manager
        # (systemd control-group kill behaves the same way).
        manager.shutdown()


if __name__ == "__main__":
    main()
