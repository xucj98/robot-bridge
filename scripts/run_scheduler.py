#!/usr/bin/env python3
"""Thin entry point for the scheduler.

Usage:
    python scripts/run_scheduler.py \
        --config configs/scheduler/openpi_sm2sm_sync.yaml \
        --policy-url ws://localhost:8000 \
        --robot-url ws://localhost:9000
"""

import argparse
import logging
import sys

from robot_bridge.config import load_config, apply_overrides


def main():
    p = argparse.ArgumentParser(description="Scheduler")
    p.add_argument("--config", required=True, help="Path to scheduler config YAML")
    p.add_argument("--policy-url", default="ws://localhost:8000")
    p.add_argument("--robot-url", default="ws://localhost:9000")
    p.add_argument("--master-url", default=None, help="Master server URL (for takeover scheduler)")
    p.add_argument("--overrides", nargs="*", default=[], help="Config overrides: key=value (YAML-parsed)")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        force=True,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    config = load_config(args.config)
    config = apply_overrides(config, args.overrides)

    scheduler_name = config["scheduler"]
    params = config.get("params", {})

    if scheduler_name == "openpi_sm2sm_sync":
        from robot_bridge.scheduler.openpi_sm2sm_sync import OpenPiSm2SmSyncScheduler
        scheduler = OpenPiSm2SmSyncScheduler(
            policy_url=args.policy_url,
            robot_url=args.robot_url,
            **params,
        )
    elif scheduler_name == "openpi_sm2sm_async":
        from robot_bridge.scheduler.openpi_sm2sm_async import OpenPiSm2SmAsyncScheduler
        scheduler = OpenPiSm2SmAsyncScheduler(
            policy_url=args.policy_url,
            robot_url=args.robot_url,
            **params,
        )
    elif scheduler_name == "openpi_sm2sm_async_takeover":
        from robot_bridge.scheduler.openpi_sm2sm_async_takeover import OpenPiSm2SmAsyncTakeoverScheduler
        if not args.master_url:
            print("Error: --master-url is required for takeover scheduler", file=sys.stderr)
            sys.exit(1)
        scheduler = OpenPiSm2SmAsyncTakeoverScheduler(
            policy_url=args.policy_url,
            robot_url=args.robot_url,
            master_url=args.master_url,
            **params,
        )
    else:
        print(f"Unknown scheduler: {scheduler_name}", file=sys.stderr)
        sys.exit(1)

    scheduler.run()


if __name__ == "__main__":
    main()
