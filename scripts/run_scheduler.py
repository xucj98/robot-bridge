#!/usr/bin/env python3
"""Start the scheduler. 

Scheduler-specific env vars are declared in the config yaml's env_map; 
UDP ports = TCP port + 1.

Usage:
    python scripts/run_scheduler.py --config configs/scheduler/openpi_sm2sm_async_takeover.yaml
"""

import argparse
import logging
import os
import sys

from robot_bridge.config import load_config, apply_overrides
from robot_bridge.utils.logging import configure_logging


def main():
    p = argparse.ArgumentParser(description="Scheduler")
    p.add_argument("--config", required=True, help="Path to scheduler config YAML")
    p.add_argument("--policy-url", default=os.environ.get("RB_POLICY_URL", "ws://127.0.0.1:8946"))
    p.add_argument("--robot-url", default=os.environ.get("RB_ROBOT_URL", "ws://127.0.0.1:9946"))
    p.add_argument("--master-url", default=os.environ.get("RB_MASTER_URL", "ws://127.0.0.1:9948"),
                    help="Master server URL (for takeover scheduler)")
    p.add_argument("--overrides", nargs="*", default=[], help="Config overrides: key=value (YAML-parsed)")
    args = p.parse_args()

    configure_logging()

    config = load_config(args.config)
    env_map = config.pop("env_map", {})
    config = apply_overrides(config, overrides=args.overrides, env_map=env_map)

    scheduler_name = config["scheduler"]
    params = config.get("params", {})

    if scheduler_name == "openpi_sm2sm_sync":
        from robot_bridge.scheduler.openpi_sm2sm_sync import OpenPiSm2SmSyncScheduler
        scheduler = OpenPiSm2SmSyncScheduler(
            policy_url=args.policy_url,
            robot_url=args.robot_url,
            **params,
        )
    elif scheduler_name == "openpi_vanilla_sync":
        from robot_bridge.scheduler.openpi_vanilla_sync import OpenPiVanillaSyncScheduler
        scheduler = OpenPiVanillaSyncScheduler(
            policy_url=args.policy_url,
            robot_url=args.robot_url,
            **params,
        )
    elif scheduler_name == "openpi_vanilla_async":
        from robot_bridge.scheduler.openpi_vanilla_async import OpenPiVanillaAsyncScheduler
        scheduler = OpenPiVanillaAsyncScheduler(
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
    elif scheduler_name == "openpi_smp2smp_offline":
        from robot_bridge.scheduler.openpi_smp2smp_offline import OpenPiSmp2SmpOfflineScheduler
        scheduler = OpenPiSmp2SmpOfflineScheduler(
            policy_url=args.policy_url,
            robot_url=args.robot_url,
            **params,
        )
    elif scheduler_name == "openpi_sm2sm_async_takeover":
        from robot_bridge.scheduler.openpi_sm2sm_async_takeover import OpenPiSm2SmAsyncTakeoverScheduler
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
