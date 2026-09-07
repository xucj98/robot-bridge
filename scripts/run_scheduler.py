#!/usr/bin/env python3
"""Start the scheduler. 

Scheduler-specific env vars are declared in the config yaml's env_map; 
UDP ports = TCP port + 1.

Usage:
    python scripts/run_scheduler.py --config configs/scheduler/openpi_takeover.yaml
"""

import argparse
import json
import os
import sys
from pathlib import Path

from robot_bridge.config import apply_overrides, load_config
from robot_bridge.utils.logging import configure_logging


def apply_episode_prompt(scheduler_name, params, episode_file):
    """Use the actual reset instruction only for simulation episodes."""
    if scheduler_name not in {"openpi_simulation", "dm05_simulation", "mem0_simulation"}:
        raise ValueError("--episode-file is only supported by simulation schedulers")
    episode = json.loads(Path(episode_file).read_text(encoding="utf-8"))
    instruction = episode.get("instruction")
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("episode reset response has no nonempty instruction")
    if scheduler_name != "mem0_simulation":
        params["prompt"] = instruction


def main():
    p = argparse.ArgumentParser(description="Scheduler")
    p.add_argument("--episode-file", help="Simulation reset response JSON supplying this episode instruction")
    p.add_argument("--config", required=True, help="Path to scheduler config YAML")
    p.add_argument("--policy-url", default=os.environ.get("RB_POLICY_URL", "ws://127.0.0.1:8946"))
    p.add_argument("--robot-url", default=os.environ.get("RB_ROBOT_URL", "ws://127.0.0.1:9946"))
    p.add_argument("--master-url", default=os.environ.get("RB_MASTER_URL", "ws://127.0.0.1:9948"),
                    help="Master server URL (for takeover scheduler)")
    p.add_argument("--control-port", type=int, default=0,
                    help="Control UI / API port (default 0 = disabled; "
                         "run_scheduler.sh enables it)")
    p.add_argument("--overrides", nargs="*", default=[], help="Config overrides: key=value (YAML-parsed)")
    args = p.parse_args()

    configure_logging()

    config = load_config(args.config)
    env_map = config.pop("env_map", {})
    config = apply_overrides(config, overrides=args.overrides, env_map=env_map)

    scheduler_name = config["scheduler"]
    params = config.get("params", {})
    if args.episode_file:
        apply_episode_prompt(scheduler_name, params, args.episode_file)
    params["control_port"] = args.control_port or None
    # Which params came from the command line — resolve_param gives
    # these precedence over checkpoint metadata (one-off experiments).
    params["cli_overrides"] = frozenset(
        item.split("=", 1)[0].removeprefix("params.")
        for item in args.overrides
        if item.startswith("params.")
    )

    if scheduler_name == "openpi":
        from robot_bridge.scheduler.openpi import OpenPiScheduler
        scheduler = OpenPiScheduler(
            policy_url=args.policy_url,
            robot_url=args.robot_url,
            **params,
        )
    elif scheduler_name == "openpi_offline":
        from robot_bridge.scheduler.openpi_offline import OpenPiOfflineScheduler
        scheduler = OpenPiOfflineScheduler(
            policy_url=args.policy_url,
            robot_url=args.robot_url,
            **params,
        )
    elif scheduler_name == "openpi_takeover":
        from robot_bridge.scheduler.openpi_takeover import OpenPiTakeoverScheduler
        scheduler = OpenPiTakeoverScheduler(
            policy_url=args.policy_url,
            robot_url=args.robot_url,
            master_url=args.master_url,
            **params,
        )
    elif scheduler_name == "openpi_simulation":
        from robot_bridge.scheduler.openpi_simulation import OpenPiSimulationScheduler
        scheduler = OpenPiSimulationScheduler(
            policy_url=args.policy_url,
            robot_url=args.robot_url,
            **params,
        )
    elif scheduler_name == "dm05_simulation":
        from robot_bridge.scheduler.dm05 import DM05SimulationScheduler
        scheduler = DM05SimulationScheduler(
            policy_url=args.policy_url,
            robot_url=args.robot_url,
            **params,
        )
    elif scheduler_name == "mem0_simulation":
        from robot_bridge.scheduler.mem0 import Mem0SimulationScheduler
        scheduler = Mem0SimulationScheduler(
            policy_url=args.policy_url,
            robot_url=args.robot_url,
            **params,
        )
    else:
        print(f"Unknown scheduler: {scheduler_name}", file=sys.stderr)
        sys.exit(1)

    scheduler.run()


if __name__ == "__main__":
    main()
