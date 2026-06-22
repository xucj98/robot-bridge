#!/usr/bin/env python3
"""Thin entry point for the scheduler."""

import argparse
import logging


def main():
    p = argparse.ArgumentParser(description="Scheduler")
    p.add_argument("--scheduler", default="openpi_sm2sm_sync", choices=["openpi_sm2sm_sync"])
    p.add_argument("--policy-url", default="ws://localhost:8000")
    p.add_argument("--robot-url", default="ws://localhost:9000")
    p.add_argument("--policy-config", default="pick_sm2sm")
    p.add_argument("--policy-dir", default="")
    p.add_argument("--state-history-size", type=int, default=None)
    p.add_argument("--state-future-size", type=int, default=None)
    p.add_argument("--state-step", type=int, default=1)
    p.add_argument("--move-steps", type=int, default=15)
    p.add_argument("--latency-step", type=int, default=None)
    p.add_argument("--only-right-obs", action="store_true", default=True)
    p.add_argument("--policy-hz", type=float, default=20.0)
    p.add_argument("--control-hz", type=float, default=200.0)
    p.add_argument("--num-iterations", type=int, default=0)
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        force=True,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    if args.scheduler == "openpi_sm2sm_sync":
        from robot_bridge.scheduler.openpi_sm2sm_sync import OpenPiSm2SmSyncScheduler

        scheduler = OpenPiSm2SmSyncScheduler(
            policy_url=args.policy_url,
            robot_url=args.robot_url,
            policy_config=args.policy_config,
            policy_dir=args.policy_dir,
            state_history_size=args.state_history_size,
            state_future_size=args.state_future_size,
            state_step=args.state_step,
            move_steps=args.move_steps,
            latency_step=args.latency_step,
            only_right_obs=args.only_right_obs,
            policy_hz=args.policy_hz,
            control_hz=args.control_hz,
            num_iterations=args.num_iterations,
        )
    else:
        raise ValueError(f"Unknown scheduler: {args.scheduler}")

    scheduler.run()


if __name__ == "__main__":
    main()
