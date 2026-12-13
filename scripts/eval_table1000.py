#!/usr/bin/env python3
"""Evaluate scene 000010 through the regular OpenPI scheduler and WebSocket servers."""

import argparse
import json
import logging
from pathlib import Path

from robot_bridge.config import apply_overrides, load_config
from robot_bridge.robot.controllers.table1000.task import DEFAULT_PROMPT, DRAWER_ORDERS
from robot_bridge.scheduler.openpi import OpenPiScheduler
from robot_bridge.transport import WebSocketClient
from robot_bridge.utils.logging import configure_logging

logger = logging.getLogger(__name__)


def call(client, request):
    response = client.call(request)
    if response.get("status") != "ok":
        raise RuntimeError(f"{request['cmd']} failed: {response.get('message', response)}")
    return response


def rollout(args, client, prompt, scheduler_params, seed, output):
    call(client, {
        "cmd": "reset_episode", "seed": seed, "layout": args.layout,
        "drawer_order": args.drawer_order, "timeout_s": args.timeout_s,
        "video": None if args.no_video else str(output / f"seed-{seed}.mp4"),
    })
    scheduler = OpenPiScheduler(policy_url=args.policy_url, robot_url=args.robot_url, **scheduler_params)
    if scheduler.get_status()["single_step"]:
        scheduler.control_actions()["toggle_single_step"]({})
    iterations = 0
    try:
        while True:
            result = call(client, {"cmd": "episode_result"})["result"]
            if result is not None:
                return result | {
                    "prompt": prompt,
                    "inference_calls": iterations,
                    "policy_metadata": scheduler.get_policy_metadata(),
                }
            iterations += 1
            status = scheduler.run_iteration()
            if status != "ok":
                result = call(client, {"cmd": "episode_result"})["result"]
                if result is None:
                    raise RuntimeError(f"Scheduler iteration {iterations} returned {status}")
    finally:
        scheduler._shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy-url", required=True)
    parser.add_argument("--robot-url", required=True)
    parser.add_argument("--config", default="configs/scheduler/openpi.yaml")
    parser.add_argument("--overrides", nargs="*", default=[])
    parser.add_argument("--layout", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--drawer-order", type=int, choices=range(len(DRAWER_ORDERS)), default=0)
    prompts = parser.add_mutually_exclusive_group()
    prompts.add_argument("--prompt")
    prompts.add_argument("--prompts", nargs=len(DRAWER_ORDERS), metavar="TEXT", help="Training prompts in expert 0000–0004 order")
    parser.add_argument("--timeout-s", type=float, default=180)
    parser.add_argument("--rpc-timeout", type=float, default=300)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--no-video", action="store_true", help="Skip wide-view rendering and encoding")
    args = parser.parse_args()
    configure_logging()

    config = load_config(args.config)
    config = apply_overrides(config, args.overrides, config.get("env_map"))
    if config["scheduler"] != "openpi":
        parser.error("--config must select the openpi scheduler")
    params = config.get("params", {})
    prompt = args.prompts[args.drawer_order] if args.prompts else args.prompt
    if prompt is None:
        prompt = params.get("prompt", DEFAULT_PROMPT)
    params["prompt"] = prompt
    params["rpc_timeout"] = args.rpc_timeout
    params["cli_overrides"] = frozenset(
        item.split("=", 1)[0].removeprefix("params.") for item in args.overrides if item.startswith("params.")
    )
    if len(set(args.seeds)) != len(args.seeds):
        parser.error("--seeds must contain distinct seeds")

    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    client = WebSocketClient(args.robot_url, timeout=args.rpc_timeout)
    try:
        call(client, {"cmd": "configure", "control_hz": params.get("control_hz", 100.0)})
        episodes = []
        for seed in args.seeds:
            try:
                result = rollout(args, client, prompt, params, seed, output)
            except Exception as error:
                logger.exception("Episode failed for seed %d", seed)
                result = {
                    "status": "error", "seed": seed, "layout": args.layout,
                    "drawer_order": args.drawer_order, "prompt": prompt, "error": str(error),
                }
            episodes.append(result)
            (output / f"seed-{seed}.json").write_text(json.dumps(result, indent=2) + "\n")
            logger.info("Seed %d finished with %s", seed, result["status"])
    finally:
        client.close()

    successes = sum(result["status"] == "success" for result in episodes)
    errors = sum(result["status"] == "error" for result in episodes)
    summary = {
        "scene": "000010", "robot": "x1pro", "layout": args.layout,
        "drawer_order": args.drawer_order, "prompt": prompt, "timeout_s": args.timeout_s,
        "scheduler": args.config, "overrides": args.overrides, "policy_url": args.policy_url,
        "seeds": args.seeds, "successes": successes, "errors": errors,
        "success_rate": None if errors else successes / len(episodes), "episodes": episodes,
    }
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return int(errors > 0)


if __name__ == "__main__":
    raise SystemExit(main())
