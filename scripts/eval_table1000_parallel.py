#!/usr/bin/env python3
"""Evaluate a synchronized GPU PhysX batch through the OpenPI policy server."""

import argparse
import json
import logging
from pathlib import Path
import subprocess
import time

import numpy as np

from robot_bridge.config import apply_overrides, load_config
from robot_bridge.robot.controllers.table1000.controller import CAMERAS
from robot_bridge.robot.controllers.table1000.task import DRAWER_ORDERS
from robot_bridge.robot.controllers.table1000.vector import VectorTable1000
from robot_bridge.scheduler.openpi import OpenPiScheduler
from robot_bridge.transport import WebSocketClient
from eval_table1000 import call

logger = logging.getLogger(__name__)


def save_video(path, frames, fps):
    height, width = frames[0].shape[:2]
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
        "-s", f"{width}x{height}", "-r", f"{fps:.10f}", "-i", "-", "-an",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
    ]
    subprocess.run(command, input=b"".join(frame.tobytes() for frame in frames), check=True)


def run(args, client, config, metadata, prompt, output):
    params = config["params"] | {"prompt": prompt}
    params["debug_iterations"] = 1  # Request builders run unattended.
    overrides = frozenset(item.split("=", 1)[0].removeprefix("params.") for item in args.overrides
                          if item.startswith("params."))
    schedulers = [
        OpenPiScheduler(None, None, policy_metadata=metadata, cli_overrides=overrides, **params)
        for _ in args.seeds
    ]
    env = VectorTable1000(args.root, args.assets, args.initial_states, args.seeds, args.drawer_order,
                          args.timeout_s, metadata["image_resolutions"], params.get("control_hz", 100.),
                          args.video_seeds, args.render_size)
    batch_size = args.batch_size or len(args.seeds)
    videos = {seed: [] for seed in args.video_seeds}
    calls = np.zeros(len(args.seeds), dtype=int)
    batch_times = []
    started = time.perf_counter()
    iteration = 0
    status = 1
    try:
        while env.active.any():
            iteration += 1
            requests = {index: schedulers[index].build_obs_request() for index in np.flatnonzero(env.active)}
            indices, robot_obs, frames = env.observe(next(iter(requests.values())))
            if not len(indices):
                break
            policy_obs = [
                schedulers[index].build_policy_obs(obs) for index, obs in zip(indices, robot_obs, strict=True)
            ]
            prediction = []
            for start in range(0, len(policy_obs), batch_size):
                batch = policy_obs[start:start + batch_size]
                begin = time.perf_counter()
                result = call(client, {"cmd": "infer_batch", "observations": batch})
                batch_times.append((len(batch), time.perf_counter() - begin))
                prediction.extend(result["actions"])
            calls[indices] += 1
            commands = []
            for index, obs, sample, actions in zip(indices, robot_obs, policy_obs, prediction, strict=True):
                scheduler = schedulers[index]
                request = scheduler.build_act_request({"actions": actions}, obs)
                commands.append(request["actions"]["arms"])
                scheduler.after_execute(request)
                seed = args.seeds[index]
                if seed in videos:
                    face, left, right = [sample["images"][name] for name in CAMERAS]
                    wide = frames[next(iter(env.views))][index]
                    top = np.concatenate((face, wide), axis=1)
                    bottom = np.concatenate((left, right), axis=1)
                    videos[seed].append(np.concatenate((top, bottom), axis=0))
            logger.info("Iteration %d, %d active, %.3f sim s, %.2f wall s",
                        iteration, len(indices), env.clock.time, time.perf_counter() - started)
            env.execute(indices, np.stack(commands), args.action_scale)
        episode_wall = time.perf_counter() - started
        for index, episode in enumerate(env.results):
            seed = args.seeds[index]
            if videos.get(seed):
                path = output / f"seed-{seed}.mp4"
                fps = metadata["policy_hz"] / params["move_steps"]
                save_video(path, videos[seed], fps)
                episode["video"] = str(path)
            episode.update(prompt=prompt, inference_calls=int(calls[index]), policy_metadata=metadata)
            (output / f"seed-{seed}.json").write_text(json.dumps(episode, indent=2) + "\n")
        (output / "timing.json").write_text(json.dumps({
            **env.timing, "episode_wall_s": episode_wall, "batch_calls": batch_times,
            "action_scale": args.action_scale, "render_size": args.render_size,
            "wall_with_video_s": time.perf_counter() - started,
        }, indent=2) + "\n")
        successes = sum(result["status"] == "success" for result in env.results)
        errors = sum(result["status"] == "error" for result in env.results)
        summary = {
            "scene": "000010", "robot": "x1pro", "layout": 0,
            "drawer_order": args.drawer_order, "prompt": prompt, "timeout_s": args.timeout_s,
            "scheduler": args.config, "overrides": args.overrides, "policy_url": args.policy_url,
            "seeds": list(args.seeds), "successes": successes, "errors": errors,
            "success_rate": None if errors else successes / len(env.results), "episodes": env.results,
        }
        (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        status = int(errors > 0)
        return status
    finally:
        try:
            client.close()
        finally:
            env.close(exit_code=status)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--assets", type=Path, required=True)
    parser.add_argument("--initial-states", type=Path, required=True)
    parser.add_argument("--policy-url", required=True)
    parser.add_argument("--config", default="configs/scheduler/openpi.yaml")
    parser.add_argument("--overrides", nargs="*", default=[])
    parser.add_argument("--seeds", type=int, nargs="+", default=range(100))
    parser.add_argument("--drawer-order", type=int, choices=range(len(DRAWER_ORDERS)), default=0)
    parser.add_argument("--prompt")
    parser.add_argument("--timeout-s", type=float, default=300.)
    parser.add_argument("--batch-size", type=int)
    parser.add_argument("--render-size", choices=("native", "policy"), default="native",
                        help="Render at camera native size or at policy size for throughput comparison")
    parser.add_argument("--video-seeds", type=int, nargs="*", default=[])
    parser.add_argument("--rpc-timeout", type=float, default=900.)
    parser.add_argument("--action-scale", type=float, default=1.,
                        help="Throughput probe only. Dilute random-policy commands about the initial pose.")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not 0 < args.action_scale <= 1 or args.timeout_s <= 0 or args.batch_size is not None and args.batch_size < 1:
        parser.error("Expected action scale in (0, 1], positive timeout and positive batch size")
    if len(set(args.seeds)) != len(args.seeds) or not set(args.video_seeds) <= set(args.seeds):
        parser.error("Expected distinct seeds and video seeds selected from them")
    logging.basicConfig(level=logging.INFO)
    config = load_config(args.config)
    config = apply_overrides(config, args.overrides, config.get("env_map"))
    if config["scheduler"] != "openpi":
        parser.error("--config must select the openpi scheduler")
    output = args.output.absolute()
    output.mkdir(parents=True, exist_ok=False)
    client = WebSocketClient(args.policy_url, timeout=args.rpc_timeout)
    try:
        metadata = call(client, {"cmd": "get_metadata"})["metadata"]
        prompt = args.prompt
        if prompt is None:
            prompts = metadata.get("prompts") or [""]
            prompt = config["params"].get("prompt", prompts[0])
        return run(args, client, config, metadata, prompt, output)
    finally:
        client.close()


if __name__ == "__main__":
    raise SystemExit(main())
