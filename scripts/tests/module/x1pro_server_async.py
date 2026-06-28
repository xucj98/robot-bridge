#!/usr/bin/env python3
"""Async scheduler simulation via WebSocket transport.

Runs a sync scheduler loop locally that calls get_obs + execute over
WebSocket.  Unlike sync mode, get_obs returns before the action queue
is empty — the scheduler starts inference while the robot is still
executing the previous chunk.  New actions are appended to the queue,
keeping motion continuous.

Loop:
  1. get_obs(wait_condition={"action_queue_remaining": threshold})
  2. 200ms simulated inference (generate circle trajectory)
  3. execute(chunk) — appended to queue, robot keeps moving
  4. repeat

threshold = 40 (40 steps × 10ms = 400ms of remaining motion,
covering the 200ms inference + ~187ms overhead).

Left arm traces a circle: center=(0.1, 0.0, 0.2), radius=0.1, period=5s.

Usage:
    # 1. Start robot server on the robot (ssh):
    ssh xr@192.168.31.174 "cd ~/Projects/robot-bridge && \
        ~/Projects/sdk_robot/.venv/bin/python3 scripts/run_robot_server.py \
        --config configs/robot_controllers/x1pro.yaml \
        --port 9946 --overrides params.sdk_url=x2://127.0.0.1:50051"

    # 2. Run this script locally:
    python scripts/tests/module/x1pro_server_async.py \
        --robot-url ws://192.168.31.174:9946 \
        --iterations 10 \
        --output-dir logs/x1pro_module_test
"""

import argparse
import math
import os
import time

import numpy as np

from robot_bridge.transport.websocket import WebSocketClient

CENTER_X = 0.1
CENTER_Y = 0.0
CENTER_Z = 0.2
RADIUS = 0.1
PERIOD = 5.0

POLICY_HZ = 20.0
CONTROL_HZ = 100.0
CHUNK_SIZE = 100  # 1.0s per chunk at 100Hz
INFER_MS = 200
ASYNC_THRESHOLD = 40  # 40 steps × 10ms = 400ms remaining


def generate_circle_chunk(current_left, current_right, elapsed, n_steps, dt):
    actions = np.zeros((n_steps, 14), dtype=np.float32)
    actions[:, 7:14] = current_right
    actions[:, 0] = CENTER_X
    actions[:, 3:7] = current_left[3:7]
    for i in range(n_steps):
        angle = 2.0 * math.pi * elapsed / PERIOD
        actions[i, 1] = CENTER_Y + RADIUS * math.cos(angle)
        actions[i, 2] = CENTER_Z + RADIUS * math.sin(angle)
        elapsed += dt
    return actions, elapsed


def save_plot(log, slave_offsets, master_offsets, output_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(output_dir, exist_ok=True)

    slave_states = np.stack(log["slave_state"])
    master_states = np.stack(log["master_state"])
    t_obs = np.array(log["t_get_obs"])
    t_exec = np.array(log["t_execute"])

    n_iter = slave_states.shape[0]

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle(f"X1Pro Server Async — via WebSocket "
                 f"(infer={INFER_MS}ms, chunk={CHUNK_SIZE}, "
                 f"threshold={ASYNC_THRESHOLD}, "
                 f"policy_hz={POLICY_HZ}, control_hz={CONTROL_HZ})", fontsize=14)

    # Plot 1: Y-Z trajectory
    ax = axes[0, 0]
    theta = np.linspace(0, 2 * np.pi, 100)
    ax.plot(CENTER_Y + RADIUS * np.cos(theta), CENTER_Z + RADIUS * np.sin(theta),
            "k--", alpha=0.3, label="target circle")
    for i in range(n_iter):
        ax.plot(slave_states[i, :, 1], slave_states[i, :, 2], "b.-", markersize=2,
                label="slave" if i == 0 else None)
        ax.plot(master_states[i, :, 1], master_states[i, :, 2], "r.-", markersize=2,
                label="master" if i == 0 else None)
    ax.set_xlabel("Y (m)")
    ax.set_ylabel("Z (m)")
    ax.set_title("Left arm Y-Z trajectory")
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_aspect("equal")

    # Plot 2: Y/Z vs time
    ax = axes[0, 1]
    for i in range(n_iter):
        st = t_obs[i] + np.array(slave_offsets)
        mt = t_obs[i] + np.array(master_offsets)
        ax.plot(st, slave_states[i, :, 1], "b-", label="slave Y" if i == 0 else None)
        ax.plot(st, slave_states[i, :, 2], "b--", label="slave Z" if i == 0 else None)
        ax.plot(mt, master_states[i, :, 1], "r-", label="master Y" if i == 0 else None, alpha=0.7)
        ax.plot(mt, master_states[i, :, 2], "r--", label="master Z" if i == 0 else None, alpha=0.7)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Position (m)")
    ax.set_title("Left arm Y/Z vs time")
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

    # Plot 3: Iteration timing
    ax = axes[1, 0]
    iter_dt = np.diff(t_exec, prepend=t_exec[0] - (t_exec[0] - t_obs[0]))
    ax.bar(range(len(iter_dt)), iter_dt * 1000)
    ax.axhline(y=INFER_MS, color="r", linestyle="--", label=f"infer={INFER_MS}ms")
    chunk_ms = CHUNK_SIZE / CONTROL_HZ * 1000
    ax.axhline(y=chunk_ms, color="g", linestyle="--", label=f"chunk={chunk_ms:.0f}ms")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("Iteration time (ms)")
    ax.set_title("Per-iteration timing")
    ax.legend()
    ax.grid(True, alpha=0.3)

    # Plot 4: Distance from center
    ax = axes[1, 1]
    for i in range(n_iter):
        st = t_obs[i] + np.array(slave_offsets)
        mt = t_obs[i] + np.array(master_offsets)
        s_dist = np.sqrt((slave_states[i, :, 1] - CENTER_Y) ** 2 + (slave_states[i, :, 2] - CENTER_Z) ** 2)
        m_dist = np.sqrt((master_states[i, :, 1] - CENTER_Y) ** 2 + (master_states[i, :, 2] - CENTER_Z) ** 2)
        ax.plot(st, s_dist, "b.-", markersize=2, label="slave" if i == 0 else None)
        ax.plot(mt, m_dist, "r.-", markersize=2, label="master" if i == 0 else None)
    ax.axhline(y=RADIUS, color="k", linestyle="--", alpha=0.3, label=f"radius={RADIUS}")
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Distance from center (m)")
    ax.set_title("Left arm distance from circle center")
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plot_path = os.path.join(output_dir, "x1pro_server_async.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved plot: {plot_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-url", default="ws://192.168.31.174:9946")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--output-dir", default="logs/x1pro_module_test")
    parser.add_argument("--with-images", action="store_true",
                        help="Request images in get_obs (default: no images)")
    args = parser.parse_args()

    policy_dt = 1.0 / POLICY_HZ
    control_dt = 1.0 / CONTROL_HZ
    infer_dt = INFER_MS / 1000.0

    slave_offsets = [k * policy_dt for k in range(-20, 1)]  # -1.0s to 0.0s, 21 frames
    # Async: master includes future frames (actions queued but not yet executed)
    master_offsets = [k * policy_dt for k in range(-20, 4)]  # -1.0s to +0.15s, 24 frames
    wait_cond = {"action_queue_remaining": ASYNC_THRESHOLD}

    print(f"Connecting to robot server at {args.robot_url} ...")
    client = WebSocketClient(url=args.robot_url)
    print("Connected.")

    # Sanity check
    resp = client.call({"cmd": "get_obs", "slave_state_ts": [0.0]})
    current = resp["obs"]["slave_state"][0]
    print(f"  left arm:  x={current[0]:.3f} y={current[1]:.3f} z={current[2]:.3f}")
    print(f"  right arm: x={current[7]:.3f} y={current[8]:.3f} z={current[9]:.3f}")

    log = {
        "t_get_obs": [],
        "t_execute": [],
        "slave_state": [],
        "master_state": [],
    }

    elapsed = 0.0
    t_start = time.time()

    # Push first chunk to start motion
    actions, elapsed = generate_circle_chunk(
        current[:7], current[7:14], elapsed, CHUNK_SIZE, control_dt,
    )
    client.call({"cmd": "execute", "actions": {"arms": actions}})

    for i in range(args.iterations):
        # 1. get_obs — returns when action queue has ≤ threshold remaining
        request = {
            "cmd": "get_obs",
            "slave_state_ts": slave_offsets,
            "master_state_ts": master_offsets,
            "wait_condition": wait_cond,
        }
        if args.with_images:
            request["image_ts"] = [0.0]
        resp = client.call(request)
        t_obs = time.time() - t_start
        obs = resp["obs"]
        log["t_get_obs"].append(t_obs)
        log["slave_state"].append(obs["slave_state"].copy())
        log["master_state"].append(obs["master_state"].copy())

        # 2. Simulated inference
        time.sleep(infer_dt)

        # 3. Generate and execute next chunk (appended to queue)
        current = obs["slave_state"][-1]
        actions, elapsed = generate_circle_chunk(
            current[:7], current[7:14], elapsed, CHUNK_SIZE, control_dt,
        )
        client.call({"cmd": "execute", "actions": {"arms": actions}})
        t_exec = time.time() - t_start
        log["t_execute"].append(t_exec)

        print(f"  [async] iter {i+1}/{args.iterations}  "
              f"t={t_obs:.2f}s  "
              f"slave_yz=({current[1]:.3f},{current[2]:.3f})")

    # Wait for queue to drain
    while True:
        resp = client.call({"cmd": "is_idle"})
        if resp.get("idle"):
            break
        time.sleep(0.001)

    total_time = time.time() - t_start
    print(f"\n  [async] Done: {args.iterations} iterations in {total_time:.1f}s "
          f"({total_time/args.iterations:.3f}s/iter)")

    save_plot(log, slave_offsets, master_offsets, args.output_dir)

    client.close()
    print("Done.")


if __name__ == "__main__":
    main()
