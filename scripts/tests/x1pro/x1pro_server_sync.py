#!/usr/bin/env python3
"""Sync scheduler simulation via WebSocket transport.

Starts a robot server on the robot (via ssh), then runs a sync
scheduler loop locally that calls get_obs + execute over WebSocket.

Loop:
  1. get_obs(wait_condition={"action_queue_remaining": 0})
  2. 200ms simulated inference (generate circle trajectory)
  3. execute(chunk)
  4. repeat

Left arm traces a circle: center=(0.1, 0.0, 0.2), radius=0.1, period=5s.

Usage:
    # 1. Start robot server on the robot (ssh):
    ssh xr@192.168.31.174 "cd ~/Projects/robot-bridge && \
        ~/Projects/sdk_robot/.venv/bin/python3 scripts/run_robot_server.py \
        --config configs/robot_controllers/x1pro.yaml \
        --port 9946 --overrides params.sdk_url=x2://127.0.0.1:50051"

    # 2. Run this script locally:
    python scripts/tests/x1pro/x1pro_server_sync.py \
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


def generate_circle_chunk(current_left, current_right, elapsed, n_steps, dt):
    actions = np.zeros((n_steps, 14), dtype=np.float32)
    actions[:, 7:14] = current_right
    actions[:, 0] = CENTER_X
    actions[:, 3:7] = current_left[3:7]
    for i in range(n_steps):
        angle = 2.0 * math.pi * elapsed / PERIOD
        actions[i, 1] = CENTER_Y + RADIUS * math.cos(angle)
        actions[i, 2] = CENTER_Z - RADIUS * math.sin(angle)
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
    fig.suptitle(f"X1Pro Server Sync — via WebSocket "
                 f"(infer={INFER_MS}ms, chunk={CHUNK_SIZE}, "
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
    plot_path = os.path.join(output_dir, "x1pro_server_sync.png")
    plt.savefig(plot_path, dpi=150, bbox_inches="tight")
    plt.close()
    print(f"  Saved plot: {plot_path}")


def print_metrics(log):
    """Print automated test metrics (skipping iteration 0).

    Returns True if all thresholds pass, False otherwise.
    """
    slave_states = np.stack(log["slave_state"])  # (n_iter, n_offsets, 14)
    dt_get_obs = np.array(log["dt_get_obs"])
    dt_execute = np.array(log["dt_execute"])
    obs_lag = np.array(log["obs_lag"])

    # Skip iteration 0
    slave = slave_states[1:]  # (n_iter-1, n_offsets, 14)
    dt_go = dt_get_obs[1:]
    dt_ex = dt_execute[1:]
    obs_lag_skipped = obs_lag[1:]

    # 1. Distance from slave to circle (not center)
    # Circle: center=(CENTER_Y, CENTER_Z), radius=RADIUS, in Y-Z plane
    y = slave[:, :, 1]  # (n_iter-1, n_offsets)
    z = slave[:, :, 2]
    dist_to_center = np.sqrt((y - CENTER_Y) ** 2 + (z - CENTER_Z) ** 2)
    dist_to_circle = np.abs(dist_to_center - RADIUS)
    dist_flat = dist_to_circle.flatten()

    # 2. Slave velocity via finite difference between consecutive slave_state frames
    # slave_offsets are -1.0s to 0.0s at 20Hz, so dt between frames = 1/20 = 0.05s
    # Use 2-step difference: v[i] = (pos[i+2] - pos[i]) / (2*dt)
    policy_dt = 1.0 / POLICY_HZ
    pos = slave[:, :, :3]  # (n_iter-1, n_offsets, 3) xyz
    vel = (pos[:, 2:] - pos[:, :-2]) / (2 * policy_dt)  # (n_iter-1, n_offsets-2, 3)
    speed = np.linalg.norm(vel, axis=2)  # (n_iter-1, n_offsets-2)
    speed_flat = speed.flatten()

    # 3. execute latency
    # 4. get_obs latency

    # --- Thresholds ---
    # no-image baseline: get_obs mean=18ms (sync test), 12ms (bench_get_obs)
    # jpeg 224x224 overhead: +21ms (bench_get_obs: 33ms vs 12ms)
    # expected with images: ~39ms, threshold 60ms
    thresholds = {
        "dist_p95": 0.01,        # slave distance to circle, p95 < 0.01m
        "speed_p50_lo": 0.11,    # slave speed p50, 0.11 < p50 < 0.14 m/s (theoretical ~0.1256)
        "speed_p50_hi": 0.14,
        "exec_min": 1000,        # execute latency, min > 1s (blocking, chunk=1s)
        "exec_mean": 1200,       # mean < 1.2s
        "exec_max": 1500,        # max < 1.5s
        "getobs_p50": 70,        # get_obs latency with 224x224 JPEG, p50 < 70ms
        "obs_lag_p95": 100,      # obs lag (server-side), p95 < 100ms
    }

    dist_p95 = float(np.percentile(dist_flat, 95))
    speed_p25 = float(np.percentile(speed_flat, 25))
    speed_p50 = float(np.percentile(speed_flat, 50))
    speed_p75 = float(np.percentile(speed_flat, 75))
    exec_min_ms = float(dt_ex.min() * 1000)
    exec_mean_ms = float(dt_ex.mean() * 1000)
    exec_max_ms = float(dt_ex.max() * 1000)
    getobs_p50_ms = float(np.percentile(dt_go * 1000, 50))
    getobs_mean_ms = float(dt_go.mean() * 1000)
    getobs_min_ms = float(dt_go.min() * 1000)
    getobs_max_ms = float(dt_go.max() * 1000)
    obs_lag_p50 = float(np.percentile(obs_lag_skipped, 50))
    obs_lag_p95 = float(np.percentile(obs_lag_skipped, 95))
    obs_lag_max = float(obs_lag_skipped.max())

    checks = [
        ("1. dist to circle p95 < 0.01",   dist_p95 < thresholds["dist_p95"],       f"{dist_p95:.4f}"),
        ("2. speed p50 in [0.11, 0.14]",   thresholds["speed_p50_lo"] <= speed_p50 < thresholds["speed_p50_hi"], f"{speed_p50:.4f}"),
        ("2. speed p25 > 0.09",            speed_p25 > 0.09,                         f"{speed_p25:.4f}"),
        ("2. speed p75 < 0.14",            speed_p75 < 0.14,                         f"{speed_p75:.4f}"),
        ("3. exec min > 1000ms",           exec_min_ms > thresholds["exec_min"],    f"{exec_min_ms:.1f}ms"),
        ("3. exec mean < 1200ms",          exec_mean_ms < thresholds["exec_mean"],  f"{exec_mean_ms:.1f}ms"),
        ("3. exec max < 1500ms",           exec_max_ms < thresholds["exec_max"],    f"{exec_max_ms:.1f}ms"),
        ("4. get_obs p50 < 70ms",          getobs_p50_ms < thresholds["getobs_p50"], f"{getobs_p50_ms:.1f}ms"),
        ("5. obs_lag p95 < 100ms",         obs_lag_p95 < thresholds["obs_lag_p95"], f"{obs_lag_p95:.1f}ms"),
    ]

    print(f"\n{'='*60}")
    print(f"METRICS (excluding iteration 0, {len(slave)} iterations)")
    print(f"{'='*60}")

    print(f"\n1. Slave distance to circle (m)")
    print(f"   {'mean':>5}={dist_flat.mean():.4f}  "
          f"p50={np.percentile(dist_flat,50):.4f}  "
          f"p95={dist_p95:.4f}  "
          f"p99={np.percentile(dist_flat,99):.4f}  "
          f"max={dist_flat.max():.4f}")
    print(f"   {'(ref)':>5}=0.0021  p50=0.0019  p95=0.0041  p99=0.0049  max=0.0052")

    print(f"\n2. Slave speed (m/s)  [theoretical ~0.1256]")
    print(f"   {'mean':>5}={speed_flat.mean():.4f}  "
          f"p5={np.percentile(speed_flat,5):.4f}  "
          f"p25={speed_p25:.4f}  "
          f"p50={speed_p50:.4f}  "
          f"p75={speed_p75:.4f}  "
          f"p95={np.percentile(speed_flat,95):.4f}  "
          f"max={speed_flat.max():.4f}")
    print(f"   {'(ref)':>5}=0.1139  p5=0.0582  p25=0.1046  p50=0.1224  p75=0.1330  p95=0.1444  max=0.1598")

    print(f"\n3. execute latency (ms)  [blocking, chunk=1s]")
    print(f"   {'mean':>5}={exec_mean_ms:.1f}  min={exec_min_ms:.1f}  max={exec_max_ms:.1f}")
    print(f"   {'(ref)':>5}=1068.6  min=1010.0  max=1128.7")

    print(f"\n4. get_obs latency (ms)  [with 224x224 JPEG images]")
    print(f"   {'p50':>5}={getobs_p50_ms:.1f}  mean={getobs_mean_ms:.1f}  min={getobs_min_ms:.1f}  max={getobs_max_ms:.1f}")
    print(f"   {'(ref)':>5}=49.9  mean=52.9  min=44.0  max=75.1")

    print(f"\n5. obs lag (ms)  [server-side, latest_ts vs now]")
    print(f"   {'p50':>5}={obs_lag_p50:.1f}  p95={obs_lag_p95:.1f}  max={obs_lag_max:.1f}")
    print(f"   {'(ref)':>5}=37.9  p95=51.2  max=52.7")

    print(f"\n{'='*60}")
    print(f"THRESHOLD CHECKS")
    print(f"{'='*60}")
    all_pass = True
    for name, passed, value in checks:
        status = "PASS" if passed else "FAIL"
        if not passed:
            all_pass = False
        print(f"  [{status}] {name}  ({value})")

    print(f"\n  Overall: {'ALL PASS' if all_pass else 'FAILED'}\n")
    return all_pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot-url", default=os.environ.get("RB_ROBOT_URL", "ws://127.0.0.1:9946"))
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--output-dir", default="logs/x1pro_module_test")
    args = parser.parse_args()

    policy_dt = 1.0 / POLICY_HZ
    control_dt = 1.0 / CONTROL_HZ
    infer_dt = INFER_MS / 1000.0

    slave_offsets = [k * policy_dt for k in range(-20, 1)]  # -1.0s to 0.0s, 21 frames
    master_offsets = [k * policy_dt for k in range(-20, 1)]

    print(f"Connecting to robot server at {args.robot_url} ...")
    client = WebSocketClient(url=args.robot_url)
    print("Connected.")

    # Sanity check (with images to verify all streams are alive)
    resp = client.call({
        "cmd": "get_obs",
        "slave_state_ts": [0.0],
        "image_ts": [0.0],
        "image_format": {"size": [224, 224], "encoding": "jpeg", "quality": 90},
    })
    current = resp["obs"]["slave_state"][0]
    print(f"  left arm:  x={current[0]:.3f} y={current[1]:.3f} z={current[2]:.3f}")
    print(f"  right arm: x={current[7]:.3f} y={current[8]:.3f} z={current[9]:.3f}")

    # Verify image format: 3 cameras, each list[bytes], decode to 224x224x3 uint8
    images = resp["obs"]["images"]
    expected_keys = {"face_view", "left_wrist_view", "right_wrist_view"}
    img_check_errors = []
    if set(images.keys()) != expected_keys:
        img_check_errors.append(f"image keys mismatch: got {set(images.keys())}, expected {expected_keys}")
    for name in expected_keys:
        if name not in images:
            continue
        img_data = images[name]
        if not isinstance(img_data, list) or len(img_data) != 1:
            img_check_errors.append(f"{name}: expected list of 1, got {type(img_data)} len={len(img_data) if hasattr(img_data, '__len__') else '?'}")
            continue
        if not isinstance(img_data[0], (bytes, bytearray)):
            img_check_errors.append(f"{name}: expected bytes, got {type(img_data[0])}")
            continue
        from robot_bridge.utils.image import decode_jpeg
        decoded = decode_jpeg(img_data)
        if decoded.shape != (1, 224, 224, 3):
            img_check_errors.append(f"{name}: decoded shape {decoded.shape}, expected (1, 224, 224, 3)")
        if decoded.dtype != np.uint8:
            img_check_errors.append(f"{name}: decoded dtype {decoded.dtype}, expected uint8")
    if img_check_errors:
        print("  IMAGE FORMAT CHECK FAILED:")
        for e in img_check_errors:
            print(f"    {e}")
        import sys
        sys.exit(1)
    print(f"  images: {sorted(images.keys())}, format: list[bytes] -> (1,224,224,3) uint8 OK")

    log = {
        "t_get_obs": [],
        "t_execute": [],
        "dt_get_obs": [],
        "dt_execute": [],
        "obs_lag": [],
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
        # 1. get_obs — blocks until action queue is empty
        request = {
            "cmd": "get_obs",
            "slave_state_ts": slave_offsets,
            "master_state_ts": master_offsets,
            "image_ts": [0.0],
            "image_format": {"size": [224, 224], "encoding": "jpeg", "quality": 90},
        }
        t0 = time.time()
        resp = client.call(request)
        t1 = time.time()
        t_obs = t1 - t_start
        obs = resp["obs"]
        log["t_get_obs"].append(t_obs)
        log["dt_get_obs"].append(t1 - t0)
        log["obs_lag"].append(obs.get("obs_lag_ms", 0.0))
        log["slave_state"].append(obs["slave_state"].copy())
        log["master_state"].append(obs["master_state"].copy())

        # 2. Simulated inference
        time.sleep(infer_dt)

        # 3. Generate and execute next chunk
        current = obs["slave_state"][-1]
        actions, elapsed = generate_circle_chunk(
            current[:7], current[7:14], elapsed, CHUNK_SIZE, control_dt,
        )
        t0 = time.time()
        client.call({"cmd": "execute", "actions": {"arms": actions}, "blocking": True})
        t1 = time.time()
        t_exec = t1 - t_start
        log["t_execute"].append(t_exec)
        log["dt_execute"].append(t1 - t0)

        print(f"  [sync] iter {i+1}/{args.iterations}  "
              f"t={t_obs:.2f}s  "
              f"slave_yz=({current[1]:.3f},{current[2]:.3f})")

    # Wait for queue to drain
    while True:
        resp = client.call({"cmd": "is_idle"})
        if resp.get("idle"):
            break
        time.sleep(0.001)

    total_time = time.time() - t_start
    print(f"\n  [sync] Done: {args.iterations} iterations in {total_time:.1f}s "
          f"({total_time/args.iterations:.3f}s/iter)")

    passed = print_metrics(log)

    save_plot(log, slave_offsets, master_offsets, args.output_dir)

    client.close()
    print("Done.")

    import sys
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
