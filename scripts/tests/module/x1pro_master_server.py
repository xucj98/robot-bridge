#!/usr/bin/env python3
"""Module test for the X1 Pro Master controller.

Tests the master arm server running on x1pro-m:
  1. get_obs — read master arm state
  2. set_mode("end_pose") — switch to SDK end-pose control
  3. execute — TOPPRA alignment (move master to a target pose)
  4. set_mode("teleop") — switch to gravity compensation
  5. get_obs in teleop mode — verify SDK stream still works

Usage:
    # 1. Start master server on x1pro-m (ssh):
    ssh xr@192.168.31.118 "cd ~/Projects/robot-bridge && \
        ~/Projects/sdk_robot/.venv/bin/python3 scripts/run_robot_server.py \
        --config configs/robot_controllers/x1pro_master.yaml \
        --port 9948 --overrides params.sdk_url=x2://127.0.0.1:50051"

    # 2. Run this script locally:
    python scripts/tests/module/x1pro_master_server.py \
        --robot-url ws://192.168.31.118:9948
"""

import argparse
import time

import numpy as np

from robot_bridge.transport.websocket import WebSocketClient


def test_get_obs(client, iterations=5):
    """Test reading master arm state."""
    print("\n=== Test 1: get_obs ===")
    for i in range(iterations):
        resp = client.call({
            "cmd": "get_obs",
            "master_state_ts": [0.0],
        })
        if resp["status"] != "ok":
            print(f"  iter {i}: ERROR: {resp}")
            return False
        obs = resp["obs"]
        state = obs["master_state"]
        lag = obs.get("obs_lag_ms", 0)
        print(f"  iter {i}: state={state.shape}, lag={lag:.1f}ms, "
              f"pose_l={state[0, :6]}, gripper_l={state[0, 6]:.2f}, "
              f"pose_r={state[0, 7:13]}, gripper_r={state[0, 13]:.2f}")
        time.sleep(0.1)
    return True


def test_set_mode(client, mode):
    """Test mode switching."""
    print(f"\n=== Test: set_mode('{mode}') ===")
    resp = client.call({"cmd": "set_mode", "mode": mode})
    if resp["status"] != "ok":
        print(f"  ERROR: {resp}")
        return False
    print(f"  OK")
    return True


def test_get_obs_in_mode(client, mode, iterations=3):
    """Verify get_obs works in a specific mode."""
    print(f"\n=== Test: get_obs in '{mode}' mode ===")
    for i in range(iterations):
        resp = client.call({
            "cmd": "get_obs",
            "master_state_ts": [0.0],
        })
        if resp["status"] != "ok":
            print(f"  iter {i}: ERROR: {resp}")
            return False
        obs = resp["obs"]
        state = obs["master_state"]
        lag = obs.get("obs_lag_ms", 0)
        print(f"  iter {i}: lag={lag:.1f}ms, pose_l={state[0, :3]}, pose_r={state[0, 7:10]}")
        time.sleep(0.1)
    return True


def test_execute_align(client):
    """Test TOPPRA alignment — move master to a small offset from current pose."""
    print("\n=== Test: execute (TOPPRA alignment) ===")

    # Get current master pose
    resp = client.call({"cmd": "get_obs", "master_state_ts": [0.0]})
    if resp["status"] != "ok":
        print(f"  get_obs failed: {resp}")
        return False
    current = resp["obs"]["master_state"][0]

    # Create a small target: 2cm offset in Z for both arms
    target = current.copy()
    target[2] += 0.02   # left arm Z
    target[9] += 0.02   # right arm Z

    actions = {"arms": target.reshape(1, 14).astype(np.float32)}

    print(f"  current pose_l={current[:6]}")
    print(f"  target  pose_l={target[:6]}")
    print(f"  current pose_r={current[7:13]}")
    print(f"  target  pose_r={target[7:13]}")

    resp = client.call({"cmd": "execute", "actions": actions, "blocking": True})
    if resp["status"] != "ok":
        print(f"  execute failed: {resp}")
        return False
    print(f"  execute returned: {resp}")

    # Wait and check
    time.sleep(1.0)
    resp = client.call({"cmd": "get_obs", "master_state_ts": [0.0]})
    if resp["status"] == "ok":
        after = resp["obs"]["master_state"][0]
        print(f"  after   pose_l={after[:6]}")
        print(f"  after   pose_r={after[7:13]}")
        diff_l = np.linalg.norm(after[:3] - target[:3])
        diff_r = np.linalg.norm(after[7:10] - target[7:10])
        print(f"  diff: l={diff_l*1000:.1f}mm, r={diff_r*1000:.1f}mm")
    return True


def main():
    p = argparse.ArgumentParser(description="X1 Pro Master controller module test")
    p.add_argument("--robot-url", required=True, help="WebSocket URL of master server")
    p.add_argument("--skip-align", action="store_true", help="Skip TOPPRA alignment test")
    args = p.parse_args()

    client = WebSocketClient(args.robot_url)
    print(f"Connected to {args.robot_url}")

    results = []

    # Test 1: get_obs
    results.append(("get_obs", test_get_obs(client, iterations=5)))

    # Test 2: set_mode("end_pose")
    results.append(("set_mode(end_pose)", test_set_mode(client, "end_pose")))

    # Test 3: get_obs in end_pose mode
    results.append(("get_obs(end_pose)", test_get_obs_in_mode(client, "end_pose", iterations=3)))

    # Test 4: execute (TOPPRA alignment)
    if not args.skip_align:
        results.append(("execute(align)", test_execute_align(client)))

    # Test 5: set_mode("teleop") — requires human to verify gravity comp
    results.append(("set_mode(teleop)", test_set_mode(client, "teleop")))

    # Test 6: get_obs in teleop mode (verify SDK stream still works)
    results.append(("get_obs(teleop)", test_get_obs_in_mode(client, "teleop", iterations=3)))

    # Test 7: set_mode("end_pose") — exit gravity comp
    results.append(("set_mode(end_pose)", test_set_mode(client, "end_pose")))

    client.close()

    print("\n" + "=" * 50)
    print("Results:")
    for name, ok in results:
        status = "PASS" if ok else "FAIL"
        print(f"  {name}: {status}")

    all_pass = all(ok for _, ok in results)
    print(f"\n{'ALL PASS' if all_pass else 'SOME FAILED'}")

    # Note for human
    if ("set_mode(teleop)", True) in results:
        print("\nNOTE: set_mode('teleop') succeeded (ROS2 status=1).")
        print("      Please verify manually that the master arm can be")
        print("      freely moved by hand (gravity compensation).")


if __name__ == "__main__":
    main()
