"""End-to-end test: mock robot + mock policy + scheduler.

Both servers use mock backends — no real robot or GPU needed.
"""

import subprocess
import sys
import time

import numpy as np

from robot_bridge.transport.websocket import WebSocketClient


def wait_for_server(url, timeout=30):
    """Wait until a server is accepting connections."""
    start = time.time()
    while time.time() - start < timeout:
        try:
            client = WebSocketClient(url=url, timeout=2)
            client.close()
            return True
        except Exception:
            time.sleep(0.5)
    return False


def test_full_pipeline():
    """Test the complete pipeline with mock backends on both sides."""
    repo_root = subprocess.check_output(
        ["git", "rev-parse", "--show-toplevel"], text=True
    ).strip()

    # Start mock policy server
    policy_proc = subprocess.Popen(
        [
            sys.executable, "scripts/run_policy_server.py",
            "--backend", "mock",
            "--port", "8000",
        ],
        cwd=repo_root,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )

    # Start mock robot server
    robot_proc = subprocess.Popen(
        [
            sys.executable, "scripts/run_robot_server.py",
            "--controller", "mock",
            "--port", "9000",
        ],
        cwd=repo_root,
        stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )

    try:
        assert wait_for_server("ws://localhost:8000"), "Policy server did not start"
        assert wait_for_server("ws://localhost:9000"), "Robot server did not start"

        # Test robot server: get_obs
        robot_client = WebSocketClient(url="ws://localhost:9000")
        resp = robot_client.call({"cmd": "get_obs"})
        assert resp["status"] == "ok"
        assert np.array(resp["obs"]["slave_state"]).shape == (14,)
        assert set(resp["obs"]["images"].keys()) == {"face_view", "left_wrist_view", "right_wrist_view"}
        print("✓ robot_server get_obs")

        # Test robot server: execute
        actions = np.zeros((5, 14), dtype=np.float32)
        resp = robot_client.call({"cmd": "execute", "actions": actions})
        assert resp["status"] == "ok"
        print("✓ robot_server execute")

        # Test robot server: is_idle
        time.sleep(0.1)
        resp = robot_client.call({"cmd": "is_idle"})
        assert resp["status"] == "ok"
        print("✓ robot_server is_idle")

        # Test policy server: infer
        policy_client = WebSocketClient(url="ws://localhost:8000")
        obs = {
            "images": {
                "left_wrist_view": np.zeros((224, 224, 3), dtype=np.uint8),
                "face_view": np.zeros((224, 224, 3), dtype=np.uint8),
                "right_wrist_view": np.zeros((224, 224, 3), dtype=np.uint8),
            },
            "prompt": "",
            "state": np.zeros((6, 32), dtype=np.float32),
        }
        resp = policy_client.call(obs)
        assert "actions" in resp
        assert np.array(resp["actions"]).shape == (30, 28)
        print("✓ policy_server infer")

        robot_client.close()
        policy_client.close()

        print("\nAll tests passed!")

    finally:
        policy_proc.terminate()
        robot_proc.terminate()
        policy_proc.wait(timeout=5)
        robot_proc.wait(timeout=5)


if __name__ == "__main__":
    test_full_pipeline()
