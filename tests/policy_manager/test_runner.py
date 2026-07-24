"""Policy server lifecycle with the mock backend (fast startup)."""

import os
import signal
import sys
import time
from pathlib import Path

import pytest

from robot_bridge.policy_manager.backends import BackendSpec
from robot_bridge.policy_manager.runner import PolicyServerRunner

REPO_ROOT = Path(__file__).resolve().parents[2]
PORT = 18910


def make_runner(tmp_path, port=PORT, **kw):
    kw.setdefault("python_exe", sys.executable)
    kw.setdefault("probe_timeout_s", 30.0)
    kw.setdefault("probe_interval_s", 0.3)
    kw.setdefault("sigint_grace_s", 8.0)
    return PolicyServerRunner(
        REPO_ROOT, port=port, gpu="", log_file=tmp_path / "policy.log", **kw
    )


@pytest.fixture
def spec():
    return BackendSpec(name="mock", config="configs/policy_backends/mock.yaml",
                       ckpt_root=Path("/unused"))


def wait_runner(runner, states, timeout=30.0):
    deadline = time.monotonic() + timeout
    while runner.get_status()["state"] not in states:
        assert time.monotonic() < deadline, \
            f"runner stuck: {runner.get_status()['state']} ({runner.get_status()['error']})"
        time.sleep(0.1)
    return runner.get_status()


def test_deploy_run_stop_restart(spec, tmp_path):
    runner = make_runner(tmp_path)
    try:
        runner.deploy(spec, "local", "g/r/1", step_dir=Path("/unused/step"))
        st = wait_runner(runner, ("running", "error"))
        assert st["state"] == "running", st["error"]
        assert st["model"] == "local/g/r/1"
        assert st["metadata"] == {}       # mock backend has no metadata
        assert st["pid"] is not None
        assert runner.is_active("mock", "local", "g/r/1")
        assert not runner.is_active("mock", "local", "g/r/2")

        # child log captured (ring + file)
        time.sleep(0.3)
        assert any("Policy server starting" in line for line in runner.get_log())
        assert (tmp_path / "policy.log").exists()

        # busy guard: a second deploy during starting/stopping errors out
        runner.stop()
        with pytest.raises(RuntimeError, match="busy"):
            runner.stop()
        st = wait_runner(runner, ("stopped",))
        assert st["current"] is not None  # kept for one-click restart
        assert st["pid"] is None

        # restart the same model
        runner.deploy(spec, "local", "g/r/1", step_dir=Path("/unused/step"))
        st = wait_runner(runner, ("running", "error"))
        assert st["state"] == "running", st["error"]
    finally:
        runner.shutdown()


def test_stop_with_attached_client_is_fast(spec, tmp_path):
    """An attached client must not delay the stop until the SIGINT
    grace period expires (regression: non-daemon handler threads kept
    the child alive in recv() for the full 20s)."""
    import websockets.sync.client
    runner = make_runner(tmp_path, port=PORT + 4, sigint_grace_s=15.0)
    try:
        runner.deploy(spec, "local", "g/r/1", step_dir=Path("/unused/step"))
        st = wait_runner(runner, ("running", "error"))
        assert st["state"] == "running", st["error"]

        client = websockets.sync.client.connect(
            f"ws://127.0.0.1:{PORT + 4}", compression=None, max_size=None)
        try:
            t0 = time.monotonic()
            runner.stop()
            wait_runner(runner, ("stopped",), timeout=20)
            elapsed = time.monotonic() - t0
            # well under the 15s grace → the graceful path worked
            assert elapsed < 8.0, f"stop took {elapsed:.1f}s (escalation kicked in?)"
        finally:
            try:
                client.close()
            except Exception:
                pass
    finally:
        runner.shutdown()


def test_crash_detection(spec, tmp_path):
    runner = make_runner(tmp_path, port=PORT + 1)
    try:
        runner.deploy(spec, "local", "g/r/1", step_dir=Path("/unused/step"))
        st = wait_runner(runner, ("running", "error"))
        assert st["state"] == "running", st["error"]
        os.kill(st["pid"], signal.SIGKILL)   # simulate a crash
        st = wait_runner(runner, ("error",), timeout=10)
        assert "exited" in st["error"]

        # recovery: deploy works again from error state
        runner.deploy(spec, "local", "g/r/1", step_dir=Path("/unused/step"))
        st = wait_runner(runner, ("running", "error"))
        assert st["state"] == "running", st["error"]
    finally:
        runner.shutdown()


def test_probe_timeout_kills_child(spec, tmp_path):
    # a "python" that starts but never serves the port
    fake = tmp_path / "fake_python"
    fake.write_text("#!/bin/bash\nsleep 300\n")
    fake.chmod(0o755)
    runner = make_runner(tmp_path, port=PORT + 2, python_exe=str(fake),
                         probe_timeout_s=2.0, sigint_grace_s=1.0, sigterm_grace_s=1.0)
    try:
        runner.deploy(spec, "local", "g/r/1", step_dir=Path("/unused/step"))
        st = wait_runner(runner, ("error",), timeout=15)
        assert "not ready" in st["error"]
        assert st["pid"] is None   # the hung child was killed
    finally:
        runner.shutdown()


def test_spawn_failure(spec, tmp_path):
    runner = make_runner(tmp_path, port=PORT + 3, python_exe="/nonexistent/python")
    try:
        runner.deploy(spec, "local", "g/r/1", step_dir=Path("/unused/step"))
        st = wait_runner(runner, ("error",), timeout=10)
        assert "spawn failed" in st["error"]
    finally:
        runner.shutdown()
