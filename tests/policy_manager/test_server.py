"""Control plane end-to-end: JSON WebSocket client against a full
PolicyManager (local-path train source, mock policy backend)."""

import json
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from robot_bridge.policy_manager.runner import PolicyServerRunner
from robot_bridge.policy_manager.server import ManagerServer, PolicyManager
from robot_bridge.policy_manager.store import LocalStore
from robot_bridge.utils.logging import configure_logging

from tests.policy_manager.conftest import make_step

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_PORT = 18920
UI_PORT = 18921


@pytest.fixture
def stack(tmp_path, train_root):
    configure_logging()
    config = {
        "backends": {
            "mock": {
                "config": "configs/policy_backends/mock.yaml",
                "train_urls": [str(train_root)],
                "ckpt_root": str(tmp_path / "ckpts"),
            }
        },
        "max_concurrent_syncs": 2,
        "disk_reserve_gb": 0,
    }
    runner = PolicyServerRunner(
        REPO_ROOT, python_exe=sys.executable, port=POLICY_PORT, gpu="",
        probe_timeout_s=30.0, probe_interval_s=0.3, sigint_grace_s=8.0,
        log_file=tmp_path / "policy.log",
    )
    manager = PolicyManager(config, repo_root=REPO_ROOT, runner=runner)
    server = ManagerServer(manager, host="127.0.0.1", port=UI_PORT)
    server.start()
    time.sleep(0.3)
    yield manager
    server.stop()
    manager.shutdown()


class Client:
    def __init__(self, port=UI_PORT):
        import websockets.sync.client
        self._ws = websockets.sync.client.connect(f"ws://127.0.0.1:{port}/ws")
        self._id = 0

    def call(self, req):
        self._id += 1
        req["id"] = self._id
        self._ws.send(json.dumps(req))
        resp = json.loads(self._ws.recv(timeout=15))
        assert resp["id"] == self._id
        return resp

    def status(self):
        resp = self.call({"cmd": "status"})
        assert resp["status"] == "ok"
        return resp["state"]

    def wait(self, predicate, timeout=60.0, what="condition"):
        deadline = time.monotonic() + timeout
        while True:
            state = self.status()
            if predicate(state):
                return state
            assert time.monotonic() < deadline, f"timeout waiting for {what}: " \
                f"server={state['server']}, jobs={state['jobs']}"
            time.sleep(0.2)

    def close(self):
        self._ws.close()


def test_full_flow(stack):
    c = Client()
    try:
        # initial snapshot
        state = c.status()
        assert state["server"]["state"] == "stopped"
        assert state["backends"] == ["mock"]
        assert state["disk"]["mock"]["free"] > 0
        entry = state["remote"]["mock"]["local"]
        assert entry["scanned_at"] is None and entry["models"] == []

        # scan the train server
        assert c.call({"cmd": "scan_remote", "backend": "mock"})["status"] == "ok"
        state = c.status()
        models = {m["path"]: m for m in state["remote"]["mock"]["local"]["models"]}
        assert len(models) == 4
        assert all(m["local_state"] == "absent" for m in models.values())
        assert not models["g2/run_c/5000"]["committed"]

        # sync one model, wait for completion
        resp = c.call({"cmd": "sync", "backend": "mock", "host": "local",
                       "path": "g1/run_a/10000"})
        assert resp["status"] == "ok" and resp["size"] > 0
        state = c.wait(lambda s: s["jobs"] and s["jobs"][0]["state"] == "done",
                       what="sync done")
        (local,) = state["local"]
        assert local["path"] == "g1/run_a/10000" and local["complete"]
        remote_m = {m["path"]: m for m in state["remote"]["mock"]["local"]["models"]}
        assert remote_m["g1/run_a/10000"]["local_state"] == "complete"

        # deploy it (mock backend starts in seconds)
        assert c.call({"cmd": "deploy", "backend": "mock", "host": "local",
                       "path": "g1/run_a/10000"})["status"] == "ok"
        state = c.wait(lambda s: s["server"]["state"] in ("running", "error"),
                       what="server running")
        assert state["server"]["state"] == "running", state["server"]["error"]
        assert state["server"]["model"] == "local/g1/run_a/10000"
        (local,) = state["local"]
        assert local["active"] is True

        # deployed model cannot be deleted or resynced
        assert "stop the server" in c.call(
            {"cmd": "delete_local", "backend": "mock", "host": "local",
             "path": "g1/run_a/10000"})["message"]
        assert c.call({"cmd": "sync", "backend": "mock", "host": "local",
                       "path": "g1/run_a/10000"})["status"] == "error"

        # policy log is served
        resp = c.call({"cmd": "get_log", "target": "policy", "lines": 100})
        assert resp["status"] == "ok" and isinstance(resp["lines"], list)
        resp = c.call({"cmd": "get_log", "target": "manager", "lines": 100})
        assert resp["status"] == "ok" and resp["lines"]

        # stop, then delete works
        assert c.call({"cmd": "stop_server"})["status"] == "ok"
        state = c.wait(lambda s: s["server"]["state"] == "stopped", what="stopped")
        assert state["server"]["current"] is not None  # kept for restart
        assert c.call({"cmd": "delete_local", "backend": "mock", "host": "local",
                       "path": "g1/run_a/10000"})["status"] == "ok"
        assert c.status()["local"] == []
    finally:
        c.close()


def test_deploy_validation(stack, tmp_path):
    c = Client()
    store = LocalStore(stack._specs["mock"])
    try:
        # nonexistent
        resp = c.call({"cmd": "deploy", "backend": "mock", "host": "local",
                       "path": "g/r/1"})
        assert resp["status"] == "error" and "no such local model" in resp["message"]

        # incomplete (no sidecar)
        make_step(tmp_path / "ckpts" / "local" / "g" / "r", "1")
        resp = c.call({"cmd": "deploy", "backend": "mock", "host": "local",
                       "path": "g/r/1"})
        assert "incomplete" in resp["message"]

        # legacy without policy_config
        d2 = make_step(tmp_path / "ckpts" / "local" / "g" / "r", "2", legacy=True)
        store.write_sidecar(d2, source="s", nbytes=1)
        resp = c.call({"cmd": "deploy", "backend": "mock", "host": "local",
                       "path": "g/r/2"})
        assert "policy_config" in resp["message"]

        # unknown backend / cmd / dispatch cannot reach private methods
        assert c.call({"cmd": "deploy", "backend": "nope", "host": "local",
                       "path": "g/r/1"})["status"] == "error"
        assert c.call({"cmd": "nope"})["status"] == "error"
        assert c.call({"cmd": "_spec"})["status"] == "error"

        # unreachable train server host
        assert c.call({"cmd": "sync", "backend": "mock", "host": "nohost",
                       "path": "g/r/1"})["status"] == "error"
    finally:
        c.close()


def test_disk_reserve_refuses_sync(tmp_path, train_root):
    config = {
        "backends": {"mock": {"config": "configs/policy_backends/mock.yaml",
                              "train_urls": [str(train_root)],
                              "ckpt_root": str(tmp_path / "ckpts")}},
        "disk_reserve_gb": 10 ** 9,   # absurd reserve: nothing fits
    }
    manager = PolicyManager(config, repo_root=REPO_ROOT)
    resp = manager.handle({"cmd": "sync", "backend": "mock", "host": "local",
                           "path": "g1/run_a/10000"})
    assert resp["status"] == "error" and "insufficient disk" in resp["message"]


def test_serves_operator_page(stack):
    with urllib.request.urlopen(f"http://127.0.0.1:{UI_PORT}/", timeout=5) as r:
        body = r.read().decode()
        assert r.headers["Content-Type"].startswith("text/html")
    assert "Policy Manager" in body
    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(f"http://127.0.0.1:{UI_PORT}/nope", timeout=5)
    assert exc_info.value.code == 404
