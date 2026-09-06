"""Control plane end-to-end: JSON WebSocket client against a full
PolicyManager (local-path train source, mock policy backend)."""

import json
import sys
import time
import urllib.request
from pathlib import Path

import pytest

from robot_bridge.policy_manager import sources as sources_mod
from robot_bridge.policy_manager.runner import InstanceRegistry
from robot_bridge.policy_manager.server import ManagerServer, PolicyManager
from robot_bridge.policy_manager.sources import TrainSource
from robot_bridge.policy_manager.store import LocalStore
from robot_bridge.policy_manager.sync import SyncManager
from robot_bridge.utils.logging import configure_logging
from tests.policy_manager.conftest import make_step

REPO_ROOT = Path(__file__).resolve().parents[2]
POLICY_PORT = 18920
UI_PORT = 18990    # away from the instance port range


@pytest.fixture
def stack(tmp_path, train_root):
    configure_logging()
    # train servers are runtime state, not config: seed the saved list
    sources_mod.save(tmp_path / "ckpts",
                     [TrainSource(alias="local", ssh_host=None, root=str(train_root))])
    config = {
        "backends": {
            "mock": {
                "config": "configs/policy_backends/mock.yaml",
                "ckpt_root": str(tmp_path / "ckpts"),
                "gpu_memory_env": "XLA_PYTHON_CLIENT_MEM_FRACTION",
            }
        },
        "max_concurrent_syncs": 2,
        "disk_reserve_gb": 0,
    }
    registry = InstanceRegistry(
        REPO_ROOT, python_exe=sys.executable, port_base=POLICY_PORT, default_gpu="",
        probe_timeout_s=30.0, probe_interval_s=0.3, sigint_grace_s=8.0,
        log_dir=tmp_path / "logs",
    )
    manager = PolicyManager(config, repo_root=REPO_ROOT, registry=registry)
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
                f"instances={state['instances']}, jobs={state['jobs']}"
            time.sleep(0.2)

    def close(self):
        self._ws.close()


def test_full_flow(stack):
    c = Client()
    try:
        # initial snapshot
        state = c.status()
        assert state["instances"] == []
        assert list(state["backends"]) == ["mock"]
        assert state["port_base"] == POLICY_PORT
        assert state["suggested_port"] == POLICY_PORT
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

        # sync two models
        for path in ("g1/run_a/10000", "g1/run_a/20000"):
            resp = c.call({"cmd": "sync", "backend": "mock", "host": "local",
                           "path": path})
            assert resp["status"] == "ok" and resp["size"] > 0
        state = c.wait(lambda s: len(s["jobs"]) == 2
                       and all(j["state"] == "done" for j in s["jobs"]),
                       what="both syncs done")
        assert {m["path"] for m in state["local"]} == {"g1/run_a/10000", "g1/run_a/20000"}

        # Existing weights can receive a metadata-only backfill.
        refresh = c.call({"cmd": "refresh_metadata", "backend": "mock", "host": "local",
                          "path": "g1/run_a/10000"})
        assert refresh["status"] == "ok"
        state = c.wait(lambda s: len(s["jobs"]) == 3 and s["jobs"][-1]["state"] == "done",
                       what="metadata refresh done")
        assert state["jobs"][-1]["kind"] == "metadata"

        # deploy both — two instances side by side on consecutive ports
        r1 = c.call({"cmd": "deploy", "backend": "mock", "host": "local",
                     "path": "g1/run_a/10000"})
        assert r1["status"] == "ok" and r1["port"] == POLICY_PORT
        r2 = c.call({"cmd": "deploy", "backend": "mock", "host": "local",
                     "path": "g1/run_a/20000"})
        assert r2["port"] == POLICY_PORT + 1
        state = c.wait(lambda s: len(s["instances"]) == 2
                       and all(i["state"] in ("running", "error") for i in s["instances"]),
                       what="both instances up")
        assert [i["state"] for i in state["instances"]] == ["running", "running"], state["instances"]
        by_path = {m["path"]: m for m in state["local"]}
        assert by_path["g1/run_a/10000"]["instances"] == [POLICY_PORT]
        assert by_path["g1/run_a/20000"]["instances"] == [POLICY_PORT + 1]
        assert c.status()["suggested_port"] == POLICY_PORT + 2

        # deployed model: no delete, no resync
        assert "stop the instance" in c.call(
            {"cmd": "delete_local", "backend": "mock", "host": "local",
             "path": "g1/run_a/10000"})["message"]
        assert c.call({"cmd": "sync", "backend": "mock", "host": "local",
                       "path": "g1/run_a/10000"})["status"] == "error"
        assert c.call({"cmd": "refresh_metadata", "backend": "mock", "host": "local",
                       "path": "g1/run_a/10000"})["status"] == "error"

        # per-instance logs
        resp = c.call({"cmd": "get_log", "target": "policy", "port": POLICY_PORT})
        assert resp["status"] == "ok" and any(f"port={POLICY_PORT}" in line
                                             for line in resp["lines"])
        assert c.call({"cmd": "get_log", "target": "policy"})["status"] == "error"
        assert c.call({"cmd": "get_log", "target": "manager"})["lines"]

        # port conflict: same port without replace → structured error
        resp = c.call({"cmd": "deploy", "backend": "mock", "host": "local",
                       "path": "g1/run_a/20000", "port": POLICY_PORT})
        assert resp["status"] == "error"
        assert resp["reason"] == "port_in_use_by_instance"
        assert resp["port"] == POLICY_PORT
        assert resp["suggested_port"] == POLICY_PORT + 2
        assert resp["instance"]["path"] == "g1/run_a/10000"

        # replace=true on that port: model swaps, port stays
        assert c.call({"cmd": "deploy", "backend": "mock", "host": "local",
                       "path": "g1/run_a/20000", "port": POLICY_PORT,
                       "replace": True})["status"] == "ok"
        state = c.wait(lambda s: any(i["port"] == POLICY_PORT and i["state"] == "running"
                                     and i["path"] == "g1/run_a/20000"
                                     for i in s["instances"]), what="replaced")
        assert len(state["instances"]) == 2

        # stop one: entry disappears, port freed, the other keeps running
        assert c.call({"cmd": "stop_instance", "port": POLICY_PORT})["status"] == "ok"
        state = c.status()
        assert [i["port"] for i in state["instances"]] == [POLICY_PORT + 1]
        assert state["suggested_port"] == POLICY_PORT

        # now deletable
        assert c.call({"cmd": "delete_local", "backend": "mock", "host": "local",
                       "path": "g1/run_a/10000"})["status"] == "ok"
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
        assert c.call({"cmd": "stop_instance", "port": 65000})["status"] == "error"

        # unreachable train server host
        assert c.call({"cmd": "sync", "backend": "mock", "host": "nohost",
                       "path": "g/r/1"})["status"] == "error"
    finally:
        c.close()


def test_deploy_memory_and_gpu_defaults(stack, tmp_path, monkeypatch):
    """memory_gb from the dialog becomes a fraction of the chosen card."""
    from robot_bridge.policy_manager import gpus as gpus_mod
    from robot_bridge.policy_manager.store import LocalStore
    gpus = gpus_mod.parse_query("0, NVIDIA GeForce RTX 4090, 24564, 0, 24564\n")
    monkeypatch.setattr(gpus_mod, "query", lambda: gpus)
    stack.registry._inventory = gpus_mod.GpuInventory()

    store = LocalStore(stack._specs["mock"])
    d = make_step(tmp_path / "ckpts" / "local" / "g" / "r", "1")
    store.write_sidecar(d, source="s", nbytes=1)

    c = Client()
    try:
        assert c.status()["suggested_gpu"] == "0"
        assert c.call({"cmd": "deploy", "backend": "mock", "host": "local",
                       "path": "g/r/1", "memory_gb": 8})["status"] == "ok"
        state = c.wait(lambda s: s["instances"] and
                       s["instances"][0]["state"] in ("running", "error"),
                       what="instance up")
        inst = state["instances"][0]
        assert inst["gpu"] == "0"
        assert inst["memory_gb"] == 8
        assert inst["memory_fraction"] == pytest.approx(0.3335, abs=1e-4)
    finally:
        c.close()


def test_add_and_remove_source(stack, tmp_path):
    """Train servers are editable at runtime and survive a restart."""
    second = tmp_path / "train2"
    make_step(second / "g9" / "run_z", "700")

    c = Client()
    try:
        assert list(c.status()["remote"]["mock"]) == ["local"]

        # add: scanned on the way in, so the model list is immediately there
        resp = c.call({"cmd": "add_source", "backend": "mock",
                       "url": str(second), "alias": "second"})
        assert resp["status"] == "ok" and resp["alias"] == "second" and resp["models"] == 1
        state = c.status()
        entry = state["remote"]["mock"]["second"]
        assert entry["root"] == str(second) and entry["scanned_at"] is not None
        assert [m["path"] for m in entry["models"]] == ["g9/run_z/700"]

        # it is usable straight away, no restart
        assert c.call({"cmd": "sync", "backend": "mock", "host": "second",
                       "path": "g9/run_z/700"})["status"] == "ok"
        c.wait(lambda s: any(j["host"] == "second" and j["state"] == "done"
                             for j in s["jobs"]), what="second-source sync")

        # rejections: duplicate alias, unsafe alias, unreachable root
        for req, msg in (
            ({"url": str(second), "alias": "second"}, "already exists"),
            ({"url": str(second), "alias": "../evil"}, "invalid alias"),
            ({"url": str(tmp_path / "nope"), "alias": "nope"}, "cannot scan"),
            ({"url": ""}, "url is required"),
        ):
            resp = c.call({"cmd": "add_source", "backend": "mock", **req})
            assert resp["status"] == "error" and msg in resp["message"], (req, resp)
        assert list(c.status()["remote"]["mock"]) == ["local", "second"]

        # remove: the server is forgotten, the synced model is not
        resp = c.call({"cmd": "remove_source", "backend": "mock", "host": "second"})
        assert resp["status"] == "ok" and resp["orphaned_local"] == 1
        state = c.status()
        assert list(state["remote"]["mock"]) == ["local"]
        assert any(m["host"] == "second" and m["complete"] for m in state["local"])
        assert (tmp_path / "ckpts" / "second" / "g9" / "run_z" / "700").is_dir()

        assert c.call({"cmd": "remove_source", "backend": "mock",
                       "host": "second"})["status"] == "error"
    finally:
        c.close()

    # a restart reads the edited list back off disk
    assert [s.alias for s in stack._specs["mock"].sources] == ["local"]
    assert sources_mod.load(tmp_path / "ckpts") == stack._specs["mock"].sources


def test_remove_source_refused_while_syncing(tmp_path, train_root):
    """A source in use by a job cannot be pulled out from under it."""
    class BusySync(SyncManager):
        def jobs(self):
            return [{"backend": "mock", "host": "local", "path": "g1/run_a/10000",
                     "state": "running"}]

    sources_mod.save(tmp_path / "ckpts",
                     [TrainSource(alias="local", ssh_host=None, root=str(train_root))])
    config = {"backends": {"mock": {"config": "configs/policy_backends/mock.yaml",
                                    "ckpt_root": str(tmp_path / "ckpts")}}}
    manager = PolicyManager(config, repo_root=REPO_ROOT, sync=BusySync())
    resp = manager.handle({"cmd": "remove_source", "backend": "mock", "host": "local"})
    assert resp["status"] == "error" and "in flight" in resp["message"]
    assert [s.alias for s in manager._specs["mock"].sources] == ["local"]


def test_disk_reserve_refuses_sync(tmp_path, train_root):
    sources_mod.save(tmp_path / "ckpts",
                     [TrainSource(alias="local", ssh_host=None, root=str(train_root))])
    config = {
        "backends": {"mock": {"config": "configs/policy_backends/mock.yaml",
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
