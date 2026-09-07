"""Wire-surface dispatch: ``handle_{cmd}`` is the whole command surface.

Plain controller methods (e.g. ``shutdown``) must not be remotely
callable, unknown cmds return an error instead of hitting a getattr
fallback, and unsupported capabilities report a clean error.
"""

import importlib
import threading
import time
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from robot_bridge.policy.backends.mock import MockPolicyBackend
from robot_bridge.policy.server import create_backend, create_policy_server
from robot_bridge.robot.controllers.mock import MockRobotController
from robot_bridge.robot.server import create_robot_server
from robot_bridge.transport import WebSocketClient

PORT = 18940


@pytest.fixture(scope="module")
def robot_client():
    controller = MockRobotController({
        "obs": {
            "slave_state": {"__type__": "np.ndarray", "shape": [14], "dtype": "float32"},
        },
        "action": {
            "arms": {"__type__": "np.ndarray", "shape": [None, 14], "dtype": "float32"},
        },
    })
    server = create_robot_server(controller, host="127.0.0.1", port=PORT)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(0.3)
    client = WebSocketClient(url=f"ws://127.0.0.1:{PORT}")
    yield client
    client.close()
    server.shutdown()


def test_handle_cmds_still_served(robot_client):
    resp = robot_client.call({"cmd": "get_obs", "slave_state_ts": [0.0]})
    assert resp["status"] == "ok"
    assert resp["obs"]["slave_state"].shape == (1, 14)

    actions = np.zeros((5, 14), dtype=np.float32)
    resp = robot_client.call({"cmd": "execute", "actions": {"arms": actions}})
    assert resp["status"] == "ok"
    assert resp["queued"] == 5

    resp = robot_client.call({"cmd": "is_idle"})
    assert resp["status"] == "ok" and resp["idle"] is True


def test_unknown_cmd_is_error(robot_client):
    resp = robot_client.call({"cmd": "definitely_not_a_cmd"})
    assert resp["status"] == "error"
    assert "Unknown cmd" in resp["message"]


def test_plain_methods_not_remotely_callable(robot_client):
    # shutdown/homing are in-process API; only handle_-prefixed methods
    # are commands.  homing has a wrapper; shutdown deliberately not.
    resp = robot_client.call({"cmd": "shutdown"})
    assert resp["status"] == "error"
    assert "Unknown cmd" in resp["message"]


def test_unsupported_capability_reports_error(robot_client):
    # Mock doesn't implement recording: the wrapper exists, the plain
    # method raises NotImplementedError → clean error response.
    resp = robot_client.call({"cmd": "start_recording"})
    assert resp["status"] == "error"
    assert "recording" in resp["message"]


def test_unknown_get_obs_param_fails_loudly(robot_client):
    resp = robot_client.call({"cmd": "get_obs", "slave_state_ts": [0.0], "phase_ts": [0.0]})
    assert resp["status"] == "error"
    assert "phase_ts" in resp["message"]


def test_policy_server_requires_cmd(monkeypatch):
    backend = MockPolicyBackend({
        "obs": {"state": {"__type__": "np.ndarray", "shape": [None, 32], "dtype": "float32"}},
        "act": {"actions": {"__type__": "np.ndarray", "shape": [10, 28], "dtype": "float32"}},
    })
    server = create_policy_server(backend, host="127.0.0.1", port=PORT + 1)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    time.sleep(0.3)
    client = WebSocketClient(url=f"ws://127.0.0.1:{PORT + 1}")
    try:
        assert client.call({"cmd": "reset"}) == {"status": "ok"}  # default no-op
        reset = Mock()
        monkeypatch.setattr(backend, "reset", reset)
        assert client.call({"cmd": "reset"}) == {"status": "ok"}
        reset.assert_called_once_with()
        state = np.zeros((3, 32), dtype=np.float32)
        resp = client.call({"cmd": "infer", "state": state})
        assert resp["status"] == "ok"
        assert resp["actions"].shape == (10, 28)

        # No cmd → error, not a confusing infer failure
        resp = client.call({"state": state})
        assert resp["status"] == "error"
        assert "Unknown cmd" in resp["message"]
    finally:
        client.close()
        server.shutdown()


@pytest.mark.parametrize(("name", "class_name"), [("dm05", "DM05Backend"), ("mem0", "Mem0Backend")])
def test_policy_server_optional_backends_are_lazy(monkeypatch, name, class_name):
    backend = Mock()
    importer = Mock(return_value=SimpleNamespace(**{class_name: backend}))
    monkeypatch.setattr(importlib, "import_module", importer)
    params = {"family": name}
    assert create_backend({"backend": name, "params": params}) is backend.return_value
    importer.assert_called_once_with(f"robot_bridge.policy.backends.{name}")
    backend.assert_called_once_with(params)
