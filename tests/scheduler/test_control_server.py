"""Tests for the scheduler control plane (JSON WebSocket + web page)
and the get_log ring buffer.

Reuses the offline-controller e2e harness: a real scheduler instance
(no run loop needed — the control server only touches get_status /
control_actions / log_clients) with real policy/robot servers behind
it, exercised through a plain JSON WebSocket client exactly like the
browser page.
"""

import json
import logging
import threading
import time
import urllib.request

import numpy as np
import pytest

from robot_bridge.policy.server import create_policy_server
from robot_bridge.robot.controllers.x2robot_offline import X2RobotOfflineController
from robot_bridge.robot.server import create_robot_server
from robot_bridge.scheduler.control import ControlServer
from robot_bridge.scheduler.openpi import OpenPiScheduler
from robot_bridge.utils.logging import configure_logging, get_recent_logs

from tests.scheduler.test_openpi import (  # noqa: F401
    FakePhaseBackend,
    H,
    HORIZON,
    MOVE,
    dataset_dir,
)

PORT = 18800


def test_ring_buffer_captures_logs():
    configure_logging()
    logging.getLogger("robot_bridge.test").info("ring-buffer-probe-1")
    logging.getLogger("robot_bridge.test").info("ring-buffer-probe-2")
    lines = get_recent_logs(50)
    assert any("ring-buffer-probe-2" in l for l in lines)
    # tail semantics
    assert get_recent_logs(1)[-1] == lines[-1]
    assert len(get_recent_logs(1)) == 1


class PromptedBackend(FakePhaseBackend):
    def get_metadata(self):
        meta = super().get_metadata()
        meta["prompts"] = ["pour tea", "observe and pour tea"]
        return meta


@pytest.fixture(scope="module")
def control_stack(dataset_dir, tmp_path_factory):
    configure_logging()
    controller = X2RobotOfflineController({
        "dataset_dir": str(dataset_dir),
        "output_dir": str(tmp_path_factory.mktemp("ctrl_out")),
    })
    robot_server = create_robot_server(controller, host="127.0.0.1", port=PORT)
    backend = PromptedBackend()
    policy_server = create_policy_server(backend, host="127.0.0.1", port=PORT + 1)
    for srv in (robot_server, policy_server):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.5)

    scheduler = OpenPiScheduler(
        policy_url=f"ws://127.0.0.1:{PORT + 1}",
        robot_url=f"ws://127.0.0.1:{PORT}",
        control_hz=20.0,
    )
    control = ControlServer(scheduler, host="127.0.0.1", port=PORT + 2)
    control.start()
    time.sleep(0.3)

    yield scheduler

    control.stop()
    robot_server.shutdown()
    policy_server.shutdown()


class JsonControlClient:
    """Speaks the same protocol as the browser page."""

    def __init__(self, port):
        import websockets.sync.client
        self._ws = websockets.sync.client.connect(f"ws://127.0.0.1:{port}/ws")
        self._id = 0

    def call(self, req):
        self._id += 1
        req["id"] = self._id
        self._ws.send(json.dumps(req))
        resp = json.loads(self._ws.recv(timeout=10))
        assert resp["id"] == self._id
        return resp

    def close(self):
        self._ws.close()


def test_control_status_and_actions(control_stack):
    scheduler = control_stack
    c = JsonControlClient(PORT + 2)
    try:
        resp = c.call({"cmd": "status"})
        assert resp["status"] == "ok"
        state = resp["state"]
        assert state["scheduler"] == "OpenPiScheduler"
        assert state["has_phase"] is True
        assert state["prompts"] == ["pour tea", "observe and pour tea"]
        assert state["prompt"] == "pour tea"
        assert state["latency_step"] == 4
        assert state["single_step"] is True  # always starts paused
        assert state["digit_mode"] == "phase"
        for name in ("homing", "press_digit", "toggle_digit_mode", "step"):
            assert name in state["actions"]

        # actions drive the same methods as the keyboard
        assert c.call({"cmd": "action", "name": "set_prompt",
                       "args": {"index": 1}})["status"] == "ok"
        assert c.call({"cmd": "action", "name": "adjust_latency",
                       "args": {"delta": -1}})["status"] == "ok"
        assert c.call({"cmd": "action", "name": "set_phase",
                       "args": {"phase": 3}})["status"] == "ok"

        state = c.call({"cmd": "status"})["state"]
        assert state["prompt"] == "observe and pour tea"
        assert state["latency_step"] == 3
        assert state["phase"] == 3  # UI reads the scalar directly
        assert scheduler._phase == 3.0

        # press_digit follows the scheduler-side digit mode (terminal parity)
        assert c.call({"cmd": "action", "name": "press_digit",
                       "args": {"digit": 5}})["status"] == "ok"
        assert scheduler._phase == 5.0  # digit_mode=phase
        assert c.call({"cmd": "action", "name": "toggle_digit_mode"})["status"] == "ok"
        assert c.call({"cmd": "action", "name": "press_digit",
                       "args": {"digit": 0}})["status"] == "ok"
        state = c.call({"cmd": "status"})["state"]
        assert state["digit_mode"] == "prompt"
        assert state["prompt"] == "pour tea"  # digit selected prompt 0

        # unknown action → error, connection stays usable
        assert c.call({"cmd": "action", "name": "nope"})["status"] == "error"
        assert c.call({"cmd": "status"})["status"] == "ok"

        # homing = task reset request: forces pause, sets the pending
        # flag (executed at the next iteration start by the loop)
        scheduler._single_step = False
        assert c.call({"cmd": "action", "name": "homing"})["status"] == "ok"
        state = c.call({"cmd": "status"})["state"]
        assert state["homing_pending"] is True
        assert state["single_step"] is True
        assert scheduler._step_event.is_set()  # releases a paused chunk for dropping
        # the loop-side reset (not running here) — exercise it directly
        scheduler._phase = 7.0
        scheduler._phase_locked = True
        scheduler._do_homing()
        assert scheduler._homing_requested is False
        assert scheduler._auto_starting is True
        assert scheduler._phase == 0.0          # back to initial_phase
        assert scheduler._phase_locked is False  # task reset clears the lock

        # Post-homing is one atomic fresh-auto iteration: it requests no
        # master/queue-tail probe, ignores even an accidentally supplied
        # stale master, anchors at measured slave, and starts at action 0.
        obs_req = scheduler.build_obs_request()
        assert "master_state_ts" not in obs_req
        assert "wait_condition" not in obs_req

        scheduler._iter_context_epoch = scheduler._context_epoch
        scheduler._single_step = False
        actions = np.zeros((HORIZON, 29), dtype=np.float32)
        for i in range(HORIZON):
            actions[i, 14:28] = (i + 1) * 0.001
        act_req = scheduler.build_act_request(
            {"actions": actions},
            {
                "slave_state": np.zeros((H + 1, 14), dtype=np.float32),
                "master_state": np.full((1, 14), 100.0, dtype=np.float32),
            },
        )
        np.testing.assert_allclose(act_req["actions"]["arms"][0], 0.001)
        assert len(act_req["actions"]["arms"]) == MOVE
    finally:
        c.close()


def test_control_get_log_local_and_proxied(control_stack):
    c = JsonControlClient(PORT + 2)
    try:
        logging.getLogger("robot_bridge.test").info("control-log-probe")
        resp = c.call({"cmd": "get_log", "target": "scheduler", "lines": 100})
        assert resp["status"] == "ok"
        assert any("control-log-probe" in l for l in resp["lines"])

        # proxied through the scheduler's policy/robot clients
        for target in ("policy", "robot"):
            resp = c.call({"cmd": "get_log", "target": target, "lines": 50})
            assert resp["status"] == "ok", resp
            assert isinstance(resp["lines"], list)

        resp = c.call({"cmd": "get_log", "target": "master"})
        assert resp["status"] == "error"  # no master client on this scheduler
    finally:
        c.close()


def test_lift_head_pose_action_is_independent(control_stack, monkeypatch):
    """The dedicated pose command must not acquire homing/reset semantics."""
    scheduler = control_stack

    class FakeRobotClient:
        def __init__(self):
            self.requests = []

        def call(self, request):
            self.requests.append(request)
            return {
                "status": "ok",
                "applied": {
                    "lift_position_m": request["lift_position_m"],
                    "head_pitch_rad": request["head_pitch_rad"],
                    "head_yaw_rad": request["head_yaw_rad"],
                },
            }

    fake = FakeRobotClient()
    monkeypatch.setattr(scheduler, "_robot_client", fake)
    monkeypatch.setattr(scheduler, "_lift_head_pose", {
        "lift_position_m": 0.78,
        "head_pitch_rad": 0.0,
        "head_yaw_rad": 0.0,
    })
    monkeypatch.setattr(scheduler, "_applied_lift_head_pose", None)
    monkeypatch.setattr(scheduler, "_homing_requested", False)
    monkeypatch.setattr(scheduler, "_single_step", False)
    monkeypatch.setattr(scheduler, "_phase", 4.0)
    context_epoch = scheduler._context_epoch

    c = JsonControlClient(PORT + 2)
    try:
        state = c.call({"cmd": "status"})["state"]
        assert "set_lift_head_pose" in state["actions"]

        resp = c.call({
            "cmd": "action",
            "name": "set_lift_head_pose",
            "args": {
                "lift_position_m": 0.81,
                "head_pitch_rad": -0.2,
                "head_yaw_rad": 0.1,
            },
        })
        assert resp["status"] == "ok"
        assert fake.requests == [{
            "cmd": "set_lift_head_pose",
            "lift_position_m": 0.81,
            "head_pitch_rad": -0.2,
            "head_yaw_rad": 0.1,
        }]

        state = c.call({"cmd": "status"})["state"]
        assert state["applied_lift_head_pose"]["lift_position_m"] == 0.81
        assert scheduler._homing_requested is False
        assert scheduler._single_step is False
        assert scheduler._phase == 4.0
        assert scheduler._context_epoch == context_epoch

        resp = c.call({
            "cmd": "action",
            "name": "set_lift_head_pose",
            "args": {
                "lift_position_m": "not-a-number",
                "head_pitch_rad": 0,
                "head_yaw_rad": 0,
            },
        })
        assert resp["status"] == "error"
        assert len(fake.requests) == 1
    finally:
        c.close()


def test_control_serves_operator_page(control_stack):
    with urllib.request.urlopen(f"http://127.0.0.1:{PORT + 2}/", timeout=5) as r:
        body = r.read().decode()
        assert r.headers["Content-Type"].startswith("text/html")
    assert "robot-bridge 控制台" in body
    assert 'id="lift-position"' in body
    assert 'id="head-pitch"' in body
    assert 'id="head-yaw"' in body
    assert "set_lift_head_pose" in body

    with pytest.raises(urllib.error.HTTPError) as exc_info:
        urllib.request.urlopen(f"http://127.0.0.1:{PORT + 2}/nope", timeout=5)
    assert exc_info.value.code == 404


def test_robot_server_get_log_cmd(control_stack):
    """get_log over the msgpack transport (robot/policy servers)."""
    from robot_bridge.transport import WebSocketClient
    client = WebSocketClient(url=f"ws://127.0.0.1:{PORT}")
    try:
        resp = client.call({"cmd": "get_log", "lines": 10})
        assert resp["status"] == "ok"
        assert isinstance(resp["lines"], list) and len(resp["lines"]) <= 10
    finally:
        client.close()
