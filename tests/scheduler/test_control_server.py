"""Tests for the scheduler control plane (JSON WebSocket + web page)
and the get_log ring buffer.

Reuses the offline-controller e2e harness: a real scheduler instance
(no run loop needed — the control server only touches get_status /
control_actions / log_clients) with real policy/robot servers behind
it, exercised through a plain JSON WebSocket client exactly like the
browser page.
"""

import base64
import json
import logging
import threading
import time
import urllib.request
from pathlib import Path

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
        meta["phase"] = {
            **meta["phase"],
            "labels_by_prompt": {
                "pour tea": {"0": "empty", "1": "grasped"},
                "observe and pour tea": {
                    "0": "empty",
                    "1": "grasped",
                    "2": "poured",
                    "3": "returned",
                },
            },
        }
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
        assert state["phase_labels"] == {"0": "empty", "1": "grasped"}
        for name in ("homing", "press_digit", "toggle_digit_mode", "step"):
            assert name in state["actions"]

        # actions drive the same methods as the keyboard
        scheduler._phase = 4.0
        assert c.call({"cmd": "action", "name": "set_prompt",
                       "args": {"index": 1}})["status"] == "ok"
        assert scheduler._phase == 0.0  # a new prompt starts a new phase sequence
        assert c.call({"cmd": "action", "name": "adjust_latency",
                       "args": {"delta": -1}})["status"] == "ok"
        assert c.call({"cmd": "action", "name": "set_phase",
                       "args": {"phase": 3}})["status"] == "ok"

        state = c.call({"cmd": "status"})["state"]
        assert state["prompt"] == "observe and pour tea"
        assert state["phase_labels"] == {
            "0": "empty", "1": "grasped", "2": "poured", "3": "returned",
        }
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


def test_control_attention_snapshot_is_json_safe():
    # Exercise the cache/control serialization without opening localhost
    # sockets, so this remains a small unit test as well as part of the e2e.
    scheduler = OpenPiScheduler.__new__(OpenPiScheduler)
    scheduler._attention_lock = threading.Lock()
    scheduler._attention_snapshot = {"available": False, "views": {}, "metadata": {}}
    scheduler._iteration = 7
    scheduler._latest_policy_images = {
        "face_view": np.full((32, 40, 3), 10, dtype=np.uint8),
        "left_wrist_view": np.full((32, 40, 3), 20, dtype=np.uint8),
        "right_wrist_view": np.full((32, 40, 3), 30, dtype=np.uint8),
    }
    scheduler._attention_video_lock = threading.Lock()
    scheduler._attention_video_recording = False
    scheduler._attention_video_queue = None
    scheduler._capture_attention_snapshot({
        "action_attention_heatmaps": {
            "base_0_rgb": np.linspace(0, 1, 256, dtype=np.float32).reshape(16, 16),
            "left_wrist_0_rgb": np.ones((16, 16), dtype=np.float32),
            "right_wrist_0_rgb": np.zeros((16, 16), dtype=np.float32),
        },
        "action_attention_metadata": {"layer": 12, "head": 3},
    })

    resp = ControlServer(scheduler)._handle({"cmd": "get_attention"})
    assert resp["status"] == "ok"
    attention = resp["attention"]
    assert attention["available"] is True
    assert attention["iteration"] == 7
    assert attention["metadata"] == {"layer": 12, "head": 3}
    assert set(attention["views"]) == {
        "face_view", "left_wrist_view", "right_wrist_view",
    }
    assert len(attention["views"]["face_view"]["heatmap"]) == 16
    encoded = attention["views"]["face_view"]["visualization_jpeg_base64"]
    assert encoded
    cv2 = pytest.importorskip("cv2")
    panel = cv2.imdecode(
        np.frombuffer(base64.b64decode(encoded), dtype=np.uint8),
        cv2.IMREAD_COLOR,
    )
    assert panel.shape[:2] == (32, 40)  # overlay only; camera label is embedded
    # Prove that no numpy value leaks into the plain-JSON control plane.
    json.loads(json.dumps(resp))


def test_attention_video_has_one_frame_per_chunk_at_5fps(tmp_path):
    scheduler = OpenPiScheduler.__new__(OpenPiScheduler)
    scheduler._attention_lock = threading.Lock()
    scheduler._attention_snapshot = {"available": False, "views": {}, "metadata": {}}
    scheduler._attention_video_dir = tmp_path
    scheduler._attention_video_lock = threading.Lock()
    scheduler._attention_video_recording = False
    scheduler._attention_video_queue = None
    scheduler._attention_video_thread = None
    scheduler._attention_video_path = None
    scheduler._attention_video_last_path = None
    scheduler._attention_video_frames = 0
    scheduler._attention_video_error = None
    scheduler._attention_video_metadata = None
    scheduler._iteration = 0
    scheduler._prompt = "initial prompt"
    scheduler._policy_meta = {
        "policy_dir": "/checkpoints/cook_noodles/29999",
        "attention_maps": {"enabled": True, "layer": 12, "head": 3},
    }
    scheduler._latest_policy_images = {
        "face_view": np.full((64, 160, 3), 10, dtype=np.uint8),
        "left_wrist_view": np.full((64, 160, 3), 20, dtype=np.uint8),
        "right_wrist_view": np.full((64, 160, 3), 30, dtype=np.uint8),
    }

    scheduler._start_attention_video_recording()
    heatmaps = {
        "base_0_rgb": np.linspace(0, 1, 256, dtype=np.float32).reshape(16, 16),
        "left_wrist_0_rgb": np.ones((16, 16), dtype=np.float32),
        "right_wrist_0_rgb": np.zeros((16, 16), dtype=np.float32),
    }
    chunk_prompts = ["alpha", "beta task", "gamma task"]
    chunk_count = len(chunk_prompts)
    for iteration, prompt in enumerate(chunk_prompts):
        scheduler._iteration = iteration
        scheduler._prompt = prompt
        scheduler._latest_policy_prompt = prompt
        scheduler._capture_attention_snapshot({
            "action_attention_heatmaps": heatmaps,
            "action_attention_metadata": {"layer": 12, "head": 3},
        })
    scheduler._stop_attention_video_recording(reason="test")

    video_path = Path(scheduler._attention_video_last_path)
    assert video_path.is_file()
    cv2 = pytest.importorskip("cv2")
    capture = cv2.VideoCapture(str(video_path))
    assert capture.isOpened()
    assert int(capture.get(cv2.CAP_PROP_FRAME_COUNT)) == chunk_count
    assert capture.get(cv2.CAP_PROP_FPS) == pytest.approx(5.0)
    assert int(capture.get(cv2.CAP_PROP_FRAME_WIDTH)) == 3 * 160
    # The saved frame has a prompt title bar above the camera mosaic.
    assert int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT)) > 64
    decoded_frames = []
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        decoded_frames.append(frame)
    capture.release()
    assert len(decoded_frames) == chunk_count
    header_height = decoded_frames[0].shape[0] - 64
    assert np.mean(decoded_frames[0][:header_height]) < np.mean(decoded_frames[0][-20:])
    # Camera pixels are unchanged; differing title bars prove that each queued
    # chunk carries the prompt sent with that inference request.
    header_delta = np.mean(np.abs(
        decoded_frames[0][:header_height].astype(np.int16)
        - decoded_frames[-1][:header_height].astype(np.int16)
    ))
    assert header_delta > 0.1

    metadata = json.loads(video_path.with_suffix(".json").read_text(encoding="utf-8"))
    assert metadata["frames"] == chunk_count
    assert metadata["fps"] == 5.0
    assert metadata["frame_semantics"] == "one_frame_per_policy_chunk_no_repeats"
    assert metadata["prompt_at_start"] == "initial prompt"
    assert metadata["video_prompt_semantics"] == "selected_prompt_per_policy_chunk"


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
    assert 'id="pose-lift"' in body
    assert 'id="pose-pitch"' in body
    assert 'id="pose-yaw"' in body
    assert "set_robot_pose" in body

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
