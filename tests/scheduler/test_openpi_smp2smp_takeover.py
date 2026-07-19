"""Tests for the smp2smp takeover scheduler (mode machine on top of
the phase/prompt pipeline).

The robot is the offline controller (real queue semantics), the policy
is the echo FakePhaseBackend, and the master server is a mock robot
server — good enough for construction and the idle/autonomous paths
(teleop needs real master hardware).
"""

import threading
import time

import numpy as np
import pytest

from robot_bridge.policy.server import create_policy_server
from robot_bridge.robot.controllers.mock import MockRobotController
from robot_bridge.robot.controllers.x2robot_offline import X2RobotOfflineController
from robot_bridge.robot.server import create_robot_server
from robot_bridge.scheduler.openpi_smp2smp_takeover import OpenPiSmp2SmpTakeoverScheduler
from robot_bridge.transport import WebSocketClient

from tests.scheduler.test_openpi_smp2smp import (  # noqa: F401
    FakePhaseBackend, dataset_dir, H, F, MOVE, LATENCY, SOURCE_FPS,
)

PORT = 18820


@pytest.fixture()
def stack(dataset_dir, tmp_path):
    controller = X2RobotOfflineController({
        "dataset_dir": str(dataset_dir),
        "output_dir": str(tmp_path),
    })
    robot_server = create_robot_server(controller, host="127.0.0.1", port=PORT)
    backend = FakePhaseBackend()
    policy_server = create_policy_server(backend, host="127.0.0.1", port=PORT + 1)
    master_server = create_robot_server(
        MockRobotController({}), host="127.0.0.1", port=PORT + 2
    )
    for srv in (robot_server, policy_server, master_server):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.5)

    cfg_client = WebSocketClient(url=f"ws://127.0.0.1:{PORT}")
    assert cfg_client.call({"cmd": "configure", "master_source": "last_infer"})["status"] == "ok"
    cfg_client.close()

    scheduler = OpenPiSmp2SmpTakeoverScheduler(
        policy_url=f"ws://127.0.0.1:{PORT + 1}",
        robot_url=f"ws://127.0.0.1:{PORT}",
        master_url=f"ws://127.0.0.1:{PORT + 2}",
        latency_step=LATENCY,
        move_steps=MOVE,
        control_hz=SOURCE_FPS,
        debug_iterations=3,
    )
    yield scheduler, backend

    robot_server.shutdown()
    policy_server.shutdown()
    master_server.shutdown()


def test_mode_state_and_actions(stack):
    scheduler, _ = stack
    assert scheduler._mode == "idle"

    status = scheduler.get_status()
    assert status["mode"] == "idle"
    assert status["modes"] == ["idle", "teleop", "autonomous"]
    assert "set_mode" in status["actions"]
    assert "press_digit" in status["actions"]  # phase digits coexist with modes

    # pending switch away from autonomous invalidates in-flight chunks
    scheduler._set_pending("teleop")
    assert scheduler._pending_mode == "teleop"
    assert scheduler._chunk_invalidated() is True
    assert scheduler._step_event.is_set()  # gate released for the drop

    scheduler._pending_mode = "autonomous"
    assert scheduler._chunk_invalidated() is False
    scheduler._pending_mode = None


def test_gripper_map_action_and_relay(stack):
    """UI sets slave = a × master + b; the teleop relay applies it to
    the raw 0-1 button travel pushed by the master."""
    scheduler, _ = stack
    status = scheduler.get_status()
    assert status["gripper_map"] == {"scale": 4.5, "offset": 0.0}
    assert "set_gripper_map" in status["actions"]

    scheduler.control_actions()["set_gripper_map"]({"scale": 2.0, "offset": 0.5})
    assert scheduler.get_status()["gripper_map"] == {"scale": 2.0, "offset": 0.5}

    sent = []
    scheduler._slave_udp_client = type(
        "CaptureUDP", (), {
            "send": lambda self, host, port, msg: sent.append(msg),
            "close": lambda self: None,
        },
    )()
    action = [float(i) for i in range(14)]
    action[6], action[13] = 1.0, 0.5  # raw button travel

    def packet():
        return {"cmd": "state", "seq": 0, "ts": 1.0, "action": list(action)}

    scheduler._on_master_state(packet(), ("127.0.0.1", 0))
    assert not sent  # idle: relay off

    scheduler._mode = "teleop"
    scheduler._on_master_state(packet(), ("127.0.0.1", 0))
    out = sent[0]["action"]
    assert out[6] == pytest.approx(2.0 * 1.0 + 0.5)
    assert out[13] == pytest.approx(2.0 * 0.5 + 0.5)
    assert out[:6] == action[:6]      # poses untouched
    assert out[7:13] == action[7:13]


def test_enter_autonomous_keeps_phase_and_runs(stack):
    scheduler, _ = stack
    # operator (or a previous autonomous stretch) set phase 3
    scheduler._set_phase(3)
    scheduler._single_step = True  # e.g. leftover from a paused stretch

    scheduler._transition_to("autonomous")

    assert scheduler._mode == "autonomous"
    assert scheduler._single_step is False  # switching = go signal
    assert scheduler._auto_starting is True    # pipeline resync
    assert scheduler._phase == 3.0          # phase kept (plain member)


def test_enter_autonomous_keeps_phase_lock(stack):
    scheduler, _ = stack
    scheduler._set_phase(4)
    scheduler._toggle_phase_lock()

    scheduler._transition_to("autonomous")

    assert scheduler._phase_locked is True  # lock survives the switch
    assert scheduler._phase == 4.0
    # locked: an executed chunk does not advance the phase
    scheduler._iter_latency = LATENCY
    scheduler._iter_context_epoch = scheduler._context_epoch
    policy_result = {"actions": np.full((20, 29), 9.0, dtype=np.float32)}
    robot_obs = {"master_state": np.zeros((H + 1 + 3, 14), dtype=np.float32)}
    assert scheduler.build_act_request(policy_result, robot_obs) is not None
    assert scheduler._phase == 4.0


def test_mid_inference_phase_override_drops_chunk(stack):
    """An override landing while a chunk is being inferred invalidates
    that chunk: it is dropped and it never advances the phase."""
    scheduler, _ = stack
    scheduler._transition_to("autonomous")
    scheduler._iter_latency = LATENCY
    scheduler._iter_context_epoch = scheduler._context_epoch  # obs snapshot

    policy_result = {"actions": np.full((20, 29), 2.0, dtype=np.float32)}
    robot_obs = {"master_state": np.zeros((H + 1 + 3, 14), dtype=np.float32)}

    # no override: chunk executes, phase advances to the prediction
    req = scheduler.build_act_request(policy_result, robot_obs)
    assert req is not None
    assert scheduler._phase == 2.0

    # override mid-inference: chunk dropped, manual phase intact
    scheduler._iter_context_epoch = scheduler._context_epoch
    scheduler._set_phase(5)
    req = scheduler.build_act_request(policy_result, robot_obs)
    assert req is None
    assert scheduler._phase == 5.0  # not clobbered by the stale chunk


def test_takeover_autonomous_loop_e2e(stack):
    """idle → autonomous via the pending flag; the mode machine drives
    run_iteration for debug_iterations cycles."""
    scheduler, backend = stack

    t = threading.Thread(target=scheduler.run, daemon=True)
    t.start()
    time.sleep(0.3)
    assert scheduler._mode == "idle"
    assert not backend.received  # idle: no policy calls

    scheduler._set_pending("autonomous")
    t.join(timeout=30)
    assert not t.is_alive()

    # ran exactly debug_iterations policy cycles, phase pipeline intact
    assert len(backend.received) == 3
    assert backend.received[0].shape == (H + 1 + F, 32)
    np.testing.assert_allclose(backend.received[0][:, 28], 0.0, atol=1e-6)
