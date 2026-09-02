"""Tests for the real-robot smp2smp scheduler.

The phase is a single scalar (one phase per sample window, matching
the openpi training pipeline) with a lock and an override epoch for
invalidating chunks inferred from a stale phase.

The e2e test uses the x2robot_offline controller as a stand-in robot
(it implements the same action-queue/wait_condition semantics as
x1pro), configured with master_source=last_infer so master history
comes from executed predictions — as on the real robot.
"""

import json
import threading
import time

import numpy as np
import pytest

from robot_bridge.policy.backends.base import PolicyBackend
from robot_bridge.policy.server import create_policy_server
from robot_bridge.robot.controllers.x2robot_offline import X2RobotOfflineController
from robot_bridge.robot.server import create_robot_server
from robot_bridge.scheduler.openpi import OpenPiScheduler
from robot_bridge.transport import WebSocketClient

# ----------------------------------------------------------------------
# E2E with offline controller as stand-in robot
# ----------------------------------------------------------------------

SOURCE_FPS = 20.0  # == policy_hz → no fps mapping, no configure needed
N_SOURCE = 90
H, F, STEP = 3, 3, 1
HORIZON, MOVE, LATENCY = 20, 15, 4

KEY_STATE = {
    "phase_dim_index": 28,
    "base_sm2sm_dim": 28,
    "annotation_relative_path": "anno/subtask_human.json",
    "ordered_key_frame_specs": [["0", 0]],
    "phase_labels": {"0": "a", "1": "b"},
}

TRAINING_PROMPTS = ["pour tea", "observe and pour tea"]


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory):
    cv2 = pytest.importorskip("cv2")
    root = tmp_path_factory.mktemp("smp2smp_ds")
    ep = root / "ep_0001"
    ep.mkdir(parents=True)

    frames = []
    for i in range(N_SOURCE):
        v = 0.1 * i
        s = v + 1000.0
        frames.append({
            "follow_left_position": [s, s, s], "follow_left_rotation": [0, 0, 0],
            "follow_left_gripper": s,
            "follow_right_position": [s, s, s], "follow_right_rotation": [0, 0, 0],
            "follow_right_gripper": s,
            "master_left_position": [v, v, v], "master_left_rotation": [0, 0, 0],
            "master_left_gripper": v,
            "master_right_position": [v, v, v], "master_right_rotation": [0, 0, 0],
            "master_right_gripper": v,
        })
    (ep / "ep_0001.json").write_text(
        json.dumps({"fps": SOURCE_FPS, "total": N_SOURCE, "data": frames})
    )
    for name in ["left", "face", "right"]:
        w = cv2.VideoWriter(
            str(ep / f"{name}Img.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
            SOURCE_FPS, (64, 64),
        )
        for i in range(N_SOURCE):
            w.write(np.full((64, 64, 3), i % 255, dtype=np.uint8))
        w.release()
    return root


class FakePhaseBackend(PolicyBackend):
    """master pred = current master + 0.001*(j+1);
    phase pred = current phase + 0.1*(j+1).  Records received states."""

    def __init__(self):
        self.received = []
        self.received_prompts = []

    def get_metadata(self):
        return {
            "mode": "sm2sm",
            "state_history_size": H, "state_future_size": F, "state_step": STEP,
            "slave_state_dim": 14, "action_dim": 29,
            "action_horizon": HORIZON, "model_action_dim": 32,
            "policy_hz": SOURCE_FPS,
            "prompts": TRAINING_PROMPTS,
            "key_state": KEY_STATE,
        }

    def infer(self, obs):
        state = np.asarray(obs["state"], dtype=np.float32)
        self.received.append(state.copy())
        self.received_prompts.append(obs.get("prompt"))
        cur = state[H]
        actions = np.zeros((HORIZON, 29), dtype=np.float32)
        for j in range(HORIZON):
            actions[j, :14] = cur[:14]
            actions[j, 14:28] = cur[14:28] + 0.001 * (j + 1)
            actions[j, 28] = cur[28] + 0.1 * (j + 1)
        return {"actions": actions}


class FakePlainSm2SmBackend(FakePhaseBackend):
    """sm2sm model without phase: no key_state, 28-dim actions."""

    def get_metadata(self):
        meta = super().get_metadata()
        del meta["key_state"]
        meta["action_dim"] = 28
        return meta

    def infer(self, obs):
        result = super().infer(obs)
        return {"actions": result["actions"][:, :28]}


MEMORY_FIELD = {
    "name": "drawer_target",
    "initial_value": "observe",
    "labels": ["observe", "left", "middle", "right"],
}


class FakeFullStateMemoryBackend(PolicyBackend):
    """Full-state memory advances one one-hot target per query."""

    def __init__(self):
        self.received = []

    def get_metadata(self):
        return {
            "mode": "sm2sm",
            "state_history_size": H, "state_future_size": F, "state_step": STEP,
            "slave_state_dim": 14, "action_dim": 31,
            "action_horizon": HORIZON, "model_action_dim": 32,
            "policy_hz": SOURCE_FPS,
            "memory": {
                "encoding": "shared_memory",
                "representation": "full_state",
                "field": MEMORY_FIELD,
                "dense_layout": {"robot_dim": 28, "memory_dim": [28, 31]},
            },
        }

    def infer(self, obs):
        state = np.asarray(obs["state"], dtype=np.float32)
        self.received.append(state.copy())
        actions = np.zeros((HORIZON, 31), dtype=np.float32)
        actions[:, :14] = state[H, :14]
        actions[:, 14:28] = state[H, 14:28]
        memory = np.zeros(3, dtype=np.float32)
        memory[len(self.received) - 1] = 1.0
        actions[:, 28:31] = memory
        return {"actions": actions}


class FakeSerialMemoryBackend(PolicyBackend):
    """Serial-soft memory travels outside the continuous state/action."""

    def __init__(self):
        self.received_ids = []

    def get_metadata(self):
        return {
            "mode": "sm2sm",
            "state_history_size": H, "state_future_size": F, "state_step": STEP,
            "slave_state_dim": 14, "action_dim": 28,
            "action_horizon": HORIZON, "model_action_dim": 32,
            "policy_hz": SOURCE_FPS,
            "memory": {
                "encoding": "shared_memory",
                "representation": "state_token_serial_soft",
                "field": MEMORY_FIELD,
            },
        }

    def infer(self, obs):
        memory_ids = np.asarray(obs["key_state_input_ids"], dtype=np.int32)
        self.received_ids.append(memory_ids.copy())
        state = np.asarray(obs["state"], dtype=np.float32)
        actions = np.zeros((HORIZON, 28), dtype=np.float32)
        actions[:, :14] = state[H, :14]
        actions[:, 14:28] = state[H, 14:28]
        return {
            "actions": actions,
            "key_state_prediction": (memory_ids + 1) % len(MEMORY_FIELD["labels"]),
        }


def test_no_phase_e2e(dataset_dir, tmp_path):
    """Plain sm2sm checkpoint: phase column stays 0 (= padding), the
    tracker is unused, master pipeline works as usual."""
    port = 18770
    controller = X2RobotOfflineController({
        "dataset_dir": str(dataset_dir),
        "output_dir": str(tmp_path),
    })
    robot_server = create_robot_server(controller, host="127.0.0.1", port=port)
    backend = FakePlainSm2SmBackend()
    policy_server = create_policy_server(backend, host="127.0.0.1", port=port + 1)
    for srv in (robot_server, policy_server):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.5)

    cfg_client = WebSocketClient(url=f"ws://127.0.0.1:{port}")
    assert cfg_client.call({"cmd": "configure", "master_source": "last_infer"})["status"] == "ok"
    cfg_client.close()

    try:
        scheduler = OpenPiScheduler(
            policy_url=f"ws://127.0.0.1:{port + 1}",
            robot_url=f"ws://127.0.0.1:{port}",
            latency_step=LATENCY,
            move_steps=MOVE,
            control_hz=SOURCE_FPS,
        )
        assert scheduler._has_phase is False
        scheduler._single_step = False
        scheduler.run()
    finally:
        robot_server.shutdown()
        policy_server.shutdown()

    states = backend.received
    assert states[0].shape == (H + 1 + F, 32)
    # phase column untouched (= padding), master chain advances
    for st in states:
        assert (st[:, 28] == 0.0).all()
    cur0_master = states[0][H, 14]
    np.testing.assert_allclose(states[1][H, 14], cur0_master + 0.001 * 11, atol=1e-4)


def test_phase_e2e(dataset_dir, tmp_path):
    port = 18760
    controller = X2RobotOfflineController({
        "dataset_dir": str(dataset_dir),
        "output_dir": str(tmp_path),
    })
    robot_server = create_robot_server(controller, host="127.0.0.1", port=port)
    backend = FakePhaseBackend()
    policy_server = create_policy_server(backend, host="127.0.0.1", port=port + 1)
    for srv in (robot_server, policy_server):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.5)

    # Stand-in for the real robot: master history from executed
    # predictions / pending queue (the scheduler does not configure —
    # on a real robot the queue semantics are native).
    cfg_client = WebSocketClient(url=f"ws://127.0.0.1:{port}")
    resp = cfg_client.call({"cmd": "configure", "master_source": "last_infer"})
    assert resp["status"] == "ok"
    cfg_client.close()

    try:
        scheduler = OpenPiScheduler(
            policy_url=f"ws://127.0.0.1:{port + 1}",
            robot_url=f"ws://127.0.0.1:{port}",
            latency_step=LATENCY,
            move_steps=MOVE,
            control_hz=SOURCE_FPS,  # factor 1, no interpolation
            initial_phase=0.0,
            image_format={"size": [32, 32], "encoding": "jpeg", "quality": 90},
        )
        # The scheduler always starts paused (single-step); release it
        # for the automated run.
        scheduler._single_step = False
        scheduler.run()
    finally:
        robot_server.shutdown()
        policy_server.shutdown()

    states = backend.received
    assert states[0].shape == (H + 1 + F, 32)

    # iter0: nothing enqueued → phase all initial (0)
    np.testing.assert_allclose(states[0][:, 28], 0.0, atol=1e-6)

    # iter0 = fresh autonomous start: training-style drop-master —
    # master := current slave on every row, all rows masked
    np.testing.assert_allclose(states[0][:, 14], states[0][H, 0], atol=1e-6)
    assert (states[0][:, 31] == 1.0).all()

    # Fresh auto has no old chunk executing during inference, so iter0
    # executes actions[0:15] (not actions[latency:latency+15]).  At the
    # next obs 11 steps have executed and 4 remain, hence phase=1.1.
    np.testing.assert_allclose(states[1][:, 28], 1.1, atol=1e-5)

    # master window: controller executed 11 steps (queue drained to 4),
    # current master = 11th executed = cur0 + 0.001*11; future from queue.
    cur0_master = states[0][H, 14]
    np.testing.assert_allclose(states[1][H, 14], cur0_master + 0.001 * 11, atol=1e-4)
    np.testing.assert_allclose(states[1][H + 3, 14], cur0_master + 0.001 * 14, atol=1e-4)
    # future fully served from queue (min(4,3)=3) → no mask
    assert (states[1][:, 31] == 0.0).all()

    # phase/master step alignment: both echo chains advance 15 steps
    # per chunk, so the scalar phase and the current master describe
    # the same policy step
    # (atol: master values sit at ~1e3 since iter0 anchors at the
    # slave pose, so float32 rounding accumulates in the echo chain)
    for st in states[2:4]:
        k_phase = st[H, 28] / 0.1
        k_master = (st[H, 14] - cur0_master) / 0.001
        np.testing.assert_allclose(k_phase, k_master, atol=0.1)

    # Default prompt = first training prompt from metadata.
    assert backend.received_prompts[0] == TRAINING_PROMPTS[0]

    # Digit-mode toggle: p switches 0-9 between phase and prompt input.
    assert scheduler._digit_mode == "phase"
    scheduler._toggle_digit_mode()
    scheduler._on_digit(1)
    assert scheduler._prompt == TRAINING_PROMPTS[1]
    scheduler._on_digit(9)  # out of range → warn, unchanged
    assert scheduler._prompt == TRAINING_PROMPTS[1]
    scheduler._toggle_digit_mode()
    scheduler._on_digit(3)  # back to phase input
    assert scheduler._phase == 3.0
    assert scheduler._prompt == TRAINING_PROMPTS[1]


def test_full_state_memory_e2e_and_homing_reset(dataset_dir, tmp_path):
    """The real scheduler feeds each query's full-state prediction into
    every row of the next query, and homing restores ``observe``."""
    port = 18840
    controller = X2RobotOfflineController({
        "dataset_dir": str(dataset_dir),
        "output_dir": str(tmp_path),
    })
    backend = FakeFullStateMemoryBackend()
    robot_server, policy_server = _serve(port, controller, backend)

    cfg_client = WebSocketClient(url=f"ws://127.0.0.1:{port}")
    assert cfg_client.call({"cmd": "configure", "master_source": "last_infer"})["status"] == "ok"
    cfg_client.close()

    try:
        scheduler = OpenPiScheduler(
            policy_url=f"ws://127.0.0.1:{port + 1}",
            robot_url=f"ws://127.0.0.1:{port}",
            latency_step=LATENCY,
            move_steps=MOVE,
            control_hz=SOURCE_FPS,
            debug_iterations=3,
        )
        scheduler.run()

        assert scheduler._memory_representation == "full_state"
        np.testing.assert_array_equal(backend.received[0][:, 28:31], 0.0)
        np.testing.assert_array_equal(
            backend.received[1][:, 28:31],
            np.tile([1.0, 0.0, 0.0], (H + 1 + F, 1)),
        )
        np.testing.assert_array_equal(
            backend.received[2][:, 28:31],
            np.tile([0.0, 1.0, 0.0], (H + 1 + F, 1)),
        )

        status = scheduler.get_status()
        assert status["memory"] == {
            "name": "drawer_target",
            "value": 3,
            "label": "right",
            "labels": ["observe", "left", "middle", "right"],
            "representation": "full_state",
        }
        assert "set_memory" in status["actions"]

        # Manual UI input uses the same one-hot representation and
        # invalidates a chunk inferred with the old stage.
        scheduler._step_event.clear()
        epoch = scheduler._context_epoch
        scheduler.control_actions()["set_memory"]({"value": 2})
        np.testing.assert_array_equal(scheduler._dense_memory, [0.0, 1.0, 0.0])
        assert scheduler._memory_value() == 2
        assert scheduler._context_epoch == epoch + 1
        assert scheduler._step_event.is_set()
        with pytest.raises(ValueError, match="Invalid memory stage"):
            scheduler._set_memory(4)

        # A homing request invalidates an already-computed chunk.  Its
        # prediction must not overwrite the memory that produced it.
        before_drop = scheduler._dense_memory.copy()
        scheduler._homing_requested = True
        stale_actions = np.zeros((HORIZON, 31), dtype=np.float32)
        stale_actions[:, 28] = 9.0
        robot_obs = {
            "slave_state": np.zeros((H + 1, 14), dtype=np.float32),
            "master_state": np.zeros((H + 1 + F, 14), dtype=np.float32),
        }
        assert scheduler.build_act_request(
            {"actions": stale_actions}, robot_obs
        ) is None
        np.testing.assert_array_equal(scheduler._dense_memory, before_drop)

        scheduler._robot_client = WebSocketClient(url=f"ws://127.0.0.1:{port}")
        scheduler._do_homing()
        scheduler._robot_client.close()
        np.testing.assert_array_equal(scheduler._dense_memory, 0.0)
    finally:
        robot_server.shutdown()
        policy_server.shutdown()


def test_serial_memory_e2e(dataset_dir, tmp_path):
    """The real scheduler round-trips serial-soft token memory through
    the infer dictionary while keeping the continuous state unchanged."""
    port = 18850
    controller = X2RobotOfflineController({
        "dataset_dir": str(dataset_dir),
        "output_dir": str(tmp_path),
    })
    backend = FakeSerialMemoryBackend()
    robot_server, policy_server = _serve(port, controller, backend)

    cfg_client = WebSocketClient(url=f"ws://127.0.0.1:{port}")
    assert cfg_client.call({"cmd": "configure", "master_source": "last_infer"})["status"] == "ok"
    cfg_client.close()

    try:
        scheduler = OpenPiScheduler(
            policy_url=f"ws://127.0.0.1:{port + 1}",
            robot_url=f"ws://127.0.0.1:{port}",
            latency_step=LATENCY,
            move_steps=MOVE,
            control_hz=SOURCE_FPS,
            debug_iterations=3,
        )
        scheduler.run()

        assert scheduler._memory_representation == "state_token_serial_soft"
        assert [ids.tolist() for ids in backend.received_ids] == [[0], [1], [2]]
        np.testing.assert_array_equal(scheduler._memory_ids, [3])
        status = scheduler.get_status()
        assert status["memory"]["value"] == 3
        assert status["memory"]["label"] == "right"
        scheduler._step_event.clear()
        scheduler.control_actions()["set_memory"]({"value": 1})
        np.testing.assert_array_equal(scheduler._memory_ids, [1])
        assert scheduler._step_event.is_set()
        scheduler._robot_client = WebSocketClient(url=f"ws://127.0.0.1:{port}")
        scheduler._do_homing()
        scheduler._robot_client.close()
        np.testing.assert_array_equal(scheduler._memory_ids, [0])
    finally:
        robot_server.shutdown()
        policy_server.shutdown()
# ----------------------------------------------------------------------
# Mode-aware action slicing (project_from_sm2sm)
# ----------------------------------------------------------------------

class FakeProjectedM2MBackend(PolicyBackend):
    """Projected m2m checkpoint: input stays the sm2sm form, but the
    server returns the master half already sliced — (horizon, 14).
    master pred = current master + 0.001*(j+1)."""

    def __init__(self):
        self.received = []

    def get_metadata(self):
        return {
            "mode": "m2m",
            "project_from_sm2sm": True,
            "state_history_size": H, "state_future_size": F, "state_step": STEP,
            "slave_state_dim": 14, "action_dim": 14,
            "action_horizon": HORIZON, "model_action_dim": 32,
            "policy_hz": SOURCE_FPS,
        }

    def infer(self, obs):
        state = np.asarray(obs["state"], dtype=np.float32)
        self.received.append(state.copy())
        cur = state[H]
        actions = np.zeros((HORIZON, 14), dtype=np.float32)
        for j in range(HORIZON):
            actions[j] = cur[14:28] + 0.001 * (j + 1)
        return {"actions": actions}


class FakeNativeS2MBackend(FakeProjectedM2MBackend):
    """Legacy native s2m checkpoint (no projection)."""

    def get_metadata(self):
        meta = super().get_metadata()
        meta["mode"] = "s2m"
        del meta["project_from_sm2sm"]
        return meta


class FakeNativeSm2MBackend(FakeProjectedM2MBackend):
    """Legacy native sm2m checkpoint (e.g. throw_sm2m): input is the
    sm2sm form, output is the master half alone — no projection."""

    def get_metadata(self):
        meta = super().get_metadata()
        meta["mode"] = "sm2m"
        del meta["project_from_sm2sm"]
        return meta


class FakeLyingSm2SmBackend(FakeProjectedM2MBackend):
    """Metadata declares sm2sm/28 but the server returns (horizon, 14)."""

    def get_metadata(self):
        meta = super().get_metadata()
        meta["mode"] = "sm2sm"
        meta["action_dim"] = 28
        del meta["project_from_sm2sm"]
        return meta


def _serve(port, controller, backend):
    robot_server = create_robot_server(controller, host="127.0.0.1", port=port)
    policy_server = create_policy_server(backend, host="127.0.0.1", port=port + 1)
    for srv in (robot_server, policy_server):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.5)
    return robot_server, policy_server


def test_projected_m2m_e2e(dataset_dir, tmp_path):
    """Projected *2m: the scheduler executes the (horizon, 14) return
    directly; the state it sends keeps the full sm2sm form."""
    port = 18780
    controller = X2RobotOfflineController({
        "dataset_dir": str(dataset_dir),
        "output_dir": str(tmp_path),
    })
    backend = FakeProjectedM2MBackend()
    robot_server, policy_server = _serve(port, controller, backend)

    cfg_client = WebSocketClient(url=f"ws://127.0.0.1:{port}")
    assert cfg_client.call({"cmd": "configure", "master_source": "last_infer"})["status"] == "ok"
    cfg_client.close()

    try:
        scheduler = OpenPiScheduler(
            policy_url=f"ws://127.0.0.1:{port + 1}",
            robot_url=f"ws://127.0.0.1:{port}",
            latency_step=LATENCY,
            move_steps=MOVE,
            control_hz=SOURCE_FPS,
        )
        assert scheduler._action_cols == (0, 14)
        scheduler._single_step = False
        scheduler.run()
    finally:
        robot_server.shutdown()
        policy_server.shutdown()

    states = backend.received
    # Input contract unchanged: full sm2sm form, master half populated.
    assert states[0].shape == (H + 1 + F, 32)
    # The executed master chain advances by the predicted deltas —
    # proof the (horizon, 14) return was sliced as [0, 14).
    cur0_master = states[0][H, 14]
    np.testing.assert_allclose(states[1][H, 14], cur0_master + 0.001 * 11, atol=1e-4)


def test_native_sm2m_e2e(dataset_dir, tmp_path):
    """Native sm2m is input-compatible (trained on the sm2sm form) —
    accepted, with the master-half-alone output sliced as [0, 14)."""
    port = 18810
    controller = X2RobotOfflineController({
        "dataset_dir": str(dataset_dir),
        "output_dir": str(tmp_path),
    })
    backend = FakeNativeSm2MBackend()
    robot_server, policy_server = _serve(port, controller, backend)

    cfg_client = WebSocketClient(url=f"ws://127.0.0.1:{port}")
    assert cfg_client.call({"cmd": "configure", "master_source": "last_infer"})["status"] == "ok"
    cfg_client.close()

    try:
        scheduler = OpenPiScheduler(
            policy_url=f"ws://127.0.0.1:{port + 1}",
            robot_url=f"ws://127.0.0.1:{port}",
            latency_step=LATENCY,
            move_steps=MOVE,
            control_hz=SOURCE_FPS,
        )
        assert scheduler._action_cols == (0, 14)
        scheduler._single_step = False
        scheduler.run()
    finally:
        robot_server.shutdown()
        policy_server.shutdown()

    states = backend.received
    assert states[0].shape == (H + 1 + F, 32)
    cur0_master = states[0][H, 14]
    np.testing.assert_allclose(states[1][H, 14], cur0_master + 0.001 * 11, atol=1e-4)


def test_native_single_half_mode_rejected(dataset_dir, tmp_path):
    """A native (non-projected) s2m checkpoint must be refused at
    startup — the scheduler's sm2sm state form is not its layout."""
    port = 18790
    controller = X2RobotOfflineController({
        "dataset_dir": str(dataset_dir),
        "output_dir": str(tmp_path),
    })
    robot_server, policy_server = _serve(port, controller, FakeNativeS2MBackend())
    try:
        with pytest.raises(ValueError, match="project_from_sm2sm"):
            OpenPiScheduler(
                policy_url=f"ws://127.0.0.1:{port + 1}",
                robot_url=f"ws://127.0.0.1:{port}",
                latency_step=LATENCY,
                move_steps=MOVE,
                control_hz=SOURCE_FPS,
            )
    finally:
        robot_server.shutdown()
        policy_server.shutdown()


def test_wire_action_width_mismatch_raises(dataset_dir, tmp_path):
    """Returned action width must match the metadata action_dim; a
    mismatch raises instead of silently slicing garbage."""
    port = 18800
    controller = X2RobotOfflineController({
        "dataset_dir": str(dataset_dir),
        "output_dir": str(tmp_path),
    })
    robot_server, policy_server = _serve(port, controller, FakeLyingSm2SmBackend())
    try:
        scheduler = OpenPiScheduler(
            policy_url=f"ws://127.0.0.1:{port + 1}",
            robot_url=f"ws://127.0.0.1:{port}",
            latency_step=LATENCY,
            move_steps=MOVE,
            control_hz=SOURCE_FPS,
        )
        scheduler._single_step = False
        with pytest.raises(ValueError, match="width 14"):
            scheduler.run_iteration()
    finally:
        robot_server.shutdown()
        policy_server.shutdown()


class FakeS2MNoDropBackend(FakeProjectedM2MBackend):
    """Projected s2m trained WITHOUT drop-master (random_drop_master=0):
    the first autonomous iteration must not set the mask bit — the
    model never saw mask=1 in training."""

    def get_metadata(self):
        meta = super().get_metadata()
        meta["mode"] = "s2m"
        meta["random_drop_master"] = 0.0
        return meta


def test_no_drop_master_training_keeps_mask_zero(dataset_dir, tmp_path):
    port = 18810
    controller = X2RobotOfflineController({
        "dataset_dir": str(dataset_dir),
        "output_dir": str(tmp_path),
    })
    backend = FakeS2MNoDropBackend()
    robot_server, policy_server = _serve(port, controller, backend)

    cfg_client = WebSocketClient(url=f"ws://127.0.0.1:{port}")
    assert cfg_client.call({"cmd": "configure", "master_source": "last_infer"})["status"] == "ok"
    cfg_client.close()

    try:
        scheduler = OpenPiScheduler(
            policy_url=f"ws://127.0.0.1:{port + 1}",
            robot_url=f"ws://127.0.0.1:{port}",
            latency_step=LATENCY,
            move_steps=MOVE,
            control_hz=SOURCE_FPS,
        )
        scheduler._single_step = False
        scheduler.run()
    finally:
        robot_server.shutdown()
        policy_server.shutdown()

    states = backend.received
    # First autonomous iteration: drop-master VALUE form (master :=
    # current slave) but the mask column stays 0 — dm=0 training never
    # saw mask=1.
    np.testing.assert_allclose(states[0][:, 14], states[0][H, 0], atol=1e-6)
    assert (states[0][:, 31] == 0.0).all()
    # Later iterations unchanged (mask 0, real master).
    assert (states[1][:, 31] == 0.0).all()
