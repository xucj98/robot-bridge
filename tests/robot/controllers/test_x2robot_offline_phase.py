"""Integration tests for the phase-aware offline evaluation stack.

Builds a synthetic 30fps dataset (20fps training rate), serves it via
the real robot server + x2robot_offline controller, serves a fake
phase-aware policy via the real policy server, and drives the
OpenPiOfflineScheduler through the source/mode combinations,
asserting on the states the policy actually receives.
"""

import json
import threading
import time

import numpy as np
import pytest

from robot_bridge.policy.backends.base import PolicyBackend
from robot_bridge.policy.server import create_policy_server
from robot_bridge.robot.controllers.x2robot_offline import (
    X2RobotOfflineController,
    source_indices_for_target_frames,
)
from robot_bridge.robot.server import create_robot_server
from robot_bridge.scheduler.openpi_offline import OpenPiOfflineScheduler

SOURCE_FPS = 30.0
TARGET_FPS = 20.0
N_SOURCE = 90          # → 60 target frames
PHASE_SWITCH_SRC = 45  # phase 0→1 at source frame 45

H, F, STEP = 3, 3, 1
HORIZON, MOVE = 20, 15

KEY_STATE = {
    "phase_dim_index": 28,
    "base_sm2sm_dim": 28,
    "annotation_relative_path": "anno/subtask_human.json",
    "prompt_relative_path": "anno/prompt.txt",
    "ordered_key_frame_specs": [["0", 0], ["1", 0]],
    "phase_labels": {"0": "a", "1": "b"},
}

EPISODE_PROMPT = "pour tea with the right arm"
TRAINING_PROMPTS = ["metadata fallback prompt", EPISODE_PROMPT]


def _gt_master_value(src_idx):
    return 0.1 * src_idx


@pytest.fixture(scope="module")
def dataset_dir(tmp_path_factory):
    cv2 = pytest.importorskip("cv2")
    root = tmp_path_factory.mktemp("offline_ds")
    ep = root / "ep_0001"
    (ep / "anno").mkdir(parents=True)

    frames = []
    for i in range(N_SOURCE):
        v = float(_gt_master_value(i))
        s = v + 1000.0  # slave distinguishable from master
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
    (ep / "anno" / "subtask_human.json").write_text(
        json.dumps({"0": [0], "1": [PHASE_SWITCH_SRC]})
    )
    (ep / "anno" / "prompt.txt").write_text(EPISODE_PROMPT + "\n")

    for name in ["left", "face", "right"]:
        w = cv2.VideoWriter(
            str(ep / f"{name}Img.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
            SOURCE_FPS, (64, 64),
        )
        for i in range(N_SOURCE):
            w.write(np.full((64, 64, 3), i % 255, dtype=np.uint8))
        w.release()
    return root


# Per-camera training resolutions [H, W] — face deliberately non-square
# to verify the per-camera stretch from metadata overrides the config
# image_format size.
IMAGE_RESOLUTIONS = {
    "face_view": [24, 48],
    "left_wrist_view": [24, 32],
    "right_wrist_view": [24, 32],
}


class FakePhaseBackend(PolicyBackend):
    """Echo-style policy: master pred = current master + 0.001*(j+1),
    phase pred = current phase.  Records every state it receives."""

    def __init__(self):
        self.received = []
        self.received_image_shapes = []
        self.received_prompts = []

    def get_metadata(self):
        return {
            "mode": "sm2sm",
            "state_history_size": H, "state_future_size": F, "state_step": STEP,
            "slave_state_dim": 14, "action_dim": 29,
            "action_horizon": HORIZON, "model_action_dim": 32,
            "policy_hz": TARGET_FPS,
            "image_resolutions": IMAGE_RESOLUTIONS,
            "prompts": TRAINING_PROMPTS,
            "key_state": KEY_STATE,
        }

    def infer(self, obs):
        state = np.asarray(obs["state"], dtype=np.float32)
        self.received.append(state.copy())
        self.received_image_shapes.append(
            {k: np.asarray(v).shape for k, v in obs["images"].items()}
        )
        self.received_prompts.append(obs.get("prompt"))
        cur = state[H]  # current frame row
        actions = np.zeros((HORIZON, 29), dtype=np.float32)
        for j in range(HORIZON):
            actions[j, :14] = cur[:14]
            actions[j, 14:28] = cur[14:28] + 0.001 * (j + 1)
            actions[j, 28] = cur[28]
        return {"actions": actions}


class FakePlainSm2SmBackend(FakePhaseBackend):
    """sm2sm model without phase: no key_state/prompts, 28-dim actions."""

    def get_metadata(self):
        meta = super().get_metadata()
        del meta["key_state"]
        del meta["prompts"]
        meta["action_dim"] = 28
        return meta

    def infer(self, obs):
        result = super().infer(obs)
        return {"actions": result["actions"][:, :28]}


SHARED_MEMORY_BASE = {
    "schema_version": 1,
    "encoding": "shared_memory",
    "field": {
        "name": "drawer_target",
        "initial_value": "observe",
        "labels": ["observe", "item_1", "item_2", "item_3"],
    },
    "dense_layout": {"robot_dim": 28, "memory_dim": [28, 31], "availability_mask_dim": 31},
}


class FakeFullMemoryBackend(FakePlainSm2SmBackend):
    def get_metadata(self):
        meta = super().get_metadata()
        meta["action_dim"] = 31
        meta["memory"] = {**SHARED_MEMORY_BASE, "representation": "full_state"}
        return meta

    def infer(self, obs):
        result = super().infer(obs)
        actions = np.zeros((HORIZON, 31), dtype=np.float32)
        actions[:, :28] = result["actions"]
        actions[:, 28] = 1.0
        return {"actions": actions}


class FakeSerialMemoryBackend(FakePlainSm2SmBackend):
    def __init__(self):
        super().__init__()
        self.received_memory = []

    def get_metadata(self):
        meta = super().get_metadata()
        meta["memory"] = {**SHARED_MEMORY_BASE, "representation": "state_token_serial_soft"}
        return meta

    def infer(self, obs):
        memory = np.asarray(obs["key_state_input_ids"], dtype=np.int32)
        self.received_memory.append(memory.copy())
        result = super().infer(obs)
        return {**result, "key_state_prediction": np.asarray([1], dtype=np.int32)}


_PORT = [18700]


def _run_case(dataset_dir, out_dir, master_source, phase_source,
              latency_step=0, backend_cls=FakePhaseBackend):
    port = _PORT[0]
    _PORT[0] += 2

    controller = X2RobotOfflineController({
        "dataset_dir": str(dataset_dir),
        "output_dir": str(out_dir),
    })
    robot_server = create_robot_server(controller, host="127.0.0.1", port=port)
    backend = backend_cls()
    policy_server = create_policy_server(backend, host="127.0.0.1", port=port + 1)

    for srv in (robot_server, policy_server):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.5)

    try:
        scheduler = OpenPiOfflineScheduler(
            policy_url=f"ws://127.0.0.1:{port + 1}",
            robot_url=f"ws://127.0.0.1:{port}",
            master_source=master_source,
            phase_source=phase_source,
            move_steps=MOVE,
            latency_step=latency_step,
            image_format={"size": [32, 32], "encoding": "jpeg", "quality": 90},
        )
        scheduler.run()
    finally:
        robot_server.shutdown()
        policy_server.shutdown()

    metrics = json.loads((out_dir / "metrics.json").read_text())
    return backend, metrics


@pytest.fixture(scope="module")
def gt_timelines():
    timeline = source_indices_for_target_frames(N_SOURCE, SOURCE_FPS, TARGET_FPS)
    gt_master = np.array([_gt_master_value(timeline[i]) for i in range(len(timeline))])
    gt_phase = (timeline >= PHASE_SWITCH_SRC).astype(np.float32)
    return gt_master, gt_phase


def test_latency0_dataset(dataset_dir, gt_timelines, tmp_path):
    """dataset source: GT history/current; latency 0: future padded + masked."""
    gt_master_t, gt_phase_t = gt_timelines
    n_target = len(gt_master_t)

    backend, metrics = _run_case(dataset_dir, tmp_path, "dataset", "dataset")
    assert backend.received[0].shape == (H + 1 + F, 32)

    # Metadata image_resolutions override the config size [32, 32]:
    # each camera arrives stretched to its training resolution.
    for name, (h, w) in IMAGE_RESOLUTIONS.items():
        assert backend.received_image_shapes[0][name] == (h, w, 3)

    # The episode's own prompt file wins over the metadata prompt list.
    assert backend.received_prompts[0] == EPISODE_PROMPT

    for k, st in enumerate(backend.received):
        cur = MOVE * k
        idxs = np.clip(np.arange(cur - H, cur + 1), 0, n_target - 1)
        # history + current: GT master
        np.testing.assert_allclose(st[: H + 1, 14], gt_master_t[idxs], atol=1e-4)
        # phase: one scalar per window = current frame's GT phase
        np.testing.assert_allclose(st[:, 28], gt_phase_t[min(cur, n_target - 1)], atol=1e-6)
        # sync: future unknown → padded with current + masked
        np.testing.assert_allclose(st[H + 1:, 14], st[H, 14], atol=1e-6)
        assert (st[H + 1:, 31] == 1.0).all()
        assert (st[: H + 1, 31] == 0.0).all()
        np.testing.assert_allclose(st[: H + 1, 0], gt_master_t[idxs] + 1000.0, atol=1e-4)
    assert "phase_accuracy" in metrics["aggregate"]
    assert metrics["aggregate"]["phase_accuracy"] > 0.9


def test_latency4_dataset(dataset_dir, gt_timelines, tmp_path):
    """latency 4 + dataset: known future frames are idealized to GT, unmasked."""
    gt_master_t, gt_phase_t = gt_timelines
    n_target = len(gt_master_t)

    backend, _ = _run_case(
        dataset_dir, tmp_path, "dataset", "dataset", latency_step=4
    )
    # iter1: 11 of 15 actions drained (4 remain), current=11;
    # future = min(latency=4, F=3) = 3 frames of GT, no padding → no mask
    st = backend.received[1]
    idxs = np.clip(np.arange(11 - H, 11 + F + 1), 0, n_target - 1)
    np.testing.assert_allclose(st[:, 14], gt_master_t[idxs], atol=1e-4)
    # phase: single scalar = current frame's GT phase
    np.testing.assert_allclose(st[:, 28], gt_phase_t[11], atol=1e-6)
    assert (st[:, 31] == 0.0).all()


def test_latency0_last_infer(dataset_dir, tmp_path):
    """last_infer source, latency 0: context from previous predictions, future masked."""
    backend, metrics = _run_case(dataset_dir, tmp_path, "last_infer", "last_infer")
    states = backend.received

    for k, st in enumerate(states):
        np.testing.assert_allclose(st[H + 1:, 14], st[H, 14], atol=1e-6)
        assert (st[H + 1:, 31] == 1.0).all()
        assert (st[: H + 1, 31] == 0.0).all()
        if k == 0:
            np.testing.assert_allclose(st[H, 14], 0.0, atol=1e-4)  # GT master seed
            assert st[H, 28] == 0.0  # phase seeded to 0
        else:
            # current master = last executed prediction of the previous chunk
            expected = states[k - 1][H, 14] + 0.001 * MOVE
            np.testing.assert_allclose(st[H, 14], expected, atol=1e-4)
            assert st[H, 28] == 0.0  # echo policy never leaves phase 0

    # predicted phase stays 0 while GT flips → accuracy ≈ phase-0 fraction
    assert 0.4 < metrics["aggregate"]["phase_accuracy"] < 0.8


def test_no_phase_sm2sm(dataset_dir, gt_timelines, tmp_path):
    """Plain sm2sm checkpoint (no key_state): phase column stays 0 (= pad),
    no phase_ts requested, no phase metrics."""
    gt_master_t, _ = gt_timelines
    n_target = len(gt_master_t)

    backend, metrics = _run_case(
        dataset_dir, tmp_path, "dataset", "dataset",
        backend_cls=FakePlainSm2SmBackend,
    )
    for k, st in enumerate(backend.received):
        cur = MOVE * k
        idxs = np.clip(np.arange(cur - H, cur + 1), 0, n_target - 1)
        np.testing.assert_allclose(st[: H + 1, 14], gt_master_t[idxs], atol=1e-4)
        assert (st[:, 28] == 0.0).all()  # phase column untouched = padding
        assert (st[H + 1:, 31] == 1.0).all()
    # No key_state → no prompt file read, no metadata prompts → ""
    assert backend.received_prompts[0] == ""
    assert "robot_mae" in metrics["aggregate"]
    assert "phase_accuracy" not in metrics["aggregate"]
    assert "phase_mae" not in metrics["aggregate"]


def test_latency4_last_infer(dataset_dir, tmp_path):
    """latency 4: future master comes from the pending action queue."""
    backend, _ = _run_case(
        dataset_dir, tmp_path, "last_infer", "last_infer", latency_step=4
    )
    states = backend.received

    # iter1: 11 of 15 actions drained (4 remain), current=11
    # executed rows of iter0's prediction: j=4..14; queue: j=15..18
    cur0 = states[0][H, 14]
    st = states[1]
    assert (st[:, 31] == 0.0).all()  # future fully served from queue → no mask
    np.testing.assert_allclose(st[H, 14], cur0 + 0.001 * 15, atol=1e-4)
    np.testing.assert_allclose(st[H + 1, 14], cur0 + 0.001 * 16, atol=1e-4)
    np.testing.assert_allclose(st[H + 3, 14], cur0 + 0.001 * 18, atol=1e-4)


def test_full_shared_memory_is_scheduler_owned(dataset_dir, tmp_path):
    backend, _ = _run_case(
        dataset_dir, tmp_path, "dataset", "dataset",
        backend_cls=FakeFullMemoryBackend,
    )
    assert len(backend.received) > 1
    np.testing.assert_array_equal(backend.received[0][:, 28:31], 0.0)
    np.testing.assert_array_equal(
        backend.received[1][:, 28:31],
        np.broadcast_to(np.asarray([1.0, 0.0, 0.0]), (H + 1 + F, 3)),
    )


def test_serial_shared_memory_uses_infer_dictionary(dataset_dir, tmp_path):
    backend, _ = _run_case(
        dataset_dir, tmp_path, "dataset", "dataset",
        backend_cls=FakeSerialMemoryBackend,
    )
    assert len(backend.received_memory) > 1
    np.testing.assert_array_equal(backend.received_memory[0], [0])
    for memory in backend.received_memory[1:]:
        np.testing.assert_array_equal(memory, [1])
