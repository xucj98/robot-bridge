"""Drawer schema and supervision alignment, without model/GPU dependencies."""

import json
from unittest.mock import Mock

import numpy as np
import pytest

from robot_bridge.robot.controllers.x2robot_offline import (
    X2RobotOfflineController, _drawer_memory_targets,
)
from robot_bridge.scheduler.openpi_offline import OpenPiOfflineScheduler
from tests.robot.controllers.test_x2robot_offline_phase import dataset_dir, FakePhaseBackend


def memory_spec(dense):
    return {
        "representation": "full_state" if dense else "state_token",
        "initial_ids": [0, 0],
        "fields": [
            {"name": "completed_layers", "labels": ["completed_0", "completed_1", "completed_2", "completed_3"],
             "initial_value": "completed_0"},
            {"name": "drawer_target", "labels": ["observe", "item_1", "item_2", "item_3"],
             "initial_value": "observe", "annotation": {
                 "relative_path": "anno/sort.json", "range_semantics": "half_open",
                 "observe_labels": {"1": "item_1", "2": "item_2", "3": "item_3"},
                 "execution_labels": {"4": "item_1", "5": "item_2", "6": "item_3"}}},
        ],
        "dense_layout": {"mode": "s2m", "robot_action_dim": [0, 14],
                         "memory_dim": [14, 20],
                         "memory_fields": {"completed_layers": [14, 17], "drawer_target": [17, 20]}},
    }


@pytest.mark.parametrize("dense", [True, False])
def test_drawer_replay_schema_feedback_and_outputs(monkeypatch, dataset_dir, tmp_path, dense):
    spec = memory_spec(dense)
    (dataset_dir / "ep_0001/anno/sort.json").write_text(json.dumps({"3": [2, 4], "6": [6, 12]}))
    meta = FakePhaseBackend().get_metadata()
    meta.update(mode="s2m", key_state=None, memory=spec, action_dim=20 if dense else 14,
                state_history_size=0, state_future_size=0, policy_hz=15)
    client = Mock(call=Mock(return_value={"status": "ok", "metadata": meta}))
    monkeypatch.setattr("robot_bridge.scheduler.base.WebSocketClient", lambda **kwargs: client)
    scheduler = OpenPiOfflineScheduler("ws://policy", "ws://robot", master_source="last_infer",
                                       phase_source="last_infer", move_steps=15)
    controller = X2RobotOfflineController(dict(dataset_dir=str(dataset_dir), output_dir=str(tmp_path),
                                              control_hz=15, memory=spec, master_source="last_infer",
                                              phase_source="last_infer"))
    calls = 0
    accepted = False
    field = "_dense_memory" if dense else "_memory_ids"
    previous = None

    def policy_call(request):
        nonlocal previous
        if request["cmd"] == "reset":
            return {"status": "ok"}
        assert request["cmd"] == "infer"
        assert request["state"].shape == (32,)
        assert not any("index" in k or "gt" in k for k in request)
        np.testing.assert_array_equal(request["state"][20:], 0)
        if not dense:
            np.testing.assert_array_equal(request["key_state_input_ids"], [0, 0] if calls == 0 else [1, 3])
        previous = getattr(scheduler, field).copy()
        actions = np.zeros((30, meta["action_dim"]), dtype=np.float32)
        actions[:, :14] = np.arange(30)[:, None] + calls * 15
        if dense:
            actions[:, 14:20] = [.6, 0, 0, 0, 0, .9]
        return {"status": "ok", "actions": actions, "key_state_prediction": np.array([1, 3])}

    def robot_call(request):
        nonlocal calls
        if request["cmd"] == "get_obs":
            assert "master_state_ts" not in request
            return controller.handle_get_obs(request)
        assert request["cmd"] == "execute"
        assert request["actions"]["arms"].shape == (15, 14)
        assert isinstance(request["actions"]["query_target_index"], int)
        np.testing.assert_array_equal(getattr(scheduler, field), previous)
        if not accepted:
            return {"status": "error"}
        response = controller.handle_execute(request)
        calls += 1
        return response

    scheduler._policy_client = Mock(call=policy_call)
    scheduler._robot_client = Mock(call=robot_call)
    try:
        assert scheduler.run_iteration() == "retry"
        np.testing.assert_array_equal(getattr(scheduler, field), previous)
        assert scheduler._auto_starting
        assert controller.is_idle()
        accepted = True
        for _ in range(3):
            assert scheduler.run_iteration() == "ok"
            np.testing.assert_allclose(getattr(scheduler, field), [.6, 0, 0, 0, 0, .9] if dense else [1, 3])
            assert not scheduler._auto_starting
        assert scheduler.run_iteration() == "stop"
        assert calls == 3
        output = np.load(tmp_path / "ep_0001.npz")
        np.testing.assert_array_equal(output["execution_target_indices"], np.arange(1, 45))
        np.testing.assert_array_equal(output["supervision_target_indices"], np.arange(44))
        np.testing.assert_array_equal(output["supervision_source_indices"], np.arange(44) * 2)
        indices = np.arange(44) if dense else np.array([0, 15, 30])
        np.testing.assert_array_equal(output["memory_target_indices"], indices)
        assert output["memory_gt"].shape == (len(indices), 2)
        assert output["memory_gt"][0].tolist() == [0, 0]
        if dense:
            assert output["memory_gt"][1].tolist() == [0, 3]
            assert output["memory_gt"][6].tolist() == [1, 0]
        metrics = json.loads((tmp_path / "metrics.json").read_text())["episodes"][0]
        assert metrics["frames"] == 44  # final chunk is truncated by existing queue behavior
        assert "completed_layers_accuracy" in metrics and "drawer_target_accuracy" in metrics
        assert (tmp_path / "ep_0001.jpg").stat().st_size > 0
    finally:
        controller.shutdown()


def test_drawer_half_open_end_and_missing_observation_mask(tmp_path):
    (tmp_path / "anno").mkdir()
    (tmp_path / "anno/sort.json").write_text(json.dumps({"6": [2, 6], "1": [6, 8], "4": [10, 14]}))
    targets, valid = _drawer_memory_targets(tmp_path, memory_spec(True), np.arange(0, 16, 2))
    np.testing.assert_array_equal(targets, [[0, 0], [0, 3], [0, 3], [1, 1], [1, 1], [1, 1], [1, 1], [2, 0]])
    np.testing.assert_array_equal(valid[:, 1], [True, False, False, True, True, True, True, True])
