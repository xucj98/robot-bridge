"""Memory v1 integration coverage for every OpenPI scheduler family."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pytest

from robot_bridge.scheduler.openpi import OpenPiScheduler
from robot_bridge.scheduler.openpi_offline import OpenPiOfflineScheduler
from robot_bridge.scheduler.openpi_simulation import OpenPiSimulationScheduler
from robot_bridge.scheduler.openpi_takeover import OpenPiTakeoverScheduler


def _memory_config(
    *,
    robot_dim: int,
    padded_dim: int,
    horizon: int,
    rows: int,
    completion: str,
    selector: dict[str, int | str],
) -> dict[str, Any]:
    """A real light-client config, with a four-way dense categorical field."""

    return {
        "schema_version": 1,
        "id": "scheduler_integration",
        "memory": [
            {
                "name": "stage",
                "domain": {"kind": "categorical", "values": ["zero", "one", "two", "three"]},
                "initial": "zero",
                "reference": {"kind": "series", "key": "stage"},
            }
        ],
        "protocol": {
            "lags": {},
            "input": {
                "train": {
                    "stage": {
                        "time": {"anchor": "query", "offset": 0, "stride": 0},
                        "mask": {"kind": "none"},
                    }
                },
                "infer": {"stage": {"source": "cache"}},
            },
            "target": {
                "layout": "action_rows",
                "fields": {
                    "stage": {"anchor": "query", "offset": 1, "stride": 1},
                },
            },
            "representation": {
                "kind": "joint_dense",
                "encoding": {"stage": "one_hot"},
                "robot_dim": robot_dim,
                "padded_dim": padded_dim,
                "normalization": "model_config",
                "loss": {"kind": "joint_action", "weight": 1.0},
            },
            "action": {
                "horizon": horizon,
                "robot_target": {
                    "key": "robot",
                    "time": {"anchor": "query", "offset": 1, "stride": 1},
                },
                "boundary": {"kind": "preserve"},
                "tail": "clamp",
            },
            "execution": {"rows": rows, "completion": completion},
            "feedback": {
                "decoders": {},
                "updates": {
                    "stage": {
                        "source": "selected",
                        "event": "chunk_completed",
                        "row": selector,
                        "frequency": "every",
                    }
                },
                "reset": "episode_started",
            },
        },
    }


def _controller_metadata() -> dict[str, Any]:
    return {
        "capabilities": {
            "execution_progress": {
                "observation": "execution_progress",
                "completed": "completed",
                "queued": "queued",
                "unit": "policy_rows",
            }
        }
    }


def _policy_metadata(*, horizon: int = 20, rows: int = 15, completion: str = "synchronous_rows") -> dict[str, Any]:
    return {
        "mode": "sm2sm",
        "state_history_size": 1,
        "state_future_size": 1,
        "state_step": 1,
        "slave_state_dim": 14,
        "action_dim": 28,
        "action_horizon": horizon,
        "model_action_dim": 32,
        "policy_hz": 10.0,
        "memory_config": _memory_config(
            robot_dim=28,
            padded_dim=32,
            horizon=horizon,
            rows=rows,
            completion=completion,
            selector={"kind": "last_executed"},
        ),
    }


@dataclass
class _Client:
    metadata: dict[str, Any]
    calls: list[dict[str, Any]]

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        self.calls.append(request)
        if request["cmd"] == "get_metadata":
            return {"status": "ok", "metadata": self.metadata}
        if request["cmd"] in {"configure", "reset"}:
            return {"status": "ok"}
        raise AssertionError(f"Unexpected test client request: {request}")


def _scheduler_clients(monkeypatch: pytest.MonkeyPatch, policy_metadata: dict[str, Any]) -> tuple[_Client, _Client]:
    policy = _Client(policy_metadata, [])
    robot = _Client(_controller_metadata(), [])

    def factory(*, url: str):
        return policy if url == "ws://policy" else robot

    monkeypatch.setattr("robot_bridge.scheduler.base.WebSocketClient", factory)
    # Takeover imports the same concrete client for its master connection.
    # Keep this unit test entirely in-process for all three scheduler types.
    monkeypatch.setattr("robot_bridge.scheduler.openpi_takeover.WebSocketClient", factory)
    return policy, robot


def _images() -> dict[str, list[np.ndarray]]:
    return {
        "left_wrist_view": [np.zeros((3, 4, 3), dtype=np.uint8)],
        "face_view": [np.zeros((3, 4, 3), dtype=np.uint8)],
        "right_wrist_view": [np.zeros((3, 4, 3), dtype=np.uint8)],
    }


def _robot_obs(*, completed: int, queued: int, rows: int = 2) -> dict[str, Any]:
    return {
        "slave_state": np.zeros((rows, 14), dtype=np.float32),
        "master_state": np.zeros((rows, 14), dtype=np.float32),
        "images": _images(),
        "execution_progress": {"completed": completed, "queued": queued},
    }


def _robot_actions(*, horizon: int, robot_dim: int) -> np.ndarray:
    return np.zeros((horizon, robot_dim), dtype=np.float32)


def _prediction_ids(context, *, horizon: int) -> np.ndarray:
    return np.asarray(
        [[row % len(context.spec.field_values[0])] for row in range(horizon)], dtype=np.int32
    )


@pytest.mark.parametrize("scheduler_type", [OpenPiScheduler, OpenPiOfflineScheduler])
def test_live_and_offline_memory_v1_use_completion_evidence(
    monkeypatch: pytest.MonkeyPatch, scheduler_type: type[OpenPiScheduler | OpenPiOfflineScheduler]
) -> None:
    metadata = _policy_metadata()
    _, robot = _scheduler_clients(monkeypatch, metadata)
    if scheduler_type is OpenPiScheduler:
        scheduler = scheduler_type(
            "ws://policy",
            "ws://robot",
            latency_step=2,
            move_steps=2,
            control_hz=10.0,
            debug_iterations=1,
        )
        scheduler._single_step = False
    else:
        scheduler = scheduler_type(
            "ws://policy",
            "ws://robot",
            latency_step=0,
            move_steps=2,
            master_source="dataset",
            phase_source="dataset",
        )

    assert scheduler._memory_context is not None
    assert scheduler._move_steps == 15
    assert any(call["cmd"] == "get_metadata" for call in robot.calls)

    first_obs = _robot_obs(completed=0, queued=0)
    scheduler.build_obs_request()
    first_input = scheduler.build_policy_obs(first_obs)
    assert first_input["state"].shape == (3, 28)
    np.testing.assert_array_equal(first_input["memory_input_ids"], [0])

    actions = _robot_actions(horizon=20, robot_dim=28)
    prediction_ids = _prediction_ids(scheduler._memory_context, horizon=20)
    request = scheduler.build_act_request(
        {"actions": actions, "memory_prediction_ids": prediction_ids}, first_obs
    )
    np.testing.assert_array_equal(request["actions"]["arms"].shape, (15, 14))
    scheduler.after_execute(request)

    # synchronous_rows forces the existing observation request to wait for
    # the accepted chunk; it does not treat acceptance as completion.
    assert scheduler.build_obs_request()["wait_condition"] == {"action_queue_remaining": 0}
    next_input = scheduler.build_policy_obs(_robot_obs(completed=15, queued=0))
    np.testing.assert_array_equal(next_input["memory_input_ids"], [2])

    trace = scheduler.get_status()["memory_diagnostics"]["traces"][-1]
    update = trace["updates"][-1]["fields"]["stage"]
    assert trace["planned_k"] == trace["actual_k"] == 15
    assert update["model_index"] == 14
    assert update["row_number"] == 15


def _tagged_actions(*, horizon: int, robot_dim: int) -> np.ndarray:
    return np.repeat(np.arange(horizon, dtype=np.float32)[:, None], robot_dim, axis=1)


def _make_memory_scheduler(
    monkeypatch: pytest.MonkeyPatch,
    scheduler_type: type[OpenPiScheduler | OpenPiOfflineScheduler | OpenPiTakeoverScheduler],
    *,
    completion: str,
):
    metadata = _policy_metadata(completion=completion)
    _scheduler_clients(monkeypatch, metadata)
    if scheduler_type is OpenPiOfflineScheduler:
        return scheduler_type(
            "ws://policy",
            "ws://robot",
            latency_step=2,
            move_steps=2,
            master_source="dataset",
            phase_source="dataset",
        )
    if scheduler_type is OpenPiTakeoverScheduler:
        scheduler = scheduler_type(
            "ws://policy",
            "ws://robot",
            "ws://master",
            latency_step=2,
            move_steps=2,
            control_hz=10.0,
            debug_iterations=1,
        )
    else:
        scheduler = scheduler_type(
            "ws://policy",
            "ws://robot",
            latency_step=2,
            move_steps=2,
            control_hz=10.0,
            debug_iterations=1,
        )
    scheduler._single_step = False
    return scheduler


@pytest.mark.parametrize(
    "scheduler_type",
    [OpenPiScheduler, OpenPiOfflineScheduler, OpenPiTakeoverScheduler],
)
def test_synchronous_memory_drain_executes_row_zero(
    monkeypatch: pytest.MonkeyPatch,
    scheduler_type: type[OpenPiScheduler | OpenPiOfflineScheduler | OpenPiTakeoverScheduler],
) -> None:
    """A drain has no overlap, so input future rows and action slicing are zero-latency."""

    scheduler = _make_memory_scheduler(monkeypatch, scheduler_type, completion="synchronous_rows")
    assert scheduler._memory_context is not None
    first_obs = _robot_obs(completed=0, queued=0)
    scheduler.build_obs_request()
    scheduler.build_policy_obs(first_obs)
    first_actions = _tagged_actions(horizon=20, robot_dim=28)
    request = scheduler.build_act_request(
        {
            "actions": first_actions,
            "memory_prediction_ids": _prediction_ids(scheduler._memory_context, horizon=20),
        },
        first_obs,
    )
    scheduler.after_execute(request)

    drain_request = scheduler.build_obs_request()
    assert drain_request["wait_condition"] == {"action_queue_remaining": 0}
    assert scheduler._iter_latency == 0
    if scheduler_type is OpenPiOfflineScheduler:
        assert scheduler._iter_master_future_count == 0
    else:
        assert scheduler._iter_future == 0

    second_obs = _robot_obs(completed=15, queued=0)
    scheduler.build_policy_obs(second_obs)
    second_actions = _tagged_actions(horizon=20, robot_dim=28)
    second_request = scheduler.build_act_request(
        {
            "actions": second_actions,
            "memory_prediction_ids": _prediction_ids(scheduler._memory_context, horizon=20),
        },
        second_obs,
    )
    np.testing.assert_array_equal(second_request["actions"]["arms"][:, 0], np.arange(15, dtype=np.float32))


@pytest.mark.parametrize("scheduler_type", [OpenPiScheduler, OpenPiOfflineScheduler])
def test_non_synchronous_memory_keeps_configured_pipeline_latency(
    monkeypatch: pytest.MonkeyPatch,
    scheduler_type: type[OpenPiScheduler | OpenPiOfflineScheduler],
) -> None:
    scheduler = _make_memory_scheduler(monkeypatch, scheduler_type, completion="wait_condition")
    assert scheduler._memory_context is not None
    first_obs = _robot_obs(completed=0, queued=0)
    scheduler.build_obs_request()
    scheduler.build_policy_obs(first_obs)
    first_actions = _tagged_actions(horizon=20, robot_dim=28)
    request = scheduler.build_act_request(
        {
            "actions": first_actions,
            "memory_prediction_ids": _prediction_ids(scheduler._memory_context, horizon=20),
        },
        first_obs,
    )
    scheduler.after_execute(request)

    pipeline_request = scheduler.build_obs_request()
    assert pipeline_request["wait_condition"] == {"action_queue_remaining": 2}
    assert scheduler._iter_latency == 2
    second_obs = _robot_obs(completed=15, queued=2)
    scheduler.build_policy_obs(second_obs)
    second_actions = _tagged_actions(horizon=20, robot_dim=28)
    second_request = scheduler.build_act_request(
        {
            "actions": second_actions,
            "memory_prediction_ids": _prediction_ids(scheduler._memory_context, horizon=20),
        },
        second_obs,
    )
    np.testing.assert_array_equal(
        second_request["actions"]["arms"][:, 0], np.arange(2, 17, dtype=np.float32)
    )


def _simulation_obs(*, completed: int, queued: int, logical_step: int) -> dict[str, Any]:
    return {
        "qpos": np.arange(14, dtype=np.float32),
        "images": {
            "head_camera": np.zeros((4, 5, 3), dtype=np.uint8),
            "left_camera": np.zeros((4, 5, 3), dtype=np.uint8),
            "right_camera": np.zeros((4, 5, 3), dtype=np.uint8),
        },
        "logical_step": logical_step,
        "episode_status": {"terminal": False},
        "episode_info": {},
        "execution_progress": {"completed": completed, "queued": queued},
    }


def test_simulation_memory_v1_supports_independent_row20_diagnostic() -> None:
    scheduler = object.__new__(OpenPiSimulationScheduler)
    scheduler._policy_meta = {
        "model_action_dim": 32,
        "action_horizon": 50,
        "query_stride": 2,
        "memory_config": _memory_config(
            robot_dim=14,
            padded_dim=32,
            horizon=50,
            rows=30,
            completion="wait_condition",
            selector={"kind": "index", "value": 19},
        ),
    }
    scheduler._move_steps_config = None
    scheduler._prompt_config = None
    scheduler._robot_client = _Client(_controller_metadata(), [])
    scheduler.init_state()

    assert scheduler._move_steps == 30
    first_obs = _simulation_obs(completed=0, queued=0, logical_step=10)
    first_input = scheduler.build_policy_obs(first_obs)
    assert first_input["state"].shape == (14,)
    np.testing.assert_array_equal(first_input["memory_input_ids"], [0])

    assert scheduler._memory_context is not None
    actions = _robot_actions(horizon=50, robot_dim=14)
    prediction_ids = _prediction_ids(scheduler._memory_context, horizon=50)
    request = scheduler.build_act_request(
        {"actions": actions, "memory_prediction_ids": prediction_ids}, first_obs
    )
    assert request is not None
    scheduler.after_execute(request)
    assert scheduler.build_obs_request()["wait_condition"] == {"action_queue_remaining": 0}

    next_input = scheduler.build_policy_obs(_simulation_obs(completed=30, queued=0, logical_step=40))
    # Model row 20 has category 3; row 30 would have category 1.  The
    # independent index selector must retain row 20, never substitute a tail.
    np.testing.assert_array_equal(next_input["memory_input_ids"], [3])
    trace = scheduler._memory_context.diagnostics()["traces"][-1]
    update = trace["updates"][-1]["fields"]["stage"]
    assert trace["planned_k"] == trace["actual_k"] == 30
    assert update["selector"] == {"kind": "index", "value": 19}
    assert update["model_index"] == 19
    assert update["row_number"] == 20


def _no_memory_config(*, horizon: int = 50, rows: int = 30) -> dict[str, Any]:
    config = _memory_config(
        robot_dim=14,
        padded_dim=32,
        horizon=horizon,
        rows=rows,
        completion="synchronous_rows",
        selector={"kind": "last_executed"},
    )
    config["memory"] = []
    protocol = config["protocol"]
    protocol["input"] = {"train": {}, "infer": {}}
    protocol["target"]["fields"] = {}
    protocol["representation"]["encoding"] = {}
    protocol["feedback"]["updates"] = {}
    return config


def _serial_memory_config(*, horizon: int = 50, rows: int = 30) -> dict[str, Any]:
    config = _memory_config(
        robot_dim=14,
        padded_dim=32,
        horizon=horizon,
        rows=rows,
        completion="synchronous_rows",
        selector={"kind": "query"},
    )
    protocol = config["protocol"]
    protocol["target"] = {
        "layout": "query",
        "fields": {"stage": {"anchor": "query", "offset": 0, "stride": 0}},
    }
    protocol["representation"] = {
        "kind": "serial_token",
        "encoding": {"stage": "token"},
        "robot_dim": 14,
        "padded_dim": 32,
        "normalization": "model_config",
        "loss": {"kind": "cross_entropy", "weight": 1.0},
        "current_condition": {"train": "reference", "infer": "selected"},
    }
    protocol["feedback"]["updates"] = {
        "stage": {
            "source": "selected",
            "event": "query_selected",
            "row": {"kind": "query"},
            "frequency": "every",
        }
    }
    return config


def _simulation_scheduler(memory_config: dict[str, Any]) -> OpenPiSimulationScheduler:
    scheduler = object.__new__(OpenPiSimulationScheduler)
    scheduler._policy_meta = {
        "model_action_dim": 32,
        "action_horizon": 50,
        "query_stride": 30,
        "memory_config": memory_config,
    }
    scheduler._move_steps_config = None
    scheduler._prompt_config = None
    scheduler._robot_client = _Client(_controller_metadata(), [])
    scheduler.init_state()
    return scheduler


def test_simulation_no_memory_schema_keeps_robot_only_wire() -> None:
    scheduler = _simulation_scheduler(_no_memory_config())
    first_obs = _simulation_obs(completed=0, queued=0, logical_step=10)

    policy_input = scheduler.build_policy_obs(first_obs)
    assert policy_input["state"].shape == (14,)
    assert "memory_input_ids" not in policy_input
    request = scheduler.build_act_request(
        {"actions": _robot_actions(horizon=50, robot_dim=14)}, first_obs
    )
    assert request is not None
    scheduler.after_execute(request)
    assert scheduler._memory_context is not None
    assert scheduler._memory_context.status()["fields"] == []


def test_simulation_serial_uses_policy_selected_ids_not_legacy_sidecars() -> None:
    scheduler = _simulation_scheduler(_serial_memory_config())
    first_obs = _simulation_obs(completed=0, queued=0, logical_step=10)
    policy_input = scheduler.build_policy_obs(first_obs)
    np.testing.assert_array_equal(policy_input["memory_input_ids"], [0])

    request = scheduler.build_act_request(
        {
            "actions": _robot_actions(horizon=50, robot_dim=14),
            "memory_prediction_ids": np.asarray([[3]], dtype=np.int32),
            # A conflicting legacy diagnostic proves the scheduler does not
            # invent another serial selection from key_state output/logits.
            "key_state_prediction": np.asarray([1], dtype=np.int32),
        },
        first_obs,
    )
    assert request is not None
    scheduler.after_execute(request)

    next_input = scheduler.build_policy_obs(_simulation_obs(completed=0, queued=30, logical_step=10))
    np.testing.assert_array_equal(next_input["memory_input_ids"], [3])
