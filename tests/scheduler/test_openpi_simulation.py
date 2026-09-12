"""Unit coverage for the RM-only simulation scheduler."""

from __future__ import annotations

import numpy as np
import pytest

from robot_bridge.scheduler.openpi_simulation import OpenPiSimulationScheduler


def _field(name: str, labels: list[str], start: int | None = None, stop: int | None = None) -> dict:
    field = {"name": name, "labels": labels, "initial_value": labels[0]}
    if start is not None and stop is not None:
        field["dim"] = [start, stop]
    return field


def _metadata(representation: str) -> dict:
    memory: dict = {
        "representation": representation,
        "fields": [_field("phase", ["start", "middle", "end"], 14, 17)],
        "initial_ids": [0],
    }
    if representation == "full_state":
        memory["dense_layout"] = {"robot_dim": 14, "memory_dim": [14, 17]}
    return {
        "model_action_dim": 32,
        "action_horizon": 4,
        "query_stride": 2,
        "memory": memory,
    }


def _scheduler(representation: str) -> OpenPiSimulationScheduler:
    scheduler = object.__new__(OpenPiSimulationScheduler)
    scheduler._policy_meta = _metadata(representation)
    scheduler._move_steps_config = None
    scheduler._prompt_config = None
    scheduler.init_state()
    return scheduler


def _f0_scheduler(selector: dict[str, int | str] | None) -> OpenPiSimulationScheduler:
    """Build the old H50 full-state checkpoint shape used by F0 diagnostics."""

    scheduler = object.__new__(OpenPiSimulationScheduler)
    scheduler._policy_meta = _metadata("full_state")
    scheduler._policy_meta["action_horizon"] = 50
    scheduler._policy_meta["query_stride"] = 30
    scheduler._policy_meta["memory"]["fields"] = [
        _field("phase", ["zero", "one", "two"], 14, 17),
        _field("side", ["zero", "one", "two"], 17, 20),
        _field("button", ["zero", "one", "two"], 20, 23),
    ]
    scheduler._policy_meta["memory"]["initial_ids"] = [0, 0, 0]
    scheduler._policy_meta["memory"]["dense_layout"]["memory_dim"] = [14, 23]
    scheduler._move_steps_config = 30
    scheduler._prompt_config = None
    scheduler._legacy_full_feedback_selector_config = selector
    # object.__new__ keeps this unit test free of transport setup; these are
    # the two base-class fields required to inspect the public status payload.
    scheduler._iteration = 0
    scheduler._person = ""
    scheduler.init_state()
    return scheduler


def _f0_actions() -> np.ndarray:
    actions = np.zeros((50, 32), dtype=np.float32)
    for row in range(50):
        for field in range(3):
            start = 14 + field * 3
            actions[row, start : start + 3] = -1.0
            actions[row, start + (row + field) % 3] = 10.0
    return actions


def _f0_memory_row(row: int) -> np.ndarray:
    memory = np.zeros(9, dtype=np.float32)
    for field in range(3):
        memory[field * 3 + (row + field) % 3] = 1.0
    return memory


def _obs(logical_step: int, *, terminal: bool = False, prompt: str | None = "move the blocks") -> dict:
    info = {} if prompt is None else {"prompt": prompt}
    return {
        "qpos": np.arange(14, dtype=np.float32),
        "images": {
            "head_camera": np.full((4, 5, 3), 11, dtype=np.uint8),
            "left_camera": np.full((3, 4, 5), 22, dtype=np.uint8),
            "right_camera": [np.full((4, 5, 3), 33, dtype=np.uint8)],
        },
        "logical_step": logical_step,
        "episode_status": {
            "state": "terminal" if terminal else "running",
            "terminal": terminal,
            "success": terminal,
            "logical_step": logical_step,
            "step_limit": 100,
        },
        "episode_info": info,
        "diagnostics": {"controller": "test"},
    }


def test_full_state_scheduler_uses_executed_tail_and_controller_wire_format() -> None:
    scheduler = _scheduler("full_state")
    first_obs = _obs(10)

    policy_obs = scheduler.build_policy_obs(first_obs)

    assert policy_obs["state"].dtype == np.float32
    assert policy_obs["state"].shape == (32,)
    np.testing.assert_array_equal(policy_obs["state"][:14], np.arange(14, dtype=np.float32))
    np.testing.assert_array_equal(policy_obs["state"][14:17], [1.0, 0.0, 0.0])
    assert policy_obs["prompt"] == "move the blocks"
    assert policy_obs["images"]["cam_high"].shape == (3, 4, 5)
    assert policy_obs["images"]["cam_left_wrist"].shape == (3, 4, 5)
    assert policy_obs["images"]["cam_right_wrist"].shape == (3, 4, 5)

    actions = np.arange(4 * 32, dtype=np.float32).reshape(4, 32)
    actions[:2, 14:17] = [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    request = scheduler.build_act_request({"actions": actions}, first_obs)

    assert request is not None
    assert request["cmd"] == "execute"
    assert request["blocking"] is False
    assert request["actions"]["arms"].dtype == np.float32
    assert request["actions"]["arms"].shape == (2, 14)
    np.testing.assert_array_equal(request["actions"]["arms"], actions[:2, :14])

    scheduler.after_execute(request)
    assert scheduler.build_obs_request() == {
        "cmd": "get_obs",
        "image_ts": [0.0],
        "wait_condition": {"action_queue_remaining": 0},
    }

    next_policy_obs = scheduler.build_policy_obs(_obs(12))
    np.testing.assert_array_equal(next_policy_obs["state"][14:17], [0.0, 0.0, 1.0])


@pytest.mark.parametrize("model_row", [0, 19, 29, 49])
def test_legacy_full_f0_selector_uses_one_row_for_every_field_and_records_trace(model_row: int) -> None:
    scheduler = _f0_scheduler({"kind": "index", "value": model_row})
    source_obs = _obs(100)
    scheduler.build_policy_obs(source_obs)

    request = scheduler.build_act_request({"actions": _f0_actions()}, source_obs)
    assert request is not None
    assert request["actions"]["arms"].shape == (30, 14)  # F0 execution stays K30.
    scheduler.after_execute(request)

    next_obs = scheduler.build_policy_obs(_obs(130))
    np.testing.assert_array_equal(next_obs["state"][14:23], _f0_memory_row(model_row))

    diagnostics = scheduler.get_status()["memory_diagnostics"]
    assert diagnostics["selector"] == {"kind": "index", "value": model_row}
    trace = diagnostics["traces"][-1]
    assert trace["planned_k"] == trace["actual_k"] == 30
    assert trace["executed_prediction_rows"] == 30
    assert trace["selected_row"] == {
        "model_index": model_row,
        "row_number": model_row + 1,
        "was_executed": model_row < 30,
    }
    assert [field["name"] for field in trace["selected_fields"]] == ["phase", "side", "button"]
    assert [field["value"] for field in trace["fields_after"]] == [
        (model_row + field) % 3 for field in range(3)
    ]


def test_legacy_full_last_executed_selector_is_equivalent_to_row30_after_k30() -> None:
    baseline = _f0_scheduler({"kind": "last_executed"})
    explicit_row30 = _f0_scheduler({"kind": "index", "value": 29})
    actions = _f0_actions()
    for scheduler in (baseline, explicit_row30):
        source_obs = _obs(100)
        scheduler.build_policy_obs(source_obs)
        request = scheduler.build_act_request({"actions": actions}, source_obs)
        assert request is not None
        scheduler.after_execute(request)
        scheduler.build_policy_obs(_obs(130))

    np.testing.assert_array_equal(baseline._dense_memory, explicit_row30._dense_memory)
    baseline_trace = baseline.get_status()["memory_diagnostics"]["traces"][-1]
    assert baseline_trace["selected_row"] == {
        "model_index": 29,
        "row_number": 30,
        "was_executed": True,
    }


def test_legacy_full_f0_terminal_chunk_records_actual_k_without_a_next_query() -> None:
    scheduler = _f0_scheduler({"kind": "index", "value": 49})
    source_obs = _obs(100)
    scheduler.build_policy_obs(source_obs)
    request = scheduler.build_act_request({"actions": _f0_actions()}, source_obs)
    assert request is not None
    scheduler.after_execute(request)

    scheduler.build_policy_obs(_obs(110, terminal=True))

    trace = scheduler.get_status()["memory_diagnostics"]["traces"][-1]
    assert trace["actual_k"] == 10
    assert trace["selected_row"] == {
        "model_index": 49,
        "row_number": 50,
        "was_executed": False,
    }
    assert trace["next_query"] is False
    assert scheduler.build_act_request({"actions": _f0_actions()}, _obs(110, terminal=True)) is None


def test_legacy_full_selector_rejects_a_row_outside_the_model_horizon() -> None:
    scheduler = object.__new__(OpenPiSimulationScheduler)
    scheduler._policy_meta = _metadata("full_state")
    scheduler._policy_meta["action_horizon"] = 50
    scheduler._move_steps_config = 30
    scheduler._prompt_config = None
    scheduler._legacy_full_feedback_selector_config = {"kind": "index", "value": 50}

    with pytest.raises(ValueError, match="within the model horizon"):
        scheduler.init_state()


def test_full_state_scheduler_projects_executed_tail_to_ordinary_one_hot_fields() -> None:
    scheduler = _scheduler("full_state")
    scheduler._policy_meta["memory"]["fields"] = [
        _field("phase", ["start", "middle", "end"], 14, 17),
        _field("side", ["unknown", "left", "right"], 17, 20),
        _field("button", ["idle", "pending", "done"], 20, 23),
    ]
    scheduler._policy_meta["memory"]["initial_ids"] = [0, 0, 0]
    scheduler._policy_meta["memory"]["dense_layout"]["memory_dim"] = [14, 23]
    scheduler.init_state()
    first_obs = _obs(10)
    scheduler.build_policy_obs(first_obs)

    actions = np.zeros((4, 32), dtype=np.float32)
    actions[0, 14:23] = [0.7, 0.2, 0.1, 0.2, 0.1, 0.7, 0.1, 0.8, 0.1]
    actions[1, 14:23] = [0.2, 0.7, 0.1, 0.8, 0.1, 0.1, 0.2, 0.1, 0.7]

    request = scheduler.build_act_request({"actions": actions}, first_obs)
    assert request is not None
    scheduler.after_execute(request)

    feedback_obs = scheduler.build_policy_obs(_obs(12))
    np.testing.assert_array_equal(
        feedback_obs["state"][14:23],
        [0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0],
    )

    second_actions = np.zeros((4, 32), dtype=np.float32)
    second_actions[1, 14:23] = [0.1, 0.2, 0.7, 0.1, 0.8, 0.1, 0.9, 0.05, 0.05]
    second_request = scheduler.build_act_request({"actions": second_actions}, _obs(12))
    assert second_request is not None
    scheduler.after_execute(second_request)

    second_feedback_obs = scheduler.build_policy_obs(_obs(14))
    np.testing.assert_array_equal(
        second_feedback_obs["state"][14:23],
        [0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 0.0],
    )


def test_full_state_scheduler_keeps_implicit_zero_tail_encoding() -> None:
    scheduler = _scheduler("full_state")
    scheduler._policy_meta["memory"]["fields"] = [
        {
            **_field("drawer_target", ["observe", "item_1", "item_2", "item_3"], 14, 17),
            "dense_encoding": {"type": "implicit_zero_one_hot", "dims": [14, 17]},
        }
    ]
    scheduler.init_state()
    first_obs = _obs(0)
    scheduler.build_policy_obs(first_obs)
    actions = np.zeros((4, 32), dtype=np.float32)
    actions[1, 14:17] = [0.2, 0.7, 0.1]

    request = scheduler.build_act_request({"actions": actions}, first_obs)
    assert request is not None
    scheduler.after_execute(request)

    feedback_obs = scheduler.build_policy_obs(_obs(2))
    np.testing.assert_array_equal(
        feedback_obs["state"][14:17], np.asarray([0.2, 0.7, 0.1], dtype=np.float32)
    )


def test_serial_scheduler_commits_prediction_only_after_execute() -> None:
    scheduler = _scheduler("state_token_serial_soft")
    robot_obs = _obs(0)
    policy_obs = scheduler.build_policy_obs(robot_obs)
    np.testing.assert_array_equal(policy_obs["key_state_input_ids"], [0])

    result = {
        "actions": np.zeros((4, 14), dtype=np.float32),
        "key_state_prediction": np.asarray([2], dtype=np.int32),
    }
    request = scheduler.build_act_request(result, robot_obs)

    assert request is not None
    np.testing.assert_array_equal(scheduler._memory_ids, [0])
    scheduler.after_execute(request)
    np.testing.assert_array_equal(scheduler._memory_ids, [2])
    np.testing.assert_array_equal(scheduler.build_policy_obs(_obs(2))["key_state_input_ids"], [2])


def test_terminal_observation_does_not_enqueue_actions() -> None:
    scheduler = _scheduler("full_state")
    terminal_obs = _obs(5, terminal=True)
    assert scheduler.build_policy_obs(terminal_obs) is None

    assert scheduler.build_act_request({"actions": np.zeros((4, 32), dtype=np.float32)}, terminal_obs) is None


def test_terminal_observation_skips_policy_infer_and_records_f0_trace() -> None:
    from types import SimpleNamespace

    scheduler = _f0_scheduler({"kind": "index", "value": 49})
    source_obs = _obs(100)
    scheduler.build_policy_obs(source_obs)
    request = scheduler.build_act_request({"actions": _f0_actions()}, source_obs)
    assert request is not None
    scheduler.after_execute(request)

    policy_requests: list[dict] = []

    def policy_call(request: dict) -> dict:
        policy_requests.append(request)
        return {"status": "ok", "actions": _f0_actions()}

    robot_requests: list[dict] = []

    def robot_call(request: dict) -> dict:
        robot_requests.append(request)
        return {"status": "ok", "obs": _obs(110, terminal=True)}

    scheduler._policy_reset_pending = True
    scheduler._policy_client = SimpleNamespace(call=policy_call)
    scheduler._robot_client = SimpleNamespace(call=robot_call)

    assert scheduler.run_iteration() == "skip"
    assert [request["cmd"] for request in policy_requests] == ["reset"]
    assert sum(request["cmd"] == "infer" for request in policy_requests) == 0
    assert scheduler._policy_reset_pending is False
    assert [request["cmd"] for request in robot_requests] == ["get_obs"]

    trace = scheduler.get_status()["memory_diagnostics"]["traces"][-1]
    assert trace["actual_k"] == 10
    assert trace["next_query"] is False


def test_reset_request_carries_simulation_contract_fields() -> None:
    class RobotClient:
        def __init__(self) -> None:
            self.requests: list[dict] = []

        def call(self, request: dict) -> dict:
            self.requests.append(request)
            return {"status": "ok"}

    scheduler = _scheduler("full_state")
    client = RobotClient()
    scheduler._robot_client = client
    scheduler._reset_args = {
        "task": "rearrange_blocks",
        "task_config": {"variant": "full"},
        "overrides": {"step_limit": 3},
        "seed": 7,
        "episode_id": 11,
        "video": False,
    }

    scheduler._reset_simulation_if_configured()

    assert client.requests == [
        {
            "cmd": "reset",
            "task": "rearrange_blocks",
            "config": {"task_config": {"variant": "full"}, "overrides": {"step_limit": 3}},
            "seed": 7,
            "episode_id": 11,
            "video": False,
        }
    ]


def test_real_controller_images_through_scheduler_loop() -> None:
    """Use the controller's request-dependent image capture and wire envelope."""
    from types import SimpleNamespace

    from robot_bridge.robot.controllers.rmbench_sim_worker import RMBenchSimWorker
    from robot_bridge.robot.controllers.rmbench_simulation import RMBenchSimulationController
    from robot_bridge.transport.codec import packb, unpackb

    class Env:
        take_action_cnt = 0
        step_lim = 100
        eval_success = False
        rendered = 0

        def get_obs_for_policy(self):
            return {"joint_action": {"vector": np.arange(14, dtype=np.float32)}}

        def get_obs(self):
            self.rendered += 1
            return {
                **self.get_obs_for_policy(),
                "observation": {
                    name: {"rgb": np.full((4, 5, 3), index, dtype=np.uint8)}
                    for index, name in enumerate(("head_camera", "left_camera", "right_camera"))
                },
            }

        def take_action(self, action, action_type):
            assert action.shape == (14,) and action_type == "qpos"
            self.take_action_cnt += 1

        def get_eval_diagnostics(self, success):
            return {"metrics": {"episode_length": self.take_action_cnt}}

    worker = RMBenchSimWorker()
    worker._env = env = Env()
    worker._set_state("ready", terminal=False, success=False, reason=None)
    worker._episode_info = {"prompt": "move the blocks"}
    controller = object.__new__(RMBenchSimulationController)
    controller._trace_enabled = False  # Matches the ordinary constructor default without worker_trace_path.
    controller._call = lambda method, params: getattr(worker, method)(**params)
    requests, observations, inputs = [], [], []

    def robot_call(request):
        request = unpackb(packb(request))
        requests.append(request)
        response = getattr(controller, "handle_" + request["cmd"])(request)
        response = unpackb(packb(response))
        if request["cmd"] == "get_obs":
            observations.append(response["obs"])
        return response

    def infer(request):
        inputs.append(request)
        return {"status": "ok", "actions": np.zeros((4, 32), dtype=np.float32)}

    # The actual worker deliberately omits images when the request omits image_ts.
    assert "images" not in controller.handle_get_obs({"cmd": "get_obs"})["obs"]
    scheduler = _scheduler("full_state")
    scheduler._iteration = 0
    # This test deliberately builds the scheduler through ``object.__new__``
    # so it can replace both transports with the in-process worker. The normal
    # constructor owns the initial backend-reset flag.
    scheduler._policy_reset_pending = False
    scheduler._robot_client = SimpleNamespace(call=robot_call)
    scheduler._policy_client = SimpleNamespace(call=infer)
    assert scheduler.run_iteration() == "ok"
    assert env.take_action_cnt == 0  # Nonblocking execution only queues.
    assert scheduler.run_iteration() == "ok"
    assert env.take_action_cnt == 2 and env.rendered == 2
    assert [obs["logical_step"] for obs in observations] == [0, 2]
    assert requests[0] == {"cmd": "get_obs", "image_ts": [0.0]}
    assert requests[2]["wait_condition"] == {"action_queue_remaining": 0}
    for policy_input in inputs:
        assert policy_input["state"].shape == (32,)
        np.testing.assert_array_equal(policy_input["state"][:14], np.arange(14, dtype=np.float32))
        for index, name in enumerate(("cam_high", "cam_left_wrist", "cam_right_wrist")):
            np.testing.assert_array_equal(policy_input["images"][name], np.full((3, 4, 5), index, np.uint8))
