import numpy as np

from robot_bridge.scheduler.dm05 import DM05SimulationScheduler
from robot_bridge.scheduler.mem0 import Mem0SimulationScheduler


class Policy:
    def __init__(self, results):
        self.calls, self.results = [], iter(results)

    def call(self, request):
        self.calls.append(request)
        if request["cmd"] == "reset" or request.get("mode") == "update":
            return {"status": "ok"}
        return {"status": "ok", **next(self.results)}


class Robot:
    def __init__(self, observations):
        self.calls, self.observations = [], iter(observations)

    def call(self, request):
        self.calls.append(request)
        if request["cmd"] == "get_obs":
            return {"status": "ok", "obs": next(self.observations)}
        return {"status": "ok"}


def _obs(step, terminal=False):
    image = np.full((2, 2, 3), step, dtype=np.uint8)
    return {
        "qpos": np.full(14, step, dtype=np.float32),
        "images": {"head_camera": image, "left_camera": image, "right_camera": image},
        "logical_step": step,
        "episode_status": {
            "state": "done" if terminal else "running",
            "terminal": terminal,
            "success": terminal,
            "logical_step": step,
            "step_limit": 30,
        },
    }


def _scheduler(cls, policy, robot, metadata):
    scheduler = object.__new__(cls)
    scheduler._policy_client, scheduler._robot_client = policy, robot
    scheduler._policy_meta, scheduler._cli_overrides = metadata, frozenset()
    scheduler._prompt_config, scheduler._image_format, scheduler._camera_map = "task", None, {}
    scheduler._episode_needs_reset = True
    if cls is DM05SimulationScheduler:
        scheduler._configured_horizon, scheduler._history_images, scheduler._next_observation = None, [], None
    else:
        scheduler._configured_strip, scheduler._advance_steps = None, 0
        scheduler._pending_actions, scheduler._pending_index = None, 0
        scheduler._pending_executed, scheduler._last_observation = 0, None
    cls.init_state(scheduler)
    return scheduler


def test_dm05_appends_history_after_infer_and_executes_rows_individually():
    policy = Policy(
        [
            {"actions": np.zeros((2, 14), np.float32), "history_image": "head-0"},
            {"actions": np.zeros((1, 14), np.float32), "history_image": "head-2"},
        ]
    )
    robot = Robot([_obs(0), _obs(1), _obs(2), _obs(3)])
    scheduler = _scheduler(
        DM05SimulationScheduler, policy, robot, {"action_horizon": 2, "history": {"enabled": True, "max_frames": 2}}
    )
    assert scheduler.run_iteration() == "ok"
    assert scheduler.run_iteration() == "ok"
    assert policy.calls[0] == {"cmd": "reset"}
    infer_calls = [call for call in policy.calls if call["cmd"] == "infer"]
    assert infer_calls[0]["history_images"] == []
    assert infer_calls[1]["history_images"] == ["head-0"]
    executes = [call for call in robot.calls if call["cmd"] == "execute"]
    assert len(executes) == 3 and all(call["actions"]["arms"].shape == (1, 14) for call in executes)
    observations = [call for call in robot.calls if call["cmd"] == "get_obs"]
    assert all(call["image_ts"] == [0.0] for call in observations)
    assert [call.get("wait_condition") for call in observations] == [
        None,
        {"action_queue_remaining": 0},
        {"action_queue_remaining": 0},
        {"action_queue_remaining": 0},
    ]


def test_mem0_updates_each_action_including_terminal_before_next_prediction():
    policy = Policy([{"actions": np.zeros((2, 14), np.float32)}] * 2)
    robot = Robot([_obs(0), _obs(1), _obs(2), _obs(3), _obs(4, terminal=True)])
    scheduler = _scheduler(Mem0SimulationScheduler, policy, robot, {"action_strip": 2})
    for _ in range(4):
        assert scheduler.run_iteration() == "ok"
    assert policy.calls[0] == {"cmd": "reset"}
    infer_calls = [call for call in policy.calls if call["cmd"] == "infer"]
    assert [(call["mode"], call.get("advance_steps")) for call in infer_calls] == [
        ("update", None),
        ("predict", 0),
        ("update", None),
        ("update", None),
        ("predict", 2),
        ("update", None),
        ("update", None),
    ]
    assert scheduler._episode_needs_reset
