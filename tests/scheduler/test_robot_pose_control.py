import pytest

from robot_bridge.scheduler.base import SchedulerBase
from robot_bridge.scheduler.control import ControlServer


class FakeClient:
    def __init__(self):
        self.calls = []

    def call(self, request):
        self.calls.append(request)
        if request["cmd"] == "get_robot_pose":
            return {
                "status": "ok",
                "pose": {"lift": 0.4, "head_yaw": 0, "head_pitch": 0.3},
            }
        if request["cmd"] == "set_robot_pose":
            return {
                "status": "ok",
                "pose": {
                    "lift": request["lift"],
                    "head_yaw": request["head_yaw"],
                    "head_pitch": request["head_pitch"],
                },
            }
        raise AssertionError(request)


def scheduler_with_status(status):
    scheduler = object.__new__(SchedulerBase)
    scheduler._robot_capabilities = {"robot_pose": True}
    scheduler._robot_client = FakeClient()
    scheduler._person = ""
    scheduler.get_status = lambda: status
    return scheduler


def test_runtime_pose_is_allowed_only_in_idle_mode():
    scheduler = scheduler_with_status({
        "modes": ["idle", "autonomous"],
        "mode": "idle",
        "pending_mode": None,
    })
    result = scheduler._set_robot_pose({
        "lift": 0.5,
        "head_yaw": -0.2,
        "head_pitch": 0.4,
    })
    assert result["pose"]["lift"] == 0.5

    scheduler.get_status = lambda: {
        "modes": ["idle", "autonomous"],
        "mode": "autonomous",
        "pending_mode": None,
    }
    with pytest.raises(RuntimeError, match="空闲"):
        scheduler._set_robot_pose({"lift": 0.5, "head_yaw": 0, "head_pitch": 0.3})


def test_runtime_pose_requires_pause_without_mode_machine():
    scheduler = scheduler_with_status({"single_step": False})
    with pytest.raises(RuntimeError, match="单步"):
        scheduler._set_robot_pose({"lift": 0.5, "head_yaw": 0, "head_pitch": 0.3})


def test_control_server_returns_action_result():
    class FakeScheduler:
        def control_actions(self):
            return {"pose": lambda args: {"status": "ok", "pose": args}}

    server = ControlServer(FakeScheduler())
    response = server._handle({
        "cmd": "action",
        "name": "pose",
        "args": {"lift": 0.5},
    })
    assert response == {"status": "ok", "pose": {"lift": 0.5}}
