import sys
import threading
import types

from robot_bridge.robot.controllers.x1pro.controller import X1ProController


class _Message:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class _Result:
    is_success = True


class _Lift:
    def __init__(self):
        self.commands = []

    def set_lift_position(self, message):
        self.commands.append(message)
        return _Result()


class _Head:
    def __init__(self):
        self.commands = []

    def set_pose(self, message):
        self.commands.append(message)
        return _Result()


def _controller(monkeypatch):
    sdk = types.ModuleType("x2robot.sdk")
    sdk.HeadPose = _Message
    sdk.LiftPosition = _Message
    package = types.ModuleType("x2robot")
    package.sdk = sdk
    monkeypatch.setitem(sys.modules, "x2robot", package)
    monkeypatch.setitem(sys.modules, "x2robot.sdk", sdk)

    controller = X1ProController.__new__(X1ProController)
    controller._lift_head_lock = threading.Lock()
    controller._image_robot = types.SimpleNamespace(lift=_Lift(), head=_Head())
    return controller


def test_set_lift_head_pose_maps_to_sdk_without_homing(monkeypatch):
    controller = _controller(monkeypatch)
    response = controller.handle_set_lift_head_pose({
        "cmd": "set_lift_head_pose",
        "lift_position_m": 0.81,
        "head_pitch_rad": -0.2,
        "head_yaw_rad": 0.1,
    })

    assert response == {
        "status": "ok",
        "applied": {
            "lift_position_m": 0.81,
            "head_pitch_rad": -0.2,
            "head_yaw_rad": 0.1,
        },
    }
    assert controller._image_robot.lift.commands[0].position == 0.81
    assert controller._image_robot.head.commands[0].pitch == -0.2
    assert controller._image_robot.head.commands[0].yaw == 0.1


def test_set_lift_head_pose_rejects_invalid_values_before_sdk(monkeypatch):
    controller = _controller(monkeypatch)
    response = controller.handle_set_lift_head_pose({
        "cmd": "set_lift_head_pose",
        "lift_position_m": float("nan"),
        "head_pitch_rad": 0,
        "head_yaw_rad": 0,
    })

    assert response["status"] == "error"
    assert controller._image_robot.lift.commands == []
    assert controller._image_robot.head.commands == []
