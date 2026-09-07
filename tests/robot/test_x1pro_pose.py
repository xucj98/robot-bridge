import sys
import types

import pytest

from robot_bridge.robot.x1pro_pose import apply_pose, read_pose, validate_pose


class Value:
    def __init__(self, **values):
        self.__dict__.update(values)


class FakeRobot:
    def __init__(self):
        self.lift_value = 0.4
        self.yaw = 0.0
        self.pitch = 0.3
        self.modes = []
        self.work_modes = []
        self.lift = types.SimpleNamespace(
            get_lift_position=lambda: Value(position=self.lift_value),
            set_lift_position=self._set_lift,
        )
        self.head = types.SimpleNamespace(
            get_pose=lambda: Value(yaw=self.yaw, pitch=self.pitch),
            set_pose=self._set_head,
        )
        self.system = types.SimpleNamespace(
            set_work_mode=lambda value: self.work_modes.append(value.mode),
        )
        self.robot_control = types.SimpleNamespace(
            set_manipulator_control_mode=lambda value: self.modes.append(value.mode),
        )

    def _set_lift(self, value):
        self.lift_value = value.position

    def _set_head(self, value):
        self.yaw, self.pitch = value.yaw, value.pitch


@pytest.fixture
def fake_sdk(monkeypatch):
    class Mode:
        MANIPULATOR_JOINT_POSITIONS = "joint"
        MANIPULATOR_END_POSE = "end"

    sdk = types.ModuleType("x2robot.sdk")
    sdk.HeadPose = lambda pitch, yaw: Value(pitch=pitch, yaw=yaw)
    sdk.LiftPosition = lambda position: Value(position=position)
    sdk.ManipulatorControlMode = Mode
    sdk.ManipulatorControlModeParam = lambda mode: Value(mode=mode)
    sdk.RobotModeParam = lambda mode: Value(mode=mode)
    sdk.RobotWorkMode = types.SimpleNamespace(SDK="sdk")
    monkeypatch.setitem(sys.modules, "x2robot.sdk", sdk)


def test_validate_pose_limits_and_finite_values():
    assert validate_pose(0.5, -1.2, 0.9).lift == 0.5
    for values in ((-0.1, 0, 0), (0.4, 1.3, 0), (0.4, 0, float("inf"))):
        with pytest.raises(ValueError):
            validate_pose(*values)


def test_read_pose_clamps_small_boundary_noise_without_relaxing_commands():
    robot = FakeRobot()
    robot.lift_value = 0.780005931854248
    robot.yaw = -1.200005
    robot.pitch = 0.900005

    assert read_pose(robot) == validate_pose(0.78, -1.2, 0.9)
    with pytest.raises(ValueError):
        validate_pose(robot.lift_value, robot.yaw, robot.pitch)


def test_read_pose_rejects_measurements_beyond_noise_tolerance():
    robot = FakeRobot()
    robot.lift_value = 0.79

    with pytest.raises(ValueError, match="lift outside"):
        read_pose(robot)


def test_apply_pose_sets_values_and_restores_end_pose(fake_sdk):
    robot = FakeRobot()
    target = validate_pose(0.55, -0.25, 0.45)
    current = apply_pose(robot, target, timeout=0.1, poll_interval=0)
    assert current == target
    assert read_pose(robot) == target
    assert robot.work_modes == ["sdk"]
    assert robot.modes == ["joint", "end"]
