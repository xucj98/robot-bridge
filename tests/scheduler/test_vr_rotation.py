import numpy as np
from scipy.spatial.transform import Rotation as Rot

from robot_bridge.robot.controllers.x1pro.exec_worker import _interpolate_action
from robot_bridge.scheduler.vr_x1pro_teleop import (
    ROT_DEAD_ZONE,
    _RotationOneEuro,
    _compose_local_rotation,
    _controller_local_rotvec,
    _limit_angular_acceleration,
    _limit_rotation_step,
)


def _angle_between(a: Rot, b: Rot) -> float:
    return float((a.inv() * b).magnitude())


def test_controller_delta_is_applied_in_local_tool_axes():
    controller_ref = Rot.from_euler("z", 90, degrees=True)
    controller_now = controller_ref * Rot.from_euler("x", 20, degrees=True)
    end_ref = Rot.from_euler("y", 35, degrees=True)

    local_rotvec = _controller_local_rotvec(controller_ref, controller_now)
    target = _compose_local_rotation(end_ref, local_rotvec, gain=1.0)
    expected_angle = np.deg2rad(20) - ROT_DEAD_ZONE
    expected = end_ref * Rot.from_rotvec([expected_angle, 0.0, 0.0])

    assert _angle_between(target, expected) < 1e-9


def test_zero_rotation_gain_keeps_reference_orientation():
    reference = Rot.from_euler("xyz", [0.4, -0.7, 1.2])
    delta = np.array([0.2, -0.1, 0.3])

    target = _compose_local_rotation(reference, delta, gain=0.0)

    assert _angle_between(target, reference) < 1e-12


def test_rotation_step_limit_uses_shortest_so3_path():
    origin = Rot.from_euler("z", 179, degrees=True)
    target = Rot.from_euler("z", -179, degrees=True)

    limited = _limit_rotation_step(origin, target, np.deg2rad(0.5))

    assert np.isclose(_angle_between(origin, limited), np.deg2rad(0.5))
    assert _angle_between(limited, target) < _angle_between(origin, target)


def test_angular_acceleration_limit_changes_velocity_gradually():
    origin = Rot.identity()
    target = Rot.from_euler("z", 90, degrees=True)

    limited, omega = _limit_angular_acceleration(
        origin,
        target,
        previous_omega=np.zeros(3),
        dt=0.01,
        max_speed=6.0,
        max_accel=60.0,
    )

    np.testing.assert_allclose(omega, [0.0, 0.0, 0.6], atol=1e-9)
    assert np.isclose(_angle_between(origin, limited), 0.006)


def test_rotation_filter_stays_on_so3_across_euler_wrap():
    start = Rot.from_euler("z", 179, degrees=True)
    target = Rot.from_euler("z", -179, degrees=True)
    filt = _RotationOneEuro(start, 0.01, min_cutoff=1.0, beta=0.05)

    result = filt(target)

    assert _angle_between(start, result) < _angle_between(start, target)
    assert _angle_between(result, target) < _angle_between(start, target)


def test_exec_interpolation_uses_slerp_for_both_arms():
    before = np.zeros(14, dtype=np.float32)
    after = np.zeros(14, dtype=np.float32)
    before[[0, 1, 2, 7, 8, 9, 6, 13]] = [0, 2, 4, 10, 12, 14, 1, 3]
    after[[0, 1, 2, 7, 8, 9, 6, 13]] = [2, 4, 6, 12, 14, 16, 3, 5]
    before[3:6] = [0.0, 0.0, np.deg2rad(179)]
    after[3:6] = [0.0, 0.0, np.deg2rad(-179)]
    before[10:13] = [np.deg2rad(179), 0.0, 0.0]
    after[10:13] = [np.deg2rad(-179), 0.0, 0.0]

    result = _interpolate_action(before, after, 0.5)

    np.testing.assert_allclose(result[[0, 1, 2, 7, 8, 9, 6, 13]],
                               [1, 3, 5, 11, 13, 15, 2, 4])
    left = Rot.from_euler("xyz", result[3:6])
    right = Rot.from_euler("xyz", result[10:13])
    assert _angle_between(left, Rot.from_euler("z", 180, degrees=True)) < 1e-6
    assert _angle_between(right, Rot.from_euler("x", 180, degrees=True)) < 1e-6
