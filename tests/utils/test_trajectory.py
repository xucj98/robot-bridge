"""Trajectory generation and resampling."""

import numpy as np
import pytest
from scipy.spatial.transform import Rotation as R

from robot_bridge.utils.trajectory import linear_trajectory, sample_actions


def state(pos_l=(0, 0, 0), pos_r=(0, 0, 0)):
    s = np.zeros(14, dtype=np.float32)
    s[:3] = pos_l
    s[7:10] = pos_r
    return s


def test_endpoints_and_shape():
    start = state(pos_l=(0.1, 0.2, 0.3), pos_r=(-0.1, 0.0, 0.5))
    end = state(pos_l=(0.4, 0.2, 0.3), pos_r=(-0.1, 0.3, 0.5))
    traj = linear_trajectory(start, end, speed=0.15, hz=100.0)

    assert traj.dtype == np.float32
    assert traj.shape[1] == 14
    np.testing.assert_allclose(traj[0], start, atol=1e-6)
    np.testing.assert_allclose(traj[-1], end, atol=1e-6)


def test_duration_follows_larger_arm_distance():
    # left arm moves 0.3m, right arm 0.1m → duration = 0.3 / 0.15 = 2s
    start = state()
    end = state(pos_l=(0.3, 0, 0), pos_r=(0.1, 0, 0))
    traj = linear_trajectory(start, end, speed=0.15, hz=100.0)
    assert len(traj) == 201  # 200 intervals @ 100Hz = 2s

    # per-step displacement respects the speed cap
    step = np.linalg.norm(np.diff(traj[:, :3], axis=0), axis=1).max()
    assert step <= 0.15 / 100.0 + 1e-6


def test_rotation_only_move_gets_min_duration():
    start = state()
    end = state()
    end[3] = 1.0  # roll only — zero positional distance
    traj = linear_trajectory(start, end, speed=0.15, hz=100.0, min_duration=0.2)
    assert len(traj) == 21  # 20 intervals = 0.2s @ 100Hz
    np.testing.assert_allclose(traj[-1], end, atol=1e-6)


def test_zero_move_still_two_points():
    s = state(pos_l=(1, 2, 3))
    traj = linear_trajectory(s, s, speed=0.15, hz=100.0, min_duration=0.0)
    assert len(traj) >= 2


def test_bad_shape_rejected():
    with pytest.raises(ValueError):
        linear_trajectory(np.zeros(7), np.zeros(14), speed=0.1, hz=100.0)


def test_sample_actions_follows_short_arc_across_euler_wraps():
    actions = np.zeros((4, 14))
    actions[:, 3] = np.deg2rad([-179, 179, 177, -179])
    actions[:, 12] = -actions[:, 3]
    samples = sample_actions(actions, np.arange(0, 3.5, 0.5))
    for offset in (3, 10):
        rotations = R.from_euler("xyz", samples[:, offset : offset + 3])
        steps = (rotations[:-1].inv() * rotations[1:]).magnitude()
        np.testing.assert_allclose(np.rad2deg(steps), [1, 1, 1, 1, 2, 2], atol=2e-5)
