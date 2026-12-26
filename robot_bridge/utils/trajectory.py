"""Interpolation for policy actions, alignment and homing.

The linear trajectory is shared by the scheduler (alignment before follow /
teleop) and the master controller (homing).  Deliberately simple —
constant-velocity linear interpolation on all 14 dims, the same shape
as the slave controller's homing ``segment()``.  No acceleration
profile: callers keep ``speed`` low enough that the start/stop steps
are benign (see master-follow-takeover.md §6).
"""

import numpy as np
from scipy.spatial.transform import Rotation as R


def linear_trajectory(
    start: np.ndarray,
    end: np.ndarray,
    speed: float,
    hz: float,
    min_duration: float = 0.2,
) -> np.ndarray:
    """Linear interpolation from *start* to *end* at capped speed.

    Args:
        start: (14,) [pose_l(6), gripper_l, pose_r(6), gripper_r].
        end: (14,) same layout.
        speed: position speed cap in m/s; the duration is the larger
            arm's positional distance divided by *speed*.
        hz: sample rate of the returned trajectory (= execution
            control_hz, so timestamps land 1/hz apart).
        min_duration: floor for the move duration — keeps
            rotation-only moves (zero positional distance, which the
            speed cap cannot see) from collapsing to a single step.

    Returns:
        (N, 14) float32, endpoints included, N >= 2.
    """
    start = np.asarray(start, dtype=np.float32).reshape(14)
    end = np.asarray(end, dtype=np.float32).reshape(14)

    dist = max(
        float(np.linalg.norm(end[:3] - start[:3])),
        float(np.linalg.norm(end[7:10] - start[7:10])),
    )
    duration = max(dist / speed, min_duration)
    # points = intervals + 1 so the per-step displacement is exactly
    # dist / (duration * hz) — never above the speed cap.
    n_points = max(2, int(round(duration * hz)) + 1)
    return np.linspace(start, end, n_points, endpoint=True, dtype=np.float32)


def sample_actions(actions, target_idx):
    """Interpolate Cartesian commands at fractional offsets in policy steps."""
    orig_idx = np.arange(len(actions))
    target_n = len(target_idx)

    result = np.zeros((target_n, 14), dtype=np.float32)

    for offset in [0, 7]:
        for i in [0, 1, 2, 6]:
            col = offset + i
            result[:, col] = np.interp(target_idx, orig_idx, actions[:, col])

        quats = R.from_euler("xyz", actions[:, offset + 3 : offset + 6]).as_quat()
        # q and -q encode the same rotation. Carry each sign change forward
        # so every segment follows the short arc, including across +/- pi.
        dots = np.sum(quats[:-1] * quats[1:], axis=1)
        quats[1:] *= np.cumprod(np.where(dots < 0, -1, 1))[:, None]
        interp_quats = np.zeros((target_n, 4))
        for i in range(4):
            interp_quats[:, i] = np.interp(target_idx, orig_idx, quats[:, i])
        interp_quats /= np.linalg.norm(interp_quats, axis=1, keepdims=True)
        result[:, offset + 3 : offset + 6] = R.from_quat(interp_quats).as_euler("xyz")

    return result
