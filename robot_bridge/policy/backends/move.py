"""Move policy backend — simple right-arm vertical oscillation.

Reads the current right-arm pose from the state, picks the farther of
z=0.1m / z=0.3m, and emits a 20-step action chunk that linearly moves
toward the target at 0.5 m/s.  Left arm, rotations, and gripper are
held at their current values.

The output shape is (20, 28) to match the sm2sm data layout consumed
by the openpi scheduler: columns 0:14 = slave (mirrored from current
state), columns 14:28 = master (the actual command).  The scheduler
extracts [:, 14:28] and interpolates to control frequency.
"""

import logging
from typing import Any, Dict

import numpy as np

from robot_bridge.policy.backends.base import PolicyBackend

logger = logging.getLogger(__name__)


class MovePolicyBackend(PolicyBackend):
    """Simple right-arm z-oscillation policy.

    Config params:
        z_low: lower z target (meters), default 0.1.
        z_high: upper z target (meters), default 0.3.
        speed: movement speed (m/s), default 0.5.
        policy_hz: policy output frequency (Hz), default 20.
        chunk_size: number of action steps per inference, default 20.
    """

    def __init__(self, config: Dict[str, Any]):
        self._z_low = float(config.get("z_low", 0.1))
        self._z_high = float(config.get("z_high", 0.3))
        self._speed = float(config.get("speed", 0.5))
        self._policy_hz = float(config.get("policy_hz", 20.0))
        self._chunk_size = int(config.get("chunk_size", 20))
        self._step_dt = 1.0 / self._policy_hz
        self._step_dist = self._speed * self._step_dt

        logger.info(
            "MovePolicyBackend: z_low=%.2f z_high=%.2f speed=%.2f hz=%.0f chunk=%d step_dist=%.4f",
            self._z_low, self._z_high, self._speed,
            self._policy_hz, self._chunk_size, self._step_dist,
        )

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        state = np.asarray(obs["state"], dtype=np.float32)
        # state shape: (seq_len, 32).  Slave = state[:, :14], master = state[:, 14:28].
        # Current right-arm pose is in slave cols 7:14: [x, y, z, r, p, y, gripper].
        current = state[-1, :14].copy()
        right = current[7:14].copy()
        left = current[:7].copy()

        z_now = float(right[2])
        # Pick the farther target
        d_low = abs(z_now - self._z_low)
        d_high = abs(z_now - self._z_high)
        z_target = self._z_low if d_low >= d_high else self._z_high

        # Build the trajectory: move z toward target at step_dist per step
        actions = np.zeros((self._chunk_size, 28), dtype=np.float32)

        # Slave side (cols 0:14): mirror current state (not used by scheduler)
        actions[:, :14] = current

        # Master side (cols 14:28): the actual command
        # Left arm (cols 14:21): hold current
        actions[:, 14:21] = left
        # Right arm (cols 21:28): [x, y, z, r, p, y, gripper]
        actions[:, 21:24] = right[:3]  # x, y held
        actions[:, 24:27] = right[3:6]  # rpy held
        actions[:, 27] = right[6]  # gripper held

        # Linearly interpolate z
        z_traj = np.zeros(self._chunk_size, dtype=np.float32)
        z = z_now
        for i in range(self._chunk_size):
            direction = 1.0 if z_target > z else -1.0
            step = min(self._step_dist, abs(z_target - z))
            z = z + direction * step
            z_traj[i] = z

        actions[:, 23] = z_traj  # right arm z is master col 23 (14 + 7 + 2)

        logger.info(
            "MovePolicy: z_now=%.3f → z_target=%.3f, first_step_z=%.3f, last_step_z=%.3f",
            z_now, z_target, z_traj[0], z_traj[-1],
        )

        return {"actions": actions}
