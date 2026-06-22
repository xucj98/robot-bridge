"""Synchronous scheduler for openpi sm2sm mode (slave+master → slave+master).

Business logic:
  - state sequence construction (history + current + future)
  - master_queue management (virtual leader)
  - move_steps / latency_step control
  - only_right_obs masking
  - action interpolation (control_hz / policy_hz)
"""

import logging
from collections import deque
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from scipy.spatial.transform import Rotation as R

from robot_bridge.scheduler.base import SchedulerBase

logger = logging.getLogger(__name__)


def interpolate_actions(actions: np.ndarray, factor: int) -> np.ndarray:
    """Interpolate action trajectory to increase density.

    Args:
        actions: (N, 14) where each row is [left(7), right(7)]
                 and 7 = [x,y,z, r,p,y, gripper]
        factor: multiplier (2 = 2x points)

    Returns:
        (M, 14) interpolated actions
    """
    if factor <= 1 or len(actions) < 2:
        return actions

    n = len(actions)
    target_n = (n - 1) * factor + 1
    orig_idx = np.linspace(0, n - 1, n)
    target_idx = np.linspace(0, n - 1, target_n)

    result = np.zeros((target_n, 14), dtype=np.float32)

    for offset in [0, 7]:
        for i in [0, 1, 2, 6]:
            col = offset + i
            result[:, col] = np.interp(target_idx, orig_idx, actions[:, col])

        quats = R.from_euler("xyz", actions[:, offset + 3 : offset + 6]).as_quat()
        interp_quats = np.zeros((target_n, 4))
        for i in range(4):
            interp_quats[:, i] = np.interp(target_idx, orig_idx, quats[:, i])
        norms = np.linalg.norm(interp_quats, axis=1, keepdims=True)
        norms[norms == 0] = 1
        interp_quats /= norms
        result[:, offset + 3 : offset + 6] = R.from_quat(interp_quats).as_euler("xyz")

    return result


class OpenPiSm2SmSyncScheduler(SchedulerBase):
    """Synchronous scheduler for openpi Pi0 sm2sm mode on X1 Pro.

    Args:
        policy_url: WebSocket URL of the policy server.
        robot_url: WebSocket URL of the robot server.
        policy_config: openpi training config name.
        policy_dir: checkpoint directory (for norm_stats).
        state_history_size: number of history frames in state sequence.
        state_future_size: number of future frames in state sequence.
        state_step: sampling step size for state sequence.
        move_steps: how many predicted steps to execute per inference.
        latency_step: skip first N predictions (latency compensation).
        only_right_obs: zero-out left arm state using norm_stats mean.
        policy_hz: frequency of policy output (Hz). Used with control_hz
            to compute interpolation factor.
        control_hz: robot control frequency (Hz).
        num_iterations: number of iterations (0 = infinite).
    """

    def __init__(
        self,
        policy_url: str,
        robot_url: str,
        policy_config: str = "pick_sm2sm",
        policy_dir: str = "",
        state_history_size: Optional[int] = None,
        state_future_size: Optional[int] = None,
        state_step: int = 1,
        move_steps: int = 15,
        latency_step: Optional[int] = None,
        only_right_obs: bool = True,
        policy_hz: float = 20.0,
        control_hz: float = 200.0,
        num_iterations: int = 0,
    ):
        self._policy_config = policy_config
        self._policy_dir = policy_dir
        self._state_history_size = state_history_size
        self._state_future_size = state_future_size
        self._state_step = state_step
        self._move_steps = move_steps
        self._latency_step = latency_step
        self._only_right_obs = only_right_obs
        self._policy_hz = policy_hz
        self._control_hz = control_hz

        super().__init__(
            policy_url=policy_url,
            robot_url=robot_url,
            num_iterations=num_iterations,
        )

    def init_state(self):
        """Load config params, norm_stats, and initialise queues."""
        self._load_config()

        self._state_seq_len = self._state_history_size + 1 + self._state_future_size
        self._latency_len = self._state_history_size + 1 + self._latency_step

        self._interpolate_factor = int(self._control_hz / self._policy_hz)
        logger.info(
            "interpolate_factor=%d (control_hz=%.0f / policy_hz=%.0f)",
            self._interpolate_factor, self._control_hz, self._policy_hz,
        )

        self._master_queue: deque = deque(maxlen=200)
        self._slave_history: deque = deque(maxlen=200)

    def _load_config(self):
        """Load state params and norm_stats from openpi training config."""
        try:
            from openpi.training import config as _config
            from openpi.training import checkpoints as _checkpoints

            cfg = _config.get_config(self._policy_config)

            self._state_history_size = (
                self._state_history_size
                if self._state_history_size is not None
                else getattr(cfg.data, "state_history_size", 0)
            )
            self._state_future_size = (
                self._state_future_size
                if self._state_future_size is not None
                else getattr(cfg.data, "state_future_size", 0)
            )
            self._latency_step = (
                self._latency_step
                if self._latency_step is not None
                else self._state_future_size
            )

            logger.info(
                "state_history_size=%d, state_future_size=%d, latency_step=%d",
                self._state_history_size,
                self._state_future_size,
                self._latency_step,
            )

            if self._only_right_obs and self._policy_dir:
                data_config = cfg.data.create(cfg.assets_dirs, cfg.model)
                stats = _checkpoints.load_norm_stats(
                    Path(self._policy_dir) / "assets", data_config.asset_id
                )
                self._norm_stats_mean = np.asarray(stats["state"].mean)
                logger.info("Loaded norm_stats mean (shape=%s)", self._norm_stats_mean.shape)
            else:
                self._norm_stats_mean = None

        except ImportError:
            logger.warning("openpi not available; using args directly")
            self._state_history_size = self._state_history_size or 0
            self._state_future_size = self._state_future_size or 0
            self._latency_step = self._latency_step or self._state_future_size
            self._norm_stats_mean = None

    def build_policy_obs(self, robot_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Build (state_seq_len, 32) state input from robot observation."""
        slave_state = np.asarray(robot_obs["slave_state"], dtype=np.float32)
        images = robot_obs["images"]

        # Update slave history
        self._slave_history.append(slave_state.copy())

        min_len = self._state_history_size + 1
        if len(self._slave_history) < min_len:
            pad = [self._slave_history[0]] * (min_len - len(self._slave_history))
            slave_seq = list(pad) + list(self._slave_history)
        else:
            slave_seq = list(self._slave_history)[-min_len:]

        slave_seq = slave_seq + [slave_seq[-1]] * self._state_future_size
        slave_seq = np.array(slave_seq)

        # Build master sequence from queue
        if not self._master_queue:
            self._master_queue.extend(
                [slave_state] * max(self._state_seq_len, self._latency_len)
            )

        master_list = list(self._master_queue)[-self._latency_len:]

        if self._latency_step < self._state_future_size:
            master_list = master_list + [master_list[-1]] * (
                self._state_future_size - self._latency_step
            )
        else:
            master_list = master_list[: self._state_seq_len]

        master_seq = np.array(master_list)

        # Build padded state (32-dim)
        state = np.zeros((self._state_seq_len, 32), dtype=np.float32)
        state[:, :14] = slave_seq
        state[:, 14:28] = master_seq

        # only_right_obs masking
        if self._only_right_obs and self._norm_stats_mean is not None:
            mean = self._norm_stats_mean
            state[:, 0:7] = mean[0:7]
            state[:, 14:21] = mean[14:21]

        return {
            "images": {
                "left_wrist_view": np.asarray(images["left_wrist_view"], dtype=np.uint8),
                "face_view": np.asarray(images["face_view"], dtype=np.uint8),
                "right_wrist_view": np.asarray(images["right_wrist_view"], dtype=np.uint8),
            },
            "prompt": "",
            "state": state,
        }

    def process_actions(self, policy_result: Dict[str, Any], robot_obs: Dict[str, Any]) -> np.ndarray:
        """Extract master actions, update queue, interpolate."""
        actions = np.asarray(policy_result["actions"], dtype=np.float32)

        # Extract master actions (sm2sm: columns 14:28)
        master_actions = actions[:, 14:28]

        # Skip latency steps, take move_steps
        master_actions = master_actions[self._latency_step :]
        master_actions = master_actions[: self._move_steps]

        # Update master queue
        for a in master_actions:
            self._master_queue.append(a.copy())

        # Interpolate to control frequency
        exec_actions = master_actions
        if self._interpolate_factor > 1:
            exec_actions = interpolate_actions(exec_actions, self._interpolate_factor)

        return exec_actions
