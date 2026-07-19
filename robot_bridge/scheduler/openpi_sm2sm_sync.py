"""Synchronous scheduler for openpi sm2sm mode (slave+master → slave+master).

Business logic:
  - state sequence construction (history + current + future)
  - action interpolation (control_hz / policy_hz)

Sync mode: execute(blocking=True) waits for each action chunk to finish
before querying the next observation.  There is no pipeline latency, so
all future master states are padded (inpainting).  An async scheduler
with latency_step support will be implemented separately.

Interactive keyboard control (terminal only):
  s      — toggle single-step mode (wait for Enter before each execute)
  Enter  — confirm next step when in single-step mode
  r      — toggle recording (start / stop).  stop_recording runs in a
           background thread so the scheduler loop keeps running.
"""

import logging
import threading
from typing import Any, Dict

import numpy as np
from scipy.spatial.transform import Rotation as R

from robot_bridge.scheduler.base import SchedulerBase
from robot_bridge.utils.keyboard import KeyboardListener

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

    Training-time parameters (state_history_size, state_future_size,
    state_step, policy_hz) come from the policy server's metadata by
    default; config values act as explicit overrides.

    Config params:
        state_history_size: number of history frames in state sequence.
        state_future_size: number of future frames in state sequence.
        state_step: sampling step size for state sequence.
        move_steps: how many predicted steps to execute per inference.
        policy_hz: frequency of policy output (Hz).
        control_hz: robot control frequency (Hz).
        image_format: optional dict controlling image encoding/resize
            in get_obs requests.  e.g. {"size": [224, 224], "encoding":
            "jpeg", "quality": 90}.  If None, raw ndarray is returned.
        debug_iterations: Number of iterations before stopping (0 = run forever).
    """

    def __init__(
        self,
        policy_url: str,
        robot_url: str,
        state_history_size: int = None,
        state_future_size: int = None,
        state_step: int = None,
        move_steps: int = 15,
        policy_hz: float = None,
        control_hz: float = 200.0,
        image_format: dict = None,
        debug_iterations: int = 0,
        control_port: int = None,
        **kwargs,
    ):
        self._state_history_size = state_history_size
        self._state_future_size = state_future_size
        self._state_step = state_step
        self._move_steps = move_steps
        self._policy_hz = policy_hz
        self._control_hz = control_hz
        self._image_format = image_format

        # Interactive state
        self._single_step = False
        self._step_event = threading.Event()

        super().__init__(
            policy_url=policy_url,
            robot_url=robot_url,
            debug_iterations=debug_iterations,
            control_port=control_port,
        )

    def init_state(self):
        self._state_history_size = self.resolve_param("state_history_size", self._state_history_size)
        self._state_future_size = self.resolve_param("state_future_size", self._state_future_size)
        self._state_step = self.resolve_param("state_step", self._state_step)
        self._policy_hz = float(self.resolve_param("policy_hz", self._policy_hz))
        self._state_seq_len = self._state_history_size + 1 + self._state_future_size
        self._interpolate_factor = int(self._control_hz / self._policy_hz)
        self._image_format = self.resolve_image_format(self._image_format)
        logger.info(
            "state_history_size=%d, state_future_size=%d, interpolate_factor=%d",
            self._state_history_size, self._state_future_size, self._interpolate_factor,
        )

    # ------------------------------------------------------------------
    # Keyboard interaction
    # ------------------------------------------------------------------
    def setup_keyboard_handlers(self, kl: KeyboardListener):
        kl.register("s", self._on_key_s)
        kl.register("enter", self._on_key_enter)
        kl.register("r", self._toggle_recording)
        logger.info("Keyboard: s=single-step, Enter=next step, r=record")

    def _on_key_s(self):
        self._single_step = not self._single_step
        if self._single_step:
            logger.info("Single-step ON — press Enter to execute each step")
        else:
            logger.info("Single-step OFF — continuous execution")
            self._step_event.set()

    def _on_key_enter(self):
        self._step_event.set()

    # ------------------------------------------------------------------
    # Build requests (subclass interface)
    # ------------------------------------------------------------------
    def build_obs_request(self) -> Dict[str, Any]:
        """Build get_obs request with multi-frame slave/master history."""
        dt = self._state_step / self._policy_hz
        history_ts = [-i * dt for i in range(self._state_history_size, 0, -1)] + [0.0]
        req = {
            "cmd": "get_obs",
            "slave_state_ts": history_ts,
            "master_state_ts": history_ts,
            "image_ts": [0.0],
        }
        if self._image_format is not None:
            req["image_format"] = self._image_format
        return req

    def build_policy_obs(self, robot_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Build (state_seq_len, 32) state input from robot observation.

        slave_state: (history+1, 14) from robot, pad future with last frame.
        master_state: (history+1, 14) from robot (past master), pad future
                      with last frame (sync mode: no future master available).

        The master_mask (state[:, 31]) marks padded future master frames
        as 1 (needs inpainting), matching the training-time random_drop
        augmentation where dropped frames are flagged for the model to
        re-predict.
        """
        slave_seq = np.asarray(robot_obs["slave_state"], dtype=np.float32)
        # (history+1, 14) → pad future with last frame
        slave_seq = np.concatenate(
            [slave_seq, np.repeat(slave_seq[-1:], self._state_future_size, axis=0)]
        )

        master_past = np.asarray(robot_obs["master_state"], dtype=np.float32)
        # Pad future with last frame (sync mode: no future master)
        master_seq = np.concatenate(
            [master_past, np.repeat(master_past[-1:], self._state_future_size, axis=0)]
        )

        images = robot_obs["images"]

        # Decode JPEG if needed
        if self._image_format is not None and self._image_format.get("encoding") == "jpeg":
            from robot_bridge.utils.image import decode_jpeg
            images = {
                name: decode_jpeg(img_data) for name, img_data in images.items()
            }

        # Build padded state (32-dim)
        state = np.zeros((self._state_seq_len, 32), dtype=np.float32)
        state[:, :14] = slave_seq
        state[:, 14:28] = master_seq
        # Mark future master frames as padded (mask=1) for inpainting
        current_idx = self._state_history_size
        state[current_idx + 1:, 31] = 1.0

        return {
            "images": {
                "left_wrist_view": np.asarray(images["left_wrist_view"][-1], dtype=np.uint8),
                "face_view": np.asarray(images["face_view"][-1], dtype=np.uint8),
                "right_wrist_view": np.asarray(images["right_wrist_view"][-1], dtype=np.uint8),
            },
            "prompt": "",
            "state": state,
        }

    def build_act_request(self, policy_result: Dict[str, Any], robot_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Build execute request: extract master actions, interpolate.

        The interpolation starts from the last executed master state
        (robot_obs["master_state"][-1]) to ensure smooth continuity
        with the previous action chunk.  This produces
        ``move_steps * factor`` control steps (e.g. 15 * 5 = 75).

        Sync mode: blocking=True (wait for execution to finish).
        """
        actions = np.asarray(policy_result["actions"], dtype=np.float32)

        # Extract master actions (sm2sm: columns 14:28)
        master_actions = actions[:, 14:28]

        # Take move_steps (no latency skip in sync mode)
        master_actions = master_actions[: self._move_steps]

        # Prepend last executed master state as interpolation anchor.
        anchor = np.asarray(robot_obs["master_state"], dtype=np.float32)[-1]
        interp_input = np.concatenate([[anchor], master_actions])

        # Interpolate to control frequency
        if self._interpolate_factor > 1:
            interp_output = interpolate_actions(interp_input, self._interpolate_factor)
            # Drop the anchor point (index 0) — it represents the
            # current state, not a future action to execute.
            exec_actions = interp_output[1:]
        else:
            exec_actions = master_actions

        if self._single_step:
            logger.info("Single-step: press Enter to execute")
            self._step_event.clear()
            self._step_event.wait()

        return {"cmd": "execute", "actions": {"arms": exec_actions}, "blocking": True}
