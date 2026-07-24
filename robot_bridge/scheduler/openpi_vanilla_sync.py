"""Vanilla synchronous scheduler for standard openpi (single-frame 14-dim state).

Matches the standard openpi training pipeline:
  - 14-dim slave state (single frame), normalised + padded by the model
  - 3 cameras: face_view, left_wrist_view, right_wrist_view
  - Model outputs 32-dim actions → extract master slice [14:28]

No multi-frame history, no master-state concatenation, no inpainting.
Compatible with official openpi checkpoints trained with
``LeRobotX2robotDataConfig``.

Interactive keyboard control (terminal only):
  s      — toggle single-step mode
  Enter  — confirm next step in single-step mode
  r      — toggle recording
"""

import logging
import threading
from typing import Any, Dict

import numpy as np
from scipy.spatial.transform import Rotation as R

from robot_bridge.scheduler.base import SchedulerBase
from robot_bridge.utils.keyboard import KeyboardListener

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Action interpolation (shared with sm2sm scheduler)
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Scheduler
# ---------------------------------------------------------------------------
class OpenPiVanillaSyncScheduler(SchedulerBase):
    """Vanilla synchronous scheduler for standard openpi on X2 robot.

    Sends single-frame 14-dim slave state to the policy — matching the
    official openpi training pipeline.  The model normalises and pads
    the state internally (Normalize → PadStatesAndActions).

    Config params:
        move_steps: how many predicted steps to execute per inference.
        policy_hz: frequency of policy output (Hz).  From metadata.
        control_hz: robot control frequency (Hz).
        image_format: optional dict controlling image encoding/resize.
        debug_iterations: stop after N iterations (0 = run forever).
    """

    def __init__(
        self,
        policy_url: str,
        robot_url: str,
        move_steps: int = 15,
        policy_hz: float = None,
        control_hz: float = 200.0,
        image_format: dict = None,
        debug_iterations: int = 0,
        **kwargs,
    ):
        self._move_steps = move_steps
        self._policy_hz = policy_hz
        self._control_hz = control_hz
        self._image_format = image_format
        self._debug_iterations = debug_iterations

        # Interactive state
        self._single_step = False
        self._step_event = threading.Event()

        super().__init__(
            policy_url=policy_url,
            robot_url=robot_url,
            debug_iterations=debug_iterations,
        )

    # ------------------------------------------------------------------
    # Init
    # ------------------------------------------------------------------
    def init_state(self):
        self._policy_hz = float(self.resolve_param("policy_hz", self._policy_hz))
        self._interpolate_factor = int(self._control_hz / self._policy_hz)
        logger.info(
            "policy_hz=%.1f, control_hz=%.1f, interpolate_factor=%d, move_steps=%d",
            self._policy_hz, self._control_hz, self._interpolate_factor, self._move_steps,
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
        """Request the latest slave state and images only.

        Standard openpi uses single-frame 14-dim state — no multi-frame
        history and no master state.
        """
        req: Dict[str, Any] = {
            "cmd": "get_obs",
            "slave_state_ts": [0.0],
            "image_ts": [0.0],
        }
        if self._image_format is not None:
            req["image_format"] = self._image_format
        return req

    def build_policy_obs(self, robot_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Build single-frame 14-dim state input.

        The openpi pipeline (Normalize → PadStatesAndActions) handles
        normalisation and padding to 32 dims automatically.
        """
        state = np.asarray(robot_obs["slave_state"], dtype=np.float32)  # (1, 14)
        state = state[-1]  # take latest frame → (14,)

        images = robot_obs["images"]

        # Decode JPEG if needed
        if self._image_format is not None and self._image_format.get("encoding") == "jpeg":
            from robot_bridge.utils.image import decode_jpeg
            images = {
                name: decode_jpeg(img_data) for name, img_data in images.items()
            }

        return {
            "images": {
                "left_wrist_view": np.asarray(images["left_wrist_view"][-1], dtype=np.uint8),
                "face_view": np.asarray(images["face_view"][-1], dtype=np.uint8),
                "right_wrist_view": np.asarray(images["right_wrist_view"][-1], dtype=np.uint8),
            },
            "prompt": "",
            "state": state,
        }

    def build_act_request(
        self, policy_result: Dict[str, Any], robot_obs: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Extract master actions [14:28] from 32-dim output, interpolate.

        Uses the last executed master state as anchor for smooth
        interpolation between consecutive action chunks.
        """
        actions = np.asarray(policy_result["actions"], dtype=np.float32)
        # Standard openpi outputs 14-dim actions (ArxOutputs trims from
        # 32 to 14); use them directly.

        # Take move_steps
        actions = actions[: self._move_steps]

        # Prepend last executed master state as interpolation anchor.
        anchor = np.asarray(robot_obs["master_state"], dtype=np.float32)[-1]
        interp_input = np.concatenate([[anchor], actions])

        # Interpolate to control frequency
        if self._interpolate_factor > 1:
            interp_output = interpolate_actions(interp_input, self._interpolate_factor)
            exec_actions = interp_output[1:]  # drop anchor
        else:
            exec_actions = actions

        if self._single_step:
            logger.info("Single-step: press Enter to execute")
            self._step_event.clear()
            self._step_event.wait()

        return {"cmd": "execute", "actions": {"arms": exec_actions}, "blocking": True}
