"""Vanilla asynchronous scheduler for standard openpi (single-frame 14-dim state).

Async mode overlaps policy inference with robot execution:
  - ``execute(blocking=False)`` returns immediately after queuing actions.
  - The next ``get_obs`` waits (via ``wait_condition``) until the action
    queue has been consumed down to ``latency_step * factor`` remaining.
  - The first ``latency_step`` predicted steps are skipped — they execute
    during the inference window.

Matches the standard openpi training pipeline: 14-dim slave state,
single frame, 3 cameras.  Model outputs 32-dim actions → extract master
slice [14:28].

Config params:
    move_steps: predicted steps to enqueue per inference.
    latency_step: pipeline latency in policy steps (inference + network).
    policy_hz: policy output frequency (Hz).  From metadata.
    control_hz: robot control frequency (Hz).
    image_format: optional image encoding dict.
    debug_iterations: stop after N iterations (0 = run forever).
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
# Action interpolation
# ---------------------------------------------------------------------------
def interpolate_actions(actions: np.ndarray, factor: int) -> np.ndarray:
    """Interpolate action trajectory to increase density."""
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
class OpenPiVanillaAsyncScheduler(SchedulerBase):
    """Vanilla async scheduler for standard openpi on X2 robot.

    Async mode: ``execute(blocking=False)`` returns immediately after
    queuing actions.  The next ``get_obs`` waits (via ``wait_condition``)
    until the action queue has been consumed down to a threshold,
    overlapping inference with execution.
    """

    def __init__(
        self,
        policy_url: str,
        robot_url: str,
        move_steps: int = 15,
        latency_step: int = 4,
        policy_hz: float = None,
        control_hz: float = 200.0,
        image_format: dict = None,
        debug_iterations: int = 0,
        default_prompt: str = "",
        **kwargs,
    ):
        if move_steps <= latency_step:
            raise ValueError(
                f"move_steps ({move_steps}) must be > latency_step ({latency_step})"
            )

        self._move_steps = move_steps
        self._latency_step = latency_step
        self._policy_hz = policy_hz
        self._control_hz = control_hz
        self._image_format = image_format
        self._default_prompt = default_prompt

        self._first_iter = True
        self._iter_count = 0

        # Debug dump dir: set RB_DUMP_DIR to save images + actions every 30 iters
        import os as _os
        self._dump_dir = _os.environ.get("RB_DUMP_DIR", "")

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
            "policy_hz=%.1f, control_hz=%.1f, interpolate_factor=%d, "
            "move_steps=%d, latency_step=%d",
            self._policy_hz, self._control_hz, self._interpolate_factor,
            self._move_steps, self._latency_step,
        )

    # ------------------------------------------------------------------
    # Keyboard
    # ------------------------------------------------------------------
    def setup_keyboard_handlers(self, kl: KeyboardListener):
        kl.register("r", self._toggle_recording)
        logger.info("Keyboard: r=record")

    # ------------------------------------------------------------------
    # Build requests (subclass interface)
    # ------------------------------------------------------------------
    def build_obs_request(self) -> Dict[str, Any]:
        """Request latest slave state, master state (for anchor), and images.

        After the first iteration, adds a ``wait_condition`` so
        ``get_obs`` blocks until the action queue has been consumed
        down to ``latency_step * factor`` remaining steps.
        """
        req: Dict[str, Any] = {
            "cmd": "get_obs",
            "slave_state_ts": [0.0],
            "master_state_ts": [0.0],   # anchor for interpolation
            "image_ts": [0.0],
        }
        if self._image_format is not None:
            req["image_format"] = self._image_format

        if not self._first_iter:
            req["wait_condition"] = {
                "action_queue_remaining": self._latency_step * self._interpolate_factor,
            }

        return req

    def build_policy_obs(self, robot_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Build single-frame 14-dim state input.

        Standard openpi pipeline normalises and pads to 32 dims
        automatically.
        """
        state = np.asarray(robot_obs["slave_state"], dtype=np.float32)
        state = state[-1]  # take latest frame → (14,)

        images = robot_obs["images"]

        if self._image_format is not None and self._image_format.get("encoding") == "jpeg":
            from robot_bridge.utils.image import decode_jpeg
            images = {
                name: decode_jpeg(img_data) for name, img_data in images.items()
            }

        result: Dict[str, Any] = {
            "images": {
                "left_wrist_view": np.asarray(images["left_wrist_view"][-1], dtype=np.uint8),
                "face_view": np.asarray(images["face_view"][-1], dtype=np.uint8),
                "right_wrist_view": np.asarray(images["right_wrist_view"][-1], dtype=np.uint8),
            },
            "state": state,
        }
        if self._default_prompt:
            result["prompt"] = self._default_prompt

        # Debug dump: save images every N iterations
        if self._dump_dir and self._iter_count % 30 == 0:
            import os as _os2
            _os2.makedirs(self._dump_dir, exist_ok=True)
            import cv2 as _cv2
            for name, img in result["images"].items():
                _cv2.imwrite(f"{self._dump_dir}/iter{self._iter_count:04d}_{name}.jpg",
                             _cv2.cvtColor(img, _cv2.COLOR_RGB2BGR))

        return result

    def build_act_request(
        self, policy_result: Dict[str, Any], robot_obs: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Extract master actions, skip latency steps, interpolate, enqueue.

        Async mode: the first ``latency_step`` predicted steps execute
        during the next inference window and are skipped.  The remaining
        steps are enqueued with ``blocking=False``.
        """
        actions = np.asarray(policy_result["actions"], dtype=np.float32)
        # Standard openpi outputs 14-dim actions (ArxOutputs trims from
        # 32 to 14); use them directly — no master-slave slice needed.

        # Debug: log action statistics
        logger.info(
            "ACTIONS: L_pos=[%+.4f~%+.4f] L_rot=[%+.4f~%+.4f] L_grip=[%+.4f~%+.4f] | "
            "R_pos=[%+.4f~%+.4f] R_rot=[%+.4f~%+.4f] R_grip=[%+.4f~%+.4f]",
            actions[:, 0].min(), actions[:, 0].max(),   # left x range
            actions[:, 3].min(), actions[:, 3].max(),   # left roll range
            actions[:, 6].min(), actions[:, 6].max(),   # left gripper range
            actions[:, 7].min(), actions[:, 7].max(),   # right x range
            actions[:, 10].min(), actions[:, 10].max(), # right roll range
            actions[:, 13].min(), actions[:, 13].max(), # right gripper range
        )

        # Skip latency steps, take move_steps
        actions = actions[self._latency_step:]
        actions = actions[: self._move_steps]

        # Debug dump: save actions
        if self._dump_dir and self._iter_count % 30 == 0:
            np.save(f"{self._dump_dir}/iter{self._iter_count:04d}_actions.npy", actions)

        self._iter_count += 1

        # Prepend last executed master state as interpolation anchor.
        anchor = np.asarray(robot_obs["master_state"], dtype=np.float32)[-1]
        interp_input = np.concatenate([[anchor], actions])

        if self._interpolate_factor > 1:
            interp_output = interpolate_actions(interp_input, self._interpolate_factor)
            exec_actions = interp_output[1:]  # drop anchor
        else:
            exec_actions = actions

        # Debug: log anchor vs final executed actions to trace the pipeline
        logger.info(
            "ANCHOR L=[%+.4f %+.4f %+.4f] R=[%+.4f %+.4f %+.4f] | "
            "EXEC_FIRST L=[%+.4f %+.4f %+.4f] R=[%+.4f %+.4f %+.4f] | "
            "EXEC_LAST  L=[%+.4f %+.4f %+.4f] R=[%+.4f %+.4f %+.4f]",
            anchor[0], anchor[1], anchor[2], anchor[7], anchor[8], anchor[9],
            exec_actions[0, 0], exec_actions[0, 1], exec_actions[0, 2],
            exec_actions[0, 7], exec_actions[0, 8], exec_actions[0, 9],
            exec_actions[-1, 0], exec_actions[-1, 1], exec_actions[-1, 2],
            exec_actions[-1, 7], exec_actions[-1, 8], exec_actions[-1, 9],
        )

        self._first_iter = False

        return {
            "cmd": "execute",
            "actions": {"arms": exec_actions},
            "blocking": False,
        }
