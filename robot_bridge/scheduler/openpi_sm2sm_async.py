"""Asynchronous scheduler for openpi sm2sm mode (slave+master → slave+master).

Async mode: execute(non-blocking) returns immediately.  The next
get_obs uses wait_condition to wait until the action queue has been
consumed down to latency_step * factor remaining steps, then queries
observations.  This overlaps policy inference with robot execution.

The latency_step parameter controls:
  - How many future master states are fetched from the action queue
    (up to state_future_size).
  - How many predicted steps are skipped in process_actions (they
    execute during inference).
  - The wait_condition threshold (latency_step * factor).

If latency_step < state_future_size (inpainting mode): future master
is partially from the action queue, partially padded with mask=1.

If latency_step >= state_future_size (naive async): future master is
entirely from the action queue, no padding needed.
"""

import logging
from typing import Any, Dict

import numpy as np

from robot_bridge.scheduler.base import SchedulerBase
from robot_bridge.scheduler.openpi_sm2sm_sync import interpolate_actions
from robot_bridge.utils.keyboard import KeyboardListener

logger = logging.getLogger(__name__)


class OpenPiSm2SmAsyncScheduler(SchedulerBase):
    """Asynchronous scheduler for openpi Pi0 sm2sm mode.

    Config params:
        state_history_size: number of history frames in state sequence.
        state_future_size: number of future frames in state sequence.
        state_step: sampling step size for state sequence.
        move_steps: how many predicted steps to execute per inference.
        latency_step: number of policy steps of pipeline latency
            (inference + network).  Controls wait_condition threshold,
            future master fetch count, and action skip in process_actions.
        policy_hz: frequency of policy output (Hz).
        control_hz: robot control frequency (Hz).
        image_format: optional dict controlling image encoding/resize
            in get_obs requests.  e.g. {"size": [224, 224], "encoding":
            "jpeg", "quality": 90}.  If None, raw ndarray is returned.
        debug_iterations: Number of iterations before stopping (0 = run forever).
    """

    execute_blocking = False

    def __init__(
        self,
        policy_url: str,
        robot_url: str,
        state_history_size: int = None,
        state_future_size: int = None,
        state_step: int = None,
        move_steps: int = 15,
        latency_step: int = 0,
        policy_hz: float = None,
        control_hz: float = 100.0,
        image_format: dict = None,
        debug_iterations: int = 0,
        control_port: int = None,
    ):
        self._state_history_size = state_history_size
        self._state_future_size = state_future_size
        self._state_step = state_step
        self._move_steps = move_steps
        self._latency_step = latency_step
        self._policy_hz = policy_hz
        self._control_hz = control_hz
        self._image_format = image_format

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
        self._first_iter = True
        logger.info(
            "state_history_size=%d, state_future_size=%d, latency_step=%d, interpolate_factor=%d",
            self._state_history_size, self._state_future_size, self._latency_step, self._interpolate_factor,
        )

    def setup_keyboard_handlers(self, kl: KeyboardListener):
        kl.register("r", self._toggle_recording)
        logger.info("Keyboard: r=record")

    def build_obs_request(self) -> Dict[str, Any]:
        """Build get_obs request with wait_condition for async mode."""
        dt = self._state_step / self._policy_hz
        history_ts = [-i * dt for i in range(self._state_history_size, 0, -1)] + [0.0]

        # Future master: fetch min(latency_step, state_future_size) frames
        future_count = min(self._latency_step, self._state_future_size)
        future_ts = [(i + 1) * dt for i in range(future_count)]
        master_ts = history_ts + future_ts

        req = {
            "cmd": "get_obs",
            "slave_state_ts": history_ts,
            "master_state_ts": master_ts,
            "image_ts": [0.0],
        }

        if self._image_format is not None:
            req["image_format"] = self._image_format

        # First iteration: no action queue to wait on
        if not self._first_iter:
            req["wait_condition"] = {
                "action_queue_remaining": self._latency_step * self._interpolate_factor,
            }

        return req

    def build_policy_obs(self, robot_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Build (state_seq_len, 32) state input from robot observation.

        slave_state: (history+1, 14) from robot, pad future with last frame.
        master_state: (history+1+future_count, 14) from robot (past master
                      from action queue history, future master from action
                      queue future).  Pad remaining future frames if
                      latency_step < state_future_size.
        """
        slave_seq = np.asarray(robot_obs["slave_state"], dtype=np.float32)
        # (history+1, 14) → pad future with last frame
        slave_seq = np.concatenate(
            [slave_seq, np.repeat(slave_seq[-1:], self._state_future_size, axis=0)]
        )

        master_from_robot = np.asarray(robot_obs["master_state"], dtype=np.float32)
        # master_from_robot = (history+1+future_count, 14)
        # past part = first (history+1) frames, future part = rest
        past_count = self._state_history_size + 1
        future_count = min(self._latency_step, self._state_future_size)

        if self._latency_step < self._state_future_size:
            # Inpainting mode: pad remaining future frames
            pad_count = self._state_future_size - self._latency_step
            master_seq = np.concatenate([
                master_from_robot,
                np.repeat(master_from_robot[-1:], pad_count, axis=0),
            ])
        else:
            # Naive async: all future from robot, truncate to state_seq_len
            master_seq = master_from_robot[: self._state_seq_len]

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

        # Set master_mask for padded future frames
        current_idx = self._state_history_size
        if self._latency_step < self._state_future_size:
            # Mask the padded portion (after the real future frames)
            pad_start = current_idx + 1 + self._latency_step
            state[pad_start:, 31] = 1.0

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
        """Build execute request: extract master actions, skip latency
        steps, interpolate.

        Async mode: blocking=False (return immediately after queueing).
        """
        actions = np.asarray(policy_result["actions"], dtype=np.float32)

        # Extract master actions (sm2sm: columns 14:28)
        master_actions = actions[:, 14:28]

        # Skip latency steps (they execute during inference), take move_steps
        master_actions = master_actions[self._latency_step:]
        master_actions = master_actions[: self._move_steps]

        # Prepend last executed master state as interpolation anchor
        anchor = np.asarray(robot_obs["master_state"], dtype=np.float32)[-1]
        interp_input = np.concatenate([[anchor], master_actions])

        # Interpolate to control frequency
        if self._interpolate_factor > 1:
            interp_output = interpolate_actions(interp_input, self._interpolate_factor)
            exec_actions = interp_output[1:]
        else:
            exec_actions = master_actions

        self._first_iter = False

        return {"cmd": "execute", "actions": {"arms": exec_actions}, "blocking": False}
