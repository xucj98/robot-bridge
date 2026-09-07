"""Shared RMBench simulation scheduler helpers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import numpy as np

from robot_bridge.scheduler.base import SchedulerBase


class SimulationSchedulerBase(SchedulerBase):
    """RMBench qpos/image/episode-status protocol."""

    def __init__(
        self,
        policy_url: str,
        robot_url: str,
        *,
        prompt: str | None = None,
        image_format: dict | None = None,
        camera_map: dict | None = None,
        debug_iterations: int = 0,
        control_port: int | None = None,
        cli_overrides=(),
    ):
        self._prompt_config = prompt
        self._image_format = image_format
        self._camera_map = dict(camera_map or {})
        self._episode_needs_reset = True
        self._episode_terminal = False
        super().__init__(
            policy_url=policy_url,
            robot_url=robot_url,
            debug_iterations=debug_iterations,
            control_port=control_port,
            cli_overrides=cli_overrides,
        )

    def init_state(self):
        self._episode_terminal = False
        self._image_format = self.resolve_image_format(self._image_format)
        self._episode_needs_reset = True
        self._clear_episode_context()

    def _loop_step(self) -> bool:
        # run_iteration finishes all policy updates before terminal stops the loop.
        keep_running = super()._loop_step()
        return keep_running and not self._episode_terminal

    def _clear_episode_context(self):
        pass

    def _get_obs(self, *, after_action: bool = False) -> dict:
        request: dict[str, Any] = {"cmd": "get_obs", "image_ts": [0.0]}
        if self._image_format is not None:
            request["image_format"] = self._image_format
        if after_action:
            request["wait_condition"] = {"action_queue_remaining": 0}
        response = self._robot_client.call(request)
        if response.get("status") != "ok":
            raise RuntimeError(f"get_obs failed: {response}")
        observation = response["obs"]
        self._validate_observation(observation)
        self._episode_terminal = bool(observation["episode_status"]["terminal"])
        return observation

    @staticmethod
    def _validate_observation(observation: Mapping[str, Any]) -> None:
        qpos = np.asarray(observation.get("qpos"))
        if qpos.shape != (14,) or qpos.dtype != np.float32:
            raise ValueError("simulation qpos must be float32[14]")
        status = observation.get("episode_status")
        if not isinstance(status, Mapping):
            raise TypeError("simulation observation requires episode_status")
        required = {"state", "terminal", "success", "logical_step", "step_limit"}
        missing = required.difference(status)
        if missing:
            raise ValueError(f"episode_status missing {sorted(missing)}")
        if "logical_step" not in observation:
            raise ValueError("simulation observation requires logical_step")
        if int(observation["logical_step"]) != int(status["logical_step"]):
            raise ValueError("logical_step differs from episode_status.logical_step")

    @staticmethod
    def _terminal(observation: Mapping[str, Any]) -> bool:
        return bool(observation["episode_status"]["terminal"])

    def _ensure_episode_reset(self, observation: Mapping[str, Any]) -> None:
        if not self._episode_needs_reset:
            return
        if self._terminal(observation):
            return
        response = self._policy_client.call({"cmd": "reset"})
        if response.get("status") != "ok":
            raise RuntimeError(f"policy reset failed: {response}")
        self._clear_episode_context()
        self._episode_needs_reset = False
        if hasattr(self, "_policy_reset_pending"):
            self._policy_reset_pending = False

    def _finish_episode(self) -> None:
        self._clear_episode_context()
        self._episode_needs_reset = True
        if hasattr(self, "_policy_reset_pending"):
            self._policy_reset_pending = True

    @staticmethod
    def _executed_steps(before: Mapping[str, Any], after: Mapping[str, Any]) -> int:
        steps = int(after["logical_step"]) - int(before["logical_step"])
        if steps != 1:
            raise RuntimeError(f"simulation execute/get_obs pair must advance exactly one logical step, got {steps}")
        return steps

    def _infer(self, payload: dict) -> dict:
        response = self._policy_client.call({"cmd": "infer", **payload})
        if response.get("status") != "ok":
            raise RuntimeError(f"policy inference failed: {response}")
        return response

    def _execute_step(self, action: Any) -> None:
        row = np.asarray(action, dtype=np.float32)
        if row.shape != (14,):
            raise ValueError(f"simulation action must be float32[14], got {row.shape}")
        response = self._robot_client.call({"cmd": "execute", "actions": {"arms": row[None, :]}, "blocking": False})
        if response.get("status") != "ok":
            raise RuntimeError(f"execute failed: {response}")

    @staticmethod
    def _actions(response: Mapping[str, Any]) -> np.ndarray:
        actions = np.asarray(response.get("actions"), dtype=np.float32)
        if actions.ndim != 2 or not len(actions) or actions.shape[1] != 14:
            raise ValueError(f"policy actions must have shape (N, 14), got {actions.shape}")
        return actions

    @staticmethod
    def _latest_image(value: Any) -> np.ndarray:
        if isinstance(value, (bytes, bytearray, memoryview)):
            from robot_bridge.utils.image import decode_jpeg

            return decode_jpeg([bytes(value)])[0]
        if isinstance(value, (list, tuple)):
            if not value:
                raise ValueError("simulation image batch is empty")
            return SimulationSchedulerBase._latest_image(value[-1])
        image = np.asarray(value)
        if image.ndim == 4:
            image = image[-1]
        if image.ndim != 3 or image.shape[-1] != 3:
            raise ValueError(f"expected RGB image (H, W, 3), got {image.shape}")
        return image

    def _image(self, observation: Mapping[str, Any], name: str) -> np.ndarray:
        images = observation.get("images")
        source = self._camera_map.get(name, name)
        if not isinstance(images, Mapping) or source not in images:
            raise KeyError(f"simulation observation has no camera {source!r}")
        return self._latest_image(images[source])

    def _prompt(self, observation: Mapping[str, Any]) -> str:
        return str(observation.get("prompt", self._prompt_config or ""))
