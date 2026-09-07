"""RMBench scheduler for DM05's three-view history policy."""

from __future__ import annotations

from collections import deque

from robot_bridge.scheduler.simulation import SimulationSchedulerBase


class DM05SimulationScheduler(SimulationSchedulerBase):
    """Keep DM05 image history scheduler-side, as in its original evaluator."""

    def __init__(self, policy_url: str, robot_url: str, action_horizon: int | None = None, **kwargs):
        self._configured_horizon = action_horizon
        self._history_images = []
        self._next_observation: dict | None = None
        super().__init__(policy_url, robot_url, **kwargs)

    def init_state(self):
        super().init_state()
        self._action_horizon = int(self.resolve_param("action_horizon", self._configured_horizon))
        history = self._policy_meta.get("history", {})
        self._history_enabled = bool(history.get("enabled", False))
        self._history_limit = int(history.get("max_frames", 0)) if self._history_enabled else 0
        if self._action_horizon <= 0 or self._history_limit < 0:
            raise ValueError("DM05 action_horizon and history max_frames must be non-negative")
        self._history_images = deque(maxlen=self._history_limit)

    def _clear_episode_context(self):
        self._history_images = deque(maxlen=getattr(self, "_history_limit", 0))
        self._next_observation = None

    def run_iteration(self) -> str:
        observation = self._next_observation or self._get_obs()
        self._next_observation = None
        if self._terminal(observation):
            self._finish_episode()
            return "skip"
        self._ensure_episode_reset(observation)
        result = self._infer(
            {
                "state": observation["qpos"],
                "images": {
                    "head_camera": self._image(observation, "head_camera"),
                    "left_camera": self._image(observation, "left_camera"),
                    "right_camera": self._image(observation, "right_camera"),
                },
                "prompt": self._prompt(observation),
                "history_images": list(self._history_images),
            }
        )
        if self._history_enabled:
            self._history_images.append(result["history_image"])
        for action in self._actions(result)[: self._action_horizon]:
            previous = observation
            self._execute_step(action)
            observation = self._get_obs(after_action=True)
            self._executed_steps(previous, observation)
            if self._terminal(observation):
                self._finish_episode()
                return "ok"
        self._next_observation = observation
        return "ok"
