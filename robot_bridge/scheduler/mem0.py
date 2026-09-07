"""RMBench scheduler that preserves the official Mem-0 M1 cadence."""

from __future__ import annotations

from collections.abc import Mapping

from robot_bridge.scheduler.simulation import SimulationSchedulerBase


class Mem0SimulationScheduler(SimulationSchedulerBase):
    """Update every executed observation; predict and smooth once per strip."""

    def __init__(self, policy_url: str, robot_url: str, action_strip: int | None = None, **kwargs):
        self._configured_strip = action_strip
        self._advance_steps = self._pending_index = self._pending_executed = 0
        self._pending_actions = self._last_observation = None
        super().__init__(policy_url, robot_url, **kwargs)

    def init_state(self):
        super().init_state()
        self._action_strip = int(self.resolve_param("action_strip", self._configured_strip))
        if self._action_strip <= 0:
            raise ValueError("Mem-0 action_strip must be positive")

    def _clear_episode_context(self):
        self._advance_steps = self._pending_index = self._pending_executed = 0
        self._pending_actions = self._last_observation = None

    def _update(self, observation: Mapping) -> None:
        self._infer(
            {
                "mode": "update",
                "state": observation["qpos"],
                "image": self._image(observation, "head_camera"),
                "prompt": self._prompt(observation),
            }
        )

    def run_iteration(self) -> str:
        if self._episode_needs_reset:
            observation = self._get_obs()
            if self._terminal(observation):
                return "skip"
            self._ensure_episode_reset(observation)
            self._update(observation)
            self._last_observation = observation
        if self._pending_actions is None:
            result = self._infer({"mode": "predict", "advance_steps": self._advance_steps})
            self._advance_steps = 0
            actions = self._actions(result)
            if len(actions) < self._action_strip:
                raise ValueError("Mem-0 prediction is shorter than action_strip")
            self._pending_actions = actions[: self._action_strip]
            self._pending_index = 0
            self._pending_executed = 0
        previous = self._last_observation
        self._execute_step(self._pending_actions[self._pending_index])
        observation = self._get_obs(after_action=True)
        self._pending_executed += self._executed_steps(previous, observation)
        self._update(observation)
        self._last_observation = observation
        if self._terminal(observation):
            self._finish_episode()
            return "ok"
        self._pending_index += 1
        if self._pending_index == len(self._pending_actions):
            self._advance_steps = self._pending_executed
            self._pending_actions = None
        return "ok"
