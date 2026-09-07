"""RMBench simulation scheduler for Pi0.5 key-state checkpoints.

The policy server is intentionally stateless.  This scheduler owns the
recurrent RM key state and translates the simulation controller's native
``qpos``/camera observation into the ALOHA inference dictionary.

For full-state checkpoints, dense memory is committed only after the next
``get_obs(wait_condition={"action_queue_remaining": 0})`` reports how many
actions actually advanced the simulation.  The selected feedback is the tail
of that executed prefix, matching RMBench's old per-action rollout loop.
State-token checkpoints instead commit the query-level
``key_state_prediction`` after the action chunk is accepted.
"""

from __future__ import annotations

import logging
from typing import Any

import numpy as np

from robot_bridge.scheduler.base import SchedulerBase

logger = logging.getLogger(__name__)


class OpenPiSimulationScheduler(SchedulerBase):
    """Drive one RMBench Pi0.5 rollout through ``SimulationController``.

    The controller response contract is deliberately small:

    * ``qpos`` is a float32 14-vector;
    * ``images`` contains ``head_camera``, ``left_camera``, and
      ``right_camera``;
    * ``logical_step`` and ``episode_status`` describe the state returned by
      the same ``get_obs`` call.

    ``move_steps`` defaults to checkpoint metadata ``query_stride``.  A
    configured value is useful for short smoke runs, but the saved stride is
    otherwise the rollout baseline.
    """

    def __init__(
        self,
        policy_url: str,
        robot_url: str,
        move_steps: int | None = None,
        prompt: str | None = None,
        task: str | None = None,
        task_config: dict[str, Any] | None = None,
        overrides: dict[str, Any] | None = None,
        seed: int | None = None,
        episode_id: int | None = None,
        video: bool | None = None,
        debug_iterations: int = 0,
        control_port: int | None = None,
        cli_overrides=(),
    ):
        if move_steps is not None and move_steps <= 0:
            raise ValueError(f"move_steps must be positive, got {move_steps}")

        self._move_steps_config = move_steps
        self._prompt_config = prompt
        self._reset_args = {
            "task": task,
            "task_config": task_config,
            "overrides": overrides,
            "seed": seed,
            "episode_id": episode_id,
            "video": video,
        }
        self._await_execution = False
        self._episode_terminal = False
        self._episode_status: dict[str, Any] = {}
        self._current_logical_step: int | None = None
        self._pending_dense_feedback: tuple[int, np.ndarray] | None = None
        self._candidate_dense_feedback: tuple[int, np.ndarray] | None = None
        self._candidate_token_feedback: np.ndarray | None = None

        super().__init__(
            policy_url=policy_url,
            robot_url=robot_url,
            debug_iterations=debug_iterations,
            control_port=control_port,
            cli_overrides=cli_overrides,
        )
        self._reset_simulation_if_configured()

    # ------------------------------------------------------------------
    # Checkpoint protocol
    # ------------------------------------------------------------------
    def init_state(self):
        try:
            self._state_width = int(self._policy_meta["model_action_dim"])
            self._action_horizon = int(self._policy_meta["action_horizon"])
        except KeyError as exc:
            raise ValueError(
                "OpenPiSimulationScheduler requires model_action_dim and "
                "action_horizon in policy metadata"
            ) from exc
        if self._state_width < 14:
            raise ValueError(f"model_action_dim must be at least 14, got {self._state_width}")

        saved_stride = self._policy_meta.get("query_stride")
        if self._move_steps_config is None:
            if saved_stride is None:
                raise ValueError(
                    "move_steps is not configured and checkpoint metadata has no query_stride"
                )
            self._move_steps = int(saved_stride)
        else:
            self._move_steps = int(self._move_steps_config)
            if saved_stride is not None and self._move_steps != int(saved_stride):
                logger.warning(
                    "Configured move_steps=%d differs from checkpoint query_stride=%d",
                    self._move_steps,
                    int(saved_stride),
                )
        if self._move_steps > self._action_horizon:
            raise ValueError(
                f"move_steps={self._move_steps} exceeds action_horizon={self._action_horizon}"
            )

        self._memory_spec = self._policy_meta.get("memory")
        if self._memory_spec is None:
            raise ValueError(
                "OpenPiSimulationScheduler only supports RM key-state checkpoints; "
                "policy metadata is missing memory"
            )
        if not isinstance(self._memory_spec, dict):
            raise TypeError("Policy memory metadata must be a mapping")
        self._memory_representation = str(self._memory_spec.get("representation") or "")
        if self._memory_representation == "full_state":
            self._init_dense_memory()
        elif "state_token" in self._memory_representation:
            self._init_token_memory()
        else:
            raise ValueError(
                f"Unsupported RM memory representation: {self._memory_representation!r}"
            )

        prompts = list(self._policy_meta.get("prompts") or [])
        self._prompt = self._prompt_config if self._prompt_config is not None else (prompts[0] if prompts else "")
        self._await_execution = False
        self._episode_terminal = False
        self._episode_status = {}
        self._current_logical_step = None
        self._pending_dense_feedback = None
        self._candidate_dense_feedback = None
        self._candidate_token_feedback = None

        logger.info(
            "Pi0.5 simulation: horizon=%d move_steps=%d memory=%s state_width=%d",
            self._action_horizon,
            self._move_steps,
            self._memory_representation,
            self._state_width,
        )

    def _memory_fields(self) -> list[dict[str, Any]]:
        fields = self._memory_spec.get("fields")
        if fields is None:
            fields = (self._memory_spec.get("semantic_memory") or {}).get("fields")
        if fields is None and self._memory_spec.get("field") is not None:
            fields = [self._memory_spec["field"]]
        if not isinstance(fields, list) or not fields:
            raise ValueError("RM memory metadata has no fields")
        if not all(isinstance(field, dict) for field in fields):
            raise ValueError("RM memory fields must be mappings")
        return fields

    @staticmethod
    def _initial_ids(fields: list[dict[str, Any]], explicit: Any) -> np.ndarray:
        if explicit is not None:
            values = np.asarray(explicit, dtype=np.int32).reshape(-1)
            if len(values) != len(fields):
                raise ValueError(
                    f"memory.initial_ids has {len(values)} values for {len(fields)} fields"
                )
            return values
        values = []
        for field in fields:
            labels = list(field.get("labels") or [])
            initial = field.get("initial_value")
            if not labels or initial not in labels:
                raise ValueError(
                    f"Memory field {field.get('name', '<unnamed>')!r} lacks a valid initial_value"
                )
            values.append(labels.index(initial))
        return np.asarray(values, dtype=np.int32)

    def _init_token_memory(self):
        self._memory_fields_spec = self._memory_fields()
        self._memory_ids = self._initial_ids(
            self._memory_fields_spec, self._memory_spec.get("initial_ids")
        )
        self._memory_slice = None
        self._dense_memory = None

    def _init_dense_memory(self):
        layout = self._memory_spec.get("dense_layout") or {}
        memory_range = layout.get("memory_dim")
        if not isinstance(memory_range, (list, tuple)) or len(memory_range) != 2:
            raise ValueError("Full-state RM metadata needs dense_layout.memory_dim=[start, stop]")
        start, stop = (int(memory_range[0]), int(memory_range[1]))
        if start < 14 or stop <= start or stop > self._state_width:
            raise ValueError(
                f"Invalid RM dense memory range [{start}, {stop}) for state width {self._state_width}"
            )
        self._memory_slice = slice(start, stop)
        self._memory_fields_spec = self._memory_fields()
        initial = self._memory_spec.get("initial_dense")
        if initial is None:
            initial = self._encode_dense_initial(
                self._memory_fields_spec,
                self._initial_ids(self._memory_fields_spec, self._memory_spec.get("initial_ids")),
                start,
                stop,
            )
        self._dense_memory = np.asarray(initial, dtype=np.float32).reshape(-1)
        if self._dense_memory.shape != (stop - start,):
            raise ValueError(
                f"memory.initial_dense shape {self._dense_memory.shape} does not match [{start}, {stop})"
            )
        self._memory_ids = None

    @staticmethod
    def _encode_dense_initial(
        fields: list[dict[str, Any]], initial_ids: np.ndarray, start: int, stop: int
    ) -> np.ndarray:
        """Encode full-state initials when portable metadata omits a vector.

        RMBench rearrange fields are ordinary one-hot blocks.  The drawer
        schema uses implicit-zero blocks, which are also handled for offline
        metadata even though this scheduler does not change drawer timing.
        """
        result = np.zeros(stop - start, dtype=np.float32)
        cursor = 0
        for field, value in zip(fields, initial_ids, strict=True):
            labels = list(field.get("labels") or [])
            encoding = field.get("dense_encoding") or {}
            dims = encoding.get("dims") or field.get("dim")
            if dims is None:
                width = len(labels)
                local_start = cursor
                local_stop = cursor + width
            else:
                if not isinstance(dims, (list, tuple)) or len(dims) != 2:
                    raise ValueError(f"Invalid dense dimensions for {field.get('name')!r}: {dims!r}")
                local_start = int(dims[0]) - start
                local_stop = int(dims[1]) - start
                width = local_stop - local_start
            if local_start < 0 or local_stop > len(result) or width <= 0:
                raise ValueError(f"Dense dimensions for {field.get('name')!r} are outside memory range")
            if len(labels) == width:
                result[local_start + int(value)] = 1.0
            elif len(labels) == width + 1:
                if value > 0:
                    result[local_start + int(value) - 1] = 1.0
            else:
                raise ValueError(
                    f"Cannot encode memory field {field.get('name')!r}: {len(labels)} labels in {width} dims"
                )
            cursor = local_stop
        return result

    # ------------------------------------------------------------------
    # Simulation lifecycle and controller requests
    # ------------------------------------------------------------------
    def _reset_simulation_if_configured(self):
        if all(value is None for value in self._reset_args.values()):
            return
        request: dict[str, Any] = {"cmd": "reset"}
        if self._reset_args["task"] is not None:
            request["task"] = self._reset_args["task"]
        config = {
            key: self._reset_args[key]
            for key in ("task_config", "overrides")
            if self._reset_args[key] is not None
        }
        if config:
            request["config"] = config
        for key in ("seed", "episode_id", "video"):
            if self._reset_args[key] is not None:
                request[key] = self._reset_args[key]
        response = self._robot_client.call(request)
        if response.get("status") != "ok":
            raise RuntimeError(f"Simulation reset failed: {response}")
        self.init_state()

    def build_obs_request(self) -> dict[str, Any]:
        request: dict[str, Any] = {"cmd": "get_obs", "image_ts": [0.0]}
        if self._await_execution:
            request["wait_condition"] = {"action_queue_remaining": 0}
        return request

    @staticmethod
    def _logical_step(robot_obs: dict[str, Any]) -> int:
        if "logical_step" not in robot_obs:
            raise ValueError("Simulation observation is missing logical_step")
        raw = robot_obs["logical_step"]
        step = int(raw)
        if step != raw or step < 0:
            raise ValueError(f"Invalid simulation logical_step: {raw!r}")
        return step

    @staticmethod
    def _latest_image(value: Any, name: str) -> np.ndarray:
        if isinstance(value, (list, tuple)):
            if not value:
                raise ValueError(f"Simulation image {name!r} is empty")
            value = value[-1]
        image = np.asarray(value)
        if image.ndim == 4:
            image = image[-1]
        if image.ndim != 3:
            raise ValueError(f"Simulation image {name!r} must be HWC or CHW, got {image.shape}")
        if image.shape[-1] == 3:
            image = np.moveaxis(image, -1, 0)
        elif image.shape[0] != 3:
            raise ValueError(f"Simulation image {name!r} has no RGB channel axis: {image.shape}")
        return image

    def _apply_dense_feedback(self, logical_step: int, terminal: bool):
        pending = self._pending_dense_feedback
        if pending is None:
            return
        source_step, tails = pending
        advanced = logical_step - source_step
        if advanced < 0:
            logger.warning(
                "Simulation logical_step regressed from %d to %d; dropping pending RM feedback",
                source_step,
                logical_step,
            )
            self._pending_dense_feedback = None
            return
        if advanced == 0:
            if terminal:
                self._pending_dense_feedback = None
            else:
                raise RuntimeError(
                    "Simulation returned an observation before the accepted action chunk advanced; "
                    "expected get_obs(wait_condition={action_queue_remaining: 0})"
                )
            return
        executed = min(advanced, len(tails))
        if advanced > len(tails):
            logger.warning(
                "Simulation advanced %d steps for a %d-step RM chunk; using its final feedback tail",
                advanced,
                len(tails),
            )
        self._dense_memory = self._encode_dense_feedback(tails[executed - 1])
        self._pending_dense_feedback = None

    def _encode_dense_feedback(self, tail: np.ndarray) -> np.ndarray:
        """Match RMBench's raw full-state rollout update for ordinary one-hot fields."""
        if self._memory_slice is None:
            raise RuntimeError("Dense RM feedback requires a dense memory slice")

        result = np.array(tail, dtype=np.float32, copy=True)
        memory_start = self._memory_slice.start
        for field in self._memory_fields_spec:
            labels = list(field.get("labels") or [])
            encoding = field.get("dense_encoding") or {}
            if not isinstance(encoding, dict):
                raise TypeError(f"Dense encoding for {field.get('name')!r} must be a mapping")
            dims = encoding.get("dims") or field.get("dim")
            if dims is None:
                continue
            if not isinstance(dims, (list, tuple)) or len(dims) != 2:
                raise ValueError(f"Invalid dense dimensions for {field.get('name')!r}: {dims!r}")
            local_start = int(dims[0]) - memory_start
            local_stop = int(dims[1]) - memory_start
            width = local_stop - local_start
            if local_start < 0 or local_stop > len(result) or width <= 0:
                raise ValueError(f"Dense dimensions for {field.get('name')!r} are outside memory range")

            # RMBench's full rearrange rollout always projected ordinary
            # one-hot fields after choosing the executed action tail. Drawer
            # fields use 4 labels in 3 implicit-zero dimensions, so they must
            # not use this ordinary one-hot projection.
            if len(labels) == width:
                field_values = result[local_start:local_stop]
                field_values.fill(0.0)
                field_values[int(np.argmax(tail[local_start:local_stop]))] = 1.0
        return result

    def build_policy_obs(self, robot_obs: dict[str, Any]) -> dict[str, Any]:
        status = robot_obs.get("episode_status") or {}
        if not isinstance(status, dict):
            raise TypeError("Simulation episode_status must be a mapping")
        terminal = bool(status.get("terminal", False))
        logical_step = self._logical_step(robot_obs)
        self._apply_dense_feedback(logical_step, terminal)
        self._current_logical_step = logical_step
        self._episode_status = dict(status)
        self._episode_terminal = terminal

        qpos = np.asarray(robot_obs["qpos"], dtype=np.float32).reshape(-1)
        if qpos.shape != (14,):
            raise ValueError(f"Simulation qpos must have shape (14,), got {qpos.shape}")
        images = robot_obs.get("images")
        if not isinstance(images, dict):
            raise TypeError("Simulation observation images must be a mapping")
        state = np.zeros(self._state_width, dtype=np.float32)
        state[:14] = qpos
        if self._dense_memory is not None:
            state[self._memory_slice] = self._dense_memory

        episode_info = robot_obs.get("episode_info") or {}
        episode_prompt = None
        if isinstance(episode_info, dict):
            episode_prompt = episode_info.get("prompt") or episode_info.get("instruction")
        policy_obs: dict[str, Any] = {
            "state": state,
            "images": {
                "cam_high": self._latest_image(images["head_camera"], "head_camera"),
                "cam_left_wrist": self._latest_image(images["left_camera"], "left_camera"),
                "cam_right_wrist": self._latest_image(images["right_camera"], "right_camera"),
            },
            "prompt": episode_prompt or self._prompt,
        }
        if self._memory_ids is not None:
            policy_obs["key_state_input_ids"] = self._memory_ids.copy()
        return policy_obs

    def build_act_request(
        self, policy_result: dict[str, Any], robot_obs: dict[str, Any]
    ) -> dict[str, Any] | None:
        self._candidate_dense_feedback = None
        self._candidate_token_feedback = None
        if self._episode_terminal:
            return None
        actions = np.asarray(policy_result["actions"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] < 14:
            raise ValueError(f"Pi0.5 actions must have shape (N, >=14), got {actions.shape}")
        if len(actions) < self._move_steps:
            raise ValueError(
                f"Pi0.5 returned {len(actions)} actions, fewer than move_steps={self._move_steps}"
            )

        if self._dense_memory is not None:
            if actions.shape[1] < self._memory_slice.stop:
                raise ValueError(
                    f"Full-state actions width {actions.shape[1]} does not contain {self._memory_slice}"
                )
            if self._current_logical_step is None:
                raise RuntimeError("Missing source logical_step for RM feedback")
            tails = np.array(actions[: self._move_steps, self._memory_slice], dtype=np.float32, copy=True)
            self._candidate_dense_feedback = (self._current_logical_step, tails)
        elif self._memory_ids is not None:
            if "key_state_prediction" not in policy_result:
                raise ValueError("Serial RM policy response is missing key_state_prediction")
            predicted = np.asarray(policy_result["key_state_prediction"], dtype=np.int32).reshape(-1)
            if predicted.shape != self._memory_ids.shape:
                raise ValueError(
                    f"key_state_prediction shape {predicted.shape} does not match memory {self._memory_ids.shape}"
                )
            self._candidate_token_feedback = predicted.copy()

        return {
            "cmd": "execute",
            "actions": {"arms": np.array(actions[: self._move_steps, :14], dtype=np.float32, copy=True)},
            "blocking": False,
        }

    def after_execute(self, act_req: dict[str, Any]):
        if self._candidate_dense_feedback is not None:
            self._pending_dense_feedback = self._candidate_dense_feedback
        if self._candidate_token_feedback is not None:
            self._memory_ids = self._candidate_token_feedback
        self._candidate_dense_feedback = None
        self._candidate_token_feedback = None
        self._await_execution = True

    def _loop_step(self) -> bool:
        keep_running = super()._loop_step()
        return keep_running and not self._episode_terminal

    def get_status(self) -> dict[str, Any]:
        status = super().get_status()
        status.update(
            {
                "logical_step": self._current_logical_step,
                "episode_status": dict(self._episode_status),
                "memory_representation": self._memory_representation,
            }
        )
        return status
