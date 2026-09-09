"""RMBench simulation scheduler for Pi0.5 key-state checkpoints.

The policy server is intentionally stateless.  This scheduler owns the
recurrent RM key state and translates the simulation controller's native
``qpos``/camera observation into the ALOHA inference dictionary.

For full-state checkpoints, dense memory is committed only after the next
``get_obs(wait_condition={"action_queue_remaining": 0})`` reports how many
actions actually advanced the simulation.  The selected feedback is the tail
of that executed prefix, matching RMBench's old per-action rollout loop.
Memory v1 schemas use the shared ``MemoryContext`` lifecycle. Legacy
key-state checkpoints keep their established dense-tail and token-prediction
paths until they are retrained with explicit ``memory_config`` metadata.
"""

from __future__ import annotations

import copy
import dataclasses
import logging
from collections import deque
from collections.abc import Mapping
from typing import Any

import numpy as np

from robot_bridge.scheduler.base import SchedulerBase
from robot_bridge.scheduler.memory_context import MemoryContext, MemoryPrediction

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class _LegacyDenseFeedback:
    """An accepted or candidate legacy full-state feedback update.

    ``tails`` deliberately holds the old checkpoint's raw dense output.  The
    selector below chooses a row before the existing legacy projection runs;
    it never routes old checkpoints through Memory v1 encoding or decoding.
    """

    source_step: int
    tails: np.ndarray
    trace: dict[str, Any] | None = None


class _TerminalInferenceSkippingClient:
    """Forward policy calls except an infer after a terminal simulation observation."""

    def __init__(self, client: Any, scheduler: OpenPiSimulationScheduler):
        self._client = client
        self._scheduler = scheduler

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        if request.get("cmd") == "infer" and self._scheduler._episode_terminal:
            # SchedulerBase will immediately turn this into a skipped action
            # request.  Do not send an inference that cannot be consumed.
            return {"status": "ok"}
        return self._client.call(request)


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
        legacy_full_feedback_selector: dict[str, Any] | None = None,
        debug_iterations: int = 0,
        control_port: int | None = None,
        cli_overrides=(),
    ):
        if move_steps is not None and move_steps <= 0:
            raise ValueError(f"move_steps must be positive, got {move_steps}")

        self._move_steps_config = move_steps
        self._prompt_config = prompt
        # This is intentionally a legacy-only diagnostic control.  A
        # checkpoint with memory_config owns its feedback rules in metadata.
        self._legacy_full_feedback_selector_config = copy.deepcopy(legacy_full_feedback_selector)
        self._legacy_full_feedback_selector: dict[str, Any] | None = None
        self._legacy_memory_traces: deque[dict[str, Any]] = deque(maxlen=64)
        self._legacy_memory_query_id = 0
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
        self._pending_dense_feedback: _LegacyDenseFeedback | None = None
        self._candidate_dense_feedback: _LegacyDenseFeedback | None = None
        self._candidate_token_feedback: np.ndarray | None = None
        self._memory_context: MemoryContext | None = None
        self._candidate_memory_prediction: tuple[MemoryPrediction, dict[str, Any]] | None = None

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
        previous_context = getattr(self, "_memory_context", None)
        if previous_context is not None:
            previous_context.drop_pending("episode reset")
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

        self._memory_context = MemoryContext.from_checkpoint_metadata(
            self._policy_meta, robot_dim=14, padded_dim=self._state_width
        )
        if self._memory_context is not None:
            if getattr(self, "_legacy_full_feedback_selector_config", None) is not None:
                raise ValueError(
                    "legacy_full_feedback_selector is only for legacy full_state checkpoints; "
                    "memory_config declares its own feedback rules"
                )
            self._init_memory_config()
        else:
            self._init_legacy_memory()

        prompts = list(self._policy_meta.get("prompts") or [])
        self._prompt = self._prompt_config if self._prompt_config is not None else (prompts[0] if prompts else "")
        self._await_execution = False
        self._episode_terminal = False
        self._episode_status = {}
        self._current_logical_step = None
        self._pending_dense_feedback = None
        self._candidate_dense_feedback = None
        self._candidate_token_feedback = None
        self._candidate_memory_prediction = None
        self._legacy_memory_traces = deque(maxlen=64)
        self._legacy_memory_query_id = 0

        logger.info(
            "Pi0.5 simulation: horizon=%d move_steps=%d memory=%s state_width=%d",
            self._action_horizon,
            self._move_steps,
            self._memory_representation,
            self._state_width,
        )

    def _init_memory_config(self):
        assert self._memory_context is not None
        if self._memory_context.action_horizon != self._action_horizon:
            raise ValueError(
                "memory_config action_horizon="
                f"{self._memory_context.action_horizon} does not match checkpoint action_horizon="
                f"{self._action_horizon}"
            )
        if self._move_steps != self._memory_context.execution_rows:
            logger.warning(
                "memory_config execution.rows=%d overrides scheduler move_steps=%d",
                self._memory_context.execution_rows,
                self._move_steps,
            )
            self._move_steps = self._memory_context.execution_rows
        if self._memory_context.requires_execution_progress:
            self._configure_memory_execution_progress()
        self._memory_spec = None
        self._memory_representation = self._memory_context.spec.representation
        self._memory_ids = None
        self._dense_memory = None
        self._memory_slice = None

    def _configure_memory_execution_progress(self):
        assert self._memory_context is not None
        try:
            response = self._robot_client.call({"cmd": "get_metadata"})
        except Exception as exc:
            raise RuntimeError("Could not fetch simulation controller metadata for Memory v1") from exc
        if response.get("status") != "ok":
            raise RuntimeError(f"Simulation controller get_metadata failed: {response}")
        metadata = response.get("metadata")
        if not isinstance(metadata, dict):
            raise TypeError("Simulation controller metadata must be a mapping")
        self._memory_context.configure_execution_progress(metadata)

    def _init_legacy_memory(self):
        self._memory_spec = self._policy_meta.get("memory")
        if self._memory_spec is None:
            raise ValueError(
                "OpenPiSimulationScheduler only supports RM key-state checkpoints; "
                "policy metadata is missing memory_config or legacy memory"
            )
        if not isinstance(self._memory_spec, dict):
            raise TypeError("Policy memory metadata must be a mapping")
        self._memory_representation = str(self._memory_spec.get("representation") or "")
        if self._memory_representation == "full_state":
            self._init_dense_memory()
            self._init_legacy_full_feedback_selector()
        elif "state_token" in self._memory_representation:
            if getattr(self, "_legacy_full_feedback_selector_config", None) is not None:
                raise ValueError(
                    "legacy_full_feedback_selector requires a legacy full_state checkpoint, "
                    f"got {self._memory_representation!r}"
                )
            self._init_token_memory()
        else:
            raise ValueError(
                f"Unsupported RM memory representation: {self._memory_representation!r}"
            )

    def _init_legacy_full_feedback_selector(self) -> None:
        """Validate an opt-in row selector for an old full-state checkpoint."""

        configured = getattr(self, "_legacy_full_feedback_selector_config", None)
        self._legacy_full_feedback_selector = None
        if configured is None:
            return
        if not isinstance(configured, Mapping):
            raise TypeError("legacy_full_feedback_selector must be a mapping")
        selector = dict(configured)
        unexpected = set(selector) - {"kind", "value"}
        if unexpected:
            raise ValueError(
                "legacy_full_feedback_selector has unsupported keys: "
                + ", ".join(sorted(unexpected))
            )
        kind = selector.get("kind")
        if kind == "last_executed":
            if "value" in selector:
                raise ValueError("legacy_full_feedback_selector last_executed takes no value")
        elif kind == "index":
            value = selector.get("value")
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError("legacy_full_feedback_selector index value must be an integer")
            if not 0 <= value < self._action_horizon:
                raise ValueError(
                    "legacy_full_feedback_selector index must be within the model horizon "
                    f"[0, {self._action_horizon}), got {value}"
                )
        else:
            raise ValueError(
                "legacy_full_feedback_selector kind must be 'index' or 'last_executed', "
                f"got {kind!r}"
            )
        self._legacy_full_feedback_selector = selector
        logger.info("Legacy full-state diagnostic feedback selector: %s", selector)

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
        if self._memory_context is not None:
            self._memory_context.apply_wait_condition(request)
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

    def _legacy_dense_capture_rows(self) -> int:
        """Return raw output rows needed for legacy feedback and its trace."""

        selector = self._legacy_full_feedback_selector
        if selector is None or selector["kind"] == "last_executed":
            return self._move_steps
        return max(self._move_steps, int(selector["value"]) + 1)

    def _legacy_dense_field_snapshot(self, dense: np.ndarray) -> list[dict[str, Any]]:
        """Describe legacy dense fields without inventing a new decoder.

        The old full-state path only normalizes ordinary one-hot fields.  For
        other encodings this diagnostic records the actual raw block rather
        than guessing a category, which keeps the old checkpoint's encoding
        and normalization authoritative.
        """

        if self._memory_slice is None:
            raise RuntimeError("Legacy dense field trace requires a dense memory slice")
        vector = np.asarray(dense, dtype=np.float32).reshape(-1)
        if vector.shape != (self._memory_slice.stop - self._memory_slice.start,):
            raise ValueError(
                f"Legacy dense trace has shape {vector.shape}, expected "
                f"{(self._memory_slice.stop - self._memory_slice.start,)}"
            )
        fields: list[dict[str, Any]] = []
        memory_start = self._memory_slice.start
        for field in self._memory_fields_spec:
            name = str(field.get("name") or "<unnamed>")
            labels = [str(label) for label in field.get("labels") or []]
            encoding = field.get("dense_encoding") or {}
            dims = encoding.get("dims") if isinstance(encoding, Mapping) else None
            dims = dims or field.get("dim")
            entry: dict[str, Any] = {"name": name}
            if not isinstance(dims, (list, tuple)) or len(dims) != 2:
                entry["raw"] = None
                entry["diagnostic"] = "legacy metadata has no explicit dense dimensions"
                fields.append(entry)
                continue
            start, stop = int(dims[0]) - memory_start, int(dims[1]) - memory_start
            if start < 0 or stop > len(vector) or stop <= start:
                entry["raw"] = None
                entry["diagnostic"] = "legacy metadata dimensions are outside dense memory"
                fields.append(entry)
                continue
            values = vector[start:stop]
            entry["raw"] = [float(value) for value in values]
            # This mirrors the only categorical projection performed by
            # _encode_dense_feedback.  Implicit-zero and unknown blocks stay
            # raw because their legacy path intentionally does not decode
            # them to a semantic ID.
            if len(labels) == len(values):
                value = int(np.argmax(values))
                entry["value"] = value
                entry["label"] = labels[value]
            fields.append(entry)
        return fields

    def _stage_legacy_dense_feedback(self, source_step: int, tails: np.ndarray) -> _LegacyDenseFeedback:
        """Create an optional, per-query audit record for an old full model."""

        trace: dict[str, Any] | None = None
        selector = self._legacy_full_feedback_selector
        if selector is not None:
            self._legacy_memory_query_id += 1
            trace = {
                "query_id": self._legacy_memory_query_id,
                "representation": "legacy_full_state",
                "source_logical_step": source_step,
                "planned_k": self._move_steps,
                "model_rows_available": len(tails),
                "selector": copy.deepcopy(selector),
                "accepted": False,
                "actual_k": 0,
                "selected_row": None,
                "fields_before": self._legacy_dense_field_snapshot(self._dense_memory),
                "selected_fields": None,
                "fields_after": None,
                "next_query": None,
            }
            self._legacy_memory_traces.append(trace)
            logger.info("Legacy full memory trace: %s", trace)
        return _LegacyDenseFeedback(source_step=source_step, tails=tails, trace=trace)

    @staticmethod
    def _discard_legacy_dense_feedback(pending: _LegacyDenseFeedback, reason: str) -> None:
        if pending.trace is not None:
            pending.trace["discarded"] = reason
            pending.trace["next_query"] = False
            logger.info("Legacy full memory trace: %s", pending.trace)

    def _select_legacy_dense_row(self, executed: int) -> int:
        if executed <= 0:
            raise RuntimeError("Cannot select legacy full feedback before an action row executed")
        selector = self._legacy_full_feedback_selector
        if selector is None or selector["kind"] == "last_executed":
            return executed - 1
        return int(selector["value"])

    def _apply_dense_feedback(self, logical_step: int, terminal: bool):
        pending = self._pending_dense_feedback
        if pending is None:
            return
        source_step, tails = pending.source_step, pending.tails
        advanced = logical_step - source_step
        if advanced < 0:
            logger.warning(
                "Simulation logical_step regressed from %d to %d; dropping pending RM feedback",
                source_step,
                logical_step,
            )
            self._discard_legacy_dense_feedback(pending, "logical_step regressed")
            self._pending_dense_feedback = None
            return
        if advanced == 0:
            if terminal:
                self._discard_legacy_dense_feedback(pending, "episode terminated before an action executed")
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
        selected_row = self._select_legacy_dense_row(executed)
        if selected_row >= len(tails):  # Guard a malformed policy response even after startup validation.
            raise RuntimeError(
                "Legacy full feedback selector chose model row "
                f"{selected_row}, but this policy response has only {len(tails)} captured rows"
            )
        selected_tail = tails[selected_row]
        self._dense_memory = self._encode_dense_feedback(selected_tail)
        if pending.trace is not None:
            pending.trace.update(
                {
                    "observed_logical_step": logical_step,
                    "actual_k": advanced,
                    "executed_prediction_rows": executed,
                    "selected_row": {
                        "model_index": selected_row,
                        "row_number": selected_row + 1,
                        "was_executed": selected_row < executed,
                    },
                    "selected_fields": self._legacy_dense_field_snapshot(selected_tail),
                    "fields_after": self._legacy_dense_field_snapshot(self._dense_memory),
                    "next_query": not terminal,
                }
            )
            logger.info("Legacy full memory trace: %s", pending.trace)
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
        if self._memory_context is not None:
            self._memory_context.observe(robot_obs)
            if terminal:
                self._memory_context.drop_pending("episode terminated")
        else:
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
        if self._memory_context is None and self._dense_memory is not None:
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
        if self._memory_context is not None:
            self._memory_context.add_inputs(policy_obs, state)
        elif self._memory_ids is not None:
            policy_obs["key_state_input_ids"] = self._memory_ids.copy()
        return policy_obs

    def build_act_request(
        self, policy_result: dict[str, Any], robot_obs: dict[str, Any]
    ) -> dict[str, Any] | None:
        if self._candidate_memory_prediction is not None:
            prediction, _ = self._candidate_memory_prediction
            assert self._memory_context is not None
            self._memory_context.discard_prediction(prediction, "execute rejected or superseded")
        if self._candidate_dense_feedback is not None:
            self._discard_legacy_dense_feedback(
                self._candidate_dense_feedback, "execute rejected or superseded"
            )
        self._candidate_memory_prediction = None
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

        if self._memory_context is not None:
            self._candidate_memory_prediction = (
                self._memory_context.decode_prediction(policy_result),
                robot_obs,
            )
        elif self._dense_memory is not None:
            if actions.shape[1] < self._memory_slice.stop:
                raise ValueError(
                    f"Full-state actions width {actions.shape[1]} does not contain {self._memory_slice}"
                )
            if self._current_logical_step is None:
                raise RuntimeError("Missing source logical_step for RM feedback")
            capture_rows = self._legacy_dense_capture_rows()
            if len(actions) < capture_rows:
                raise ValueError(
                    "Pi0.5 returned too few rows for legacy full feedback: "
                    f"need {capture_rows}, got {len(actions)}"
                )
            tails = np.array(actions[:capture_rows, self._memory_slice], dtype=np.float32, copy=True)
            self._candidate_dense_feedback = self._stage_legacy_dense_feedback(
                self._current_logical_step, tails
            )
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
        if self._memory_context is not None:
            candidate = self._candidate_memory_prediction
            self._candidate_memory_prediction = None
            if candidate is None:
                raise RuntimeError("Missing Memory v1 prediction for accepted simulation chunk")
            prediction, source_obs = candidate
            self._memory_context.accept(
                prediction,
                executed_rows=range(self._move_steps),
                commands_per_row=(1,) * self._move_steps,
                robot_obs=source_obs,
            )
        elif self._candidate_dense_feedback is not None:
            self._pending_dense_feedback = self._candidate_dense_feedback
            if self._pending_dense_feedback.trace is not None:
                self._pending_dense_feedback.trace["accepted"] = True
                logger.info("Legacy full memory trace: %s", self._pending_dense_feedback.trace)
        if self._candidate_token_feedback is not None:
            self._memory_ids = self._candidate_token_feedback
        self._candidate_dense_feedback = None
        self._candidate_token_feedback = None
        self._await_execution = True

    def run_iteration(self) -> str:
        """Keep terminal observations out of the real policy transport.

        The shared loop learns that an RMBench episode is terminal only while
        building the policy input.  Its next operation is therefore normally
        ``infer``.  Use a per-iteration proxy so the shared loop can retain
        its reset/error/bookkeeping behavior while this scheduler turns that
        terminal infer into its existing ``build_act_request(...)->None``
        skip path.
        """

        policy_client = self._policy_client
        self._policy_client = _TerminalInferenceSkippingClient(policy_client, self)
        try:
            return super().run_iteration()
        finally:
            self._policy_client = policy_client

    def _loop_step(self) -> bool:
        keep_running = super()._loop_step()
        return keep_running and not self._episode_terminal

    def get_status(self) -> dict[str, Any]:
        status = super().get_status()
        if self._memory_context is not None:
            memory_diagnostics: dict[str, Any] | None = self._memory_context.diagnostics()
        elif self._legacy_full_feedback_selector is not None:
            memory_diagnostics = {
                "representation": "legacy_full_state",
                "selector": copy.deepcopy(self._legacy_full_feedback_selector),
                "traces": copy.deepcopy(list(self._legacy_memory_traces)),
            }
        else:
            memory_diagnostics = None
        status.update(
            {
                "logical_step": self._current_logical_step,
                "episode_status": dict(self._episode_status),
                "memory_representation": self._memory_representation,
                "memory": (
                    None if self._memory_context is None else self._memory_context.status()
                ),
                "memory_diagnostics": memory_diagnostics,
            }
        )
        return status
