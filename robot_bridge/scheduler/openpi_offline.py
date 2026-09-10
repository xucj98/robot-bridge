"""Offline scheduler for OpenPI sm2sm policies.

Designed to run against the ``x2robot_offline`` dataset controller for
offline evaluation of plain, phase-augmented, and shared-memory sm2sm
checkpoints. Recurrent memory is owned here: the policy server only maps
each inference dictionary to an output dictionary and remains stateless.
All training-time parameters (state layout, policy_hz, phase spec)
come from the policy server's checkpoint metadata; at startup the
scheduler pushes ``control_hz`` (= policy_hz, no interpolation) and
the ``key_state`` spec to the robot server via ``configure``, together
with the context sources.

``latency_step`` is the single timing parameter — the simulated
pipeline latency in policy steps:

    latency_step = 0: synchronous deployment.  Each observation is
        taken after the queue fully drains; no future action exists,
        so all future master frames are padded + master_mask=1
        (inpainting); no predicted steps are skipped.
    latency_step > 0: asynchronous deployment.  get_obs waits until
        latency_step actions remain in the queue; the first
        latency_step predicted steps are skipped (they "execute
        during inference").  min(latency_step, state_future_size)
        future frames are known and served unmasked; the rest are
        padded + masked.

The context sources decide where master/phase values come from
(handled by the offline controller):

    master_source / phase_source: "dataset" | "last_infer"
      - dataset:    ground truth from the recorded episode — an
                    idealized context, isolating the model from its
                    own estimation errors.  Known future frames are
                    idealized to GT as well.
      - last_infer: previous model outputs (as on the real robot,
                    where estimation errors accumulate); future
                    frames come from the pending action queue.

The phase is a single scalar per sample window (matching the openpi
training pipeline): only the current frame's phase is queried and it
fills every row of the state.

No interpolation is performed — the offline controller replays the
dataset at policy_hz, one action per policy step.
"""

import logging
from typing import Any, Dict

import numpy as np

from robot_bridge.scheduler.base import SchedulerBase
from robot_bridge.scheduler.memory_context import MemoryContext, MemoryPrediction

logger = logging.getLogger(__name__)


class OpenPiOfflineScheduler(SchedulerBase):
    """Offline evaluation scheduler for sm2sm checkpoints.

    Config params:
        latency_step: simulated pipeline latency in policy steps
            (0 = synchronous; see module docstring).
        master_source: "dataset" | "last_infer".
        phase_source: "dataset" | "last_infer".
        prompt: fallback prompt for episodes without a prompt file
            (default: first training prompt from metadata; "" for
            promptless checkpoints).  The episode's own prompt (served
            by the offline controller) always wins.
        move_steps: predicted steps executed per inference.
        image_format: optional image encoding/resize dict.
        debug_iterations: stop after N iterations (0 = run forever).

    Training-time parameters (state_history_size, state_future_size,
    state_step, policy_hz, phase layout) come from policy metadata;
    the state-related ones can be overridden via config.
    """

    def __init__(
        self,
        policy_url: str,
        robot_url: str,
        latency_step: int = 0,
        master_source: str = "dataset",
        phase_source: str = "dataset",
        prompt: str = None,
        move_steps: int = 15,
        state_history_size: int = None,
        state_future_size: int = None,
        state_step: int = None,
        policy_hz: float = None,
        image_format: dict = None,
        debug_iterations: int = 0,
        control_port: int = None,
        cli_overrides=(),
    ):
        if latency_step < 0:
            raise ValueError(f"Invalid latency_step: {latency_step}")
        for name, value in (("master_source", master_source), ("phase_source", phase_source)):
            if value not in ("dataset", "last_infer"):
                raise ValueError(f"Invalid {name}: {value}")

        self._master_source = master_source
        self._phase_source = phase_source
        self._prompt_config = prompt
        self._move_steps = move_steps
        self._latency_step = latency_step
        self._state_history_size = state_history_size
        self._state_future_size = state_future_size
        self._state_step = state_step
        self._policy_hz = policy_hz
        self._image_format = image_format

        super().__init__(
            policy_url=policy_url,
            robot_url=robot_url,
            debug_iterations=debug_iterations,
            control_port=control_port,
            cli_overrides=cli_overrides,
        )

        self._configure_robot()

    def init_state(self):
        previous_context = getattr(self, "_memory_context", None)
        if previous_context is not None:
            previous_context.drop_pending("episode reset")
        self._pending_feedback = None
        self._state_history_size = self.resolve_param("state_history_size", self._state_history_size)
        self._state_future_size = self.resolve_param("state_future_size", self._state_future_size)
        self._state_step = self.resolve_param("state_step", self._state_step)
        self._policy_hz = float(self.resolve_param("policy_hz", self._policy_hz))
        self._state_seq_len = self._state_history_size + 1 + self._state_future_size
        self._image_format = self.resolve_image_format(self._image_format)

        self._slave_dim = self._policy_meta.get("slave_state_dim", 14)
        self._state_width = self._policy_meta.get("model_action_dim", 32)

        key_state = self._policy_meta.get("key_state")
        self._has_phase = key_state is not None
        if self._has_phase:
            self._phase_col = int(key_state["phase_dim_index"])
            self._master_end = int(key_state.get("base_sm2sm_dim", 2 * self._slave_dim))
        else:
            self._phase_col = None
            self._master_end = 2 * self._slave_dim

        self._memory_spec = self._policy_meta.get("memory")
        self._has_memory = self._memory_spec is not None
        layout = (self._memory_spec or {}).get("dense_layout") or {}
        self._s2m = layout.get("mode", self._policy_meta.get("mode")) == "s2m"
        self._action_range = (
            layout.get("robot_action_dim", [0, self._slave_dim])
            if self._s2m else [self._slave_dim, self._master_end]
        )
        if self._s2m:
            if self._master_source != "last_infer" or self._phase_source != "last_infer":
                raise ValueError("S2M replay requires last_infer context sources")
            if self._state_seq_len != 1 or self._action_range != [0, self._slave_dim] or self._latency_step != 0:
                raise ValueError("S2M replay requires one observation, native robot action layout and zero latency")
        self._memory_representation = None
        self._memory_ids = None
        self._dense_memory = None
        self._memory_slice = None
        self._memory_context = MemoryContext.from_checkpoint_metadata(
            self._policy_meta,
            robot_dim=int(
                self._policy_meta.get(
                    "action_dim", self._slave_dim if self._s2m else self._master_end
                )
            ),
            padded_dim=self._state_width,
        )
        self._pending_memory_prediction: tuple[
            MemoryPrediction, Dict[str, Any], tuple[int, ...], tuple[int, ...]
        ] | None = None
        if self._memory_context is not None:
            self._init_memory_config()
        elif self._has_memory:
            self._memory_representation = str(self._memory_spec.get("representation") or "")
            fields = self._memory_spec.get("fields") or [self._memory_spec.get("field") or {}]
            field = fields[0]
            labels = list(field.get("labels") or [])
            initial_label = field.get("initial_value")
            initial_id = labels.index(initial_label) if initial_label in labels else 0
            initial_ids = self._memory_spec.get("initial_ids")
            if initial_ids is None:
                initial_ids = (
                    [f["labels"].index(f["initial_value"]) for f in fields]
                    if self._s2m else [initial_id]
                )
            if len(initial_ids) != len(fields):
                raise ValueError("memory initial_ids must match fields")
            if self._memory_representation == "full_state":
                dense_layout = self._memory_spec.get("dense_layout") or {}
                start, stop = dense_layout.get("memory_dim", [self._master_end, self._master_end])
                self._memory_slice = slice(int(start), int(stop))
                width = self._memory_slice.stop - self._memory_slice.start
                self._dense_memory = np.zeros(width, dtype=np.float32)
                if self._s2m:
                    for field, value in zip(fields, initial_ids):
                        lo, hi = layout["memory_fields"][field["name"]]
                        if hi - lo != len(field["labels"]) - 1 or not start <= lo < hi <= stop:
                            raise ValueError("Invalid implicit-zero memory field layout")
                        if value:
                            self._dense_memory[lo - start + value - 1] = 1.0
                elif initial_id > 0 and initial_id <= width:
                    self._dense_memory[initial_id - 1] = 1.0
            elif "state_token" in self._memory_representation:
                self._memory_ids = np.asarray(initial_ids, dtype=np.int32)
            else:
                raise ValueError(f"Unsupported shared-memory representation: {self._memory_representation!r}")

        # At observation time the next latency_step actions are already
        # committed (pending in the queue), so that many future frames
        # are known.  The source only decides their values (GT vs
        # pending queue).  latency_step = 0 → no known future.
        self._master_future_count = min(self._latency_step, self._state_future_size)
        self._iter_latency = self._latency_step
        self._iter_master_future_count = self._master_future_count

        prompts = self._policy_meta.get("prompts") or []
        if self._prompt_config is not None:
            self._default_prompt = self._prompt_config
        else:
            self._default_prompt = prompts[0] if prompts else ""

        self._auto_starting = True
        logger.info(
            "latency_step=%d master_source=%s phase_source=%s seq_len=%d "
            "future_known=%d has_phase=%s memory=%s",
            self._latency_step, self._master_source, self._phase_source,
            self._state_seq_len, self._master_future_count, self._has_phase,
            self._memory_representation,
        )

    def _init_memory_config(self):
        assert self._memory_context is not None
        checkpoint_horizon = self._policy_meta.get("action_horizon")
        if checkpoint_horizon is None:
            raise ValueError("Memory v1 offline scheduler requires checkpoint action_horizon metadata")
        if self._memory_context.action_horizon != int(checkpoint_horizon):
            raise ValueError(
                "memory_config action_horizon="
                f"{self._memory_context.action_horizon} does not match checkpoint action_horizon="
                f"{checkpoint_horizon}"
            )
        if self._move_steps != self._memory_context.execution_rows:
            logger.warning(
                "memory_config execution.rows=%d overrides scheduler move_steps=%d",
                self._memory_context.execution_rows,
                self._move_steps,
            )
            self._move_steps = self._memory_context.execution_rows
        if self._latency_step + self._move_steps > self._memory_context.action_horizon:
            raise ValueError(
                "Memory v1 requires latency_step + execution.rows <= action_horizon; "
                f"got {self._latency_step} + {self._move_steps} > {self._memory_context.action_horizon}"
            )
        if self._memory_context.requires_execution_progress:
            self._configure_memory_execution_progress()
        self._memory_spec = None
        self._has_memory = self._memory_context.has_fields
        self._memory_representation = self._memory_context.spec.representation
        self._memory_input_state_dim = self._memory_context.spec.robot_dim
        required_state_dim = self._slave_dim if self._s2m else self._master_end
        if self._memory_input_state_dim < required_state_dim:
            raise ValueError(
                "Memory v1 robot_dim cannot hold this offline scheduler's state layout: "
                f"{self._memory_input_state_dim} < {required_state_dim}"
            )
        if self._has_phase and self._phase_col >= self._memory_input_state_dim:
            raise ValueError(
                "Memory v1 robot_dim cannot hold the checkpoint phase column; "
                "use a matching robot-state transform or remove legacy key_state metadata"
            )

    def _configure_memory_execution_progress(self):
        assert self._memory_context is not None
        try:
            response = self._robot_client.call({"cmd": "get_metadata"})
        except Exception as exc:
            raise RuntimeError("Could not fetch offline controller metadata for Memory v1") from exc
        if response.get("status") != "ok":
            raise RuntimeError(f"Offline controller get_metadata failed: {response}")
        metadata = response.get("metadata")
        if not isinstance(metadata, dict):
            raise TypeError("Offline controller get_metadata response metadata must be a mapping")
        self._memory_context.configure_execution_progress(metadata)

    def _configure_robot(self):
        """Push control rate, evaluation metadata, and context sources."""
        req = {
            "cmd": "configure",
            "control_hz": self._policy_hz,
            "master_source": self._master_source,
            "phase_source": self._phase_source,
        }
        key_state = self._policy_meta.get("key_state")
        if key_state is not None:
            req["key_state"] = key_state
        memory = self._policy_meta.get("memory")
        if memory is not None:
            req["memory"] = memory
        memory_config = self._policy_meta.get("memory_config")
        if memory_config is not None:
            req["memory_config"] = memory_config
        resp = self._robot_client.call(req)
        if resp.get("status") != "ok":
            raise RuntimeError(f"Robot configure failed: {resp}")
        logger.info("Robot configured: %s", resp.get("applied"))

    # ------------------------------------------------------------------
    # Build requests (subclass interface)
    # ------------------------------------------------------------------
    def build_obs_request(self) -> Dict[str, Any]:
        memory_drain = (
            self._memory_context is not None
            and self._memory_context.waits_for_synchronous_completion
        )
        self._iter_latency = 0 if memory_drain else self._latency_step
        self._iter_master_future_count = min(self._iter_latency, self._state_future_size)
        dt = self._state_step / self._policy_hz
        history_ts = [-i * dt for i in range(self._state_history_size, 0, -1)] + [0.0]

        req = {
            "cmd": "get_obs",
            "slave_state_ts": history_ts,
            "master_state_ts": history_ts + [(i + 1) * dt for i in range(self._iter_master_future_count)],
            "image_ts": [0.0],
        }
        if self._s2m:
            req.pop("master_state_ts")
        if self._has_phase:
            # One phase per sample window (matching the training
            # pipeline): only the current frame's phase is queried.
            req["phase_ts"] = [0.0]

        if self._image_format is not None:
            req["image_format"] = self._image_format

        if not self._auto_starting:
            req["wait_condition"] = {"action_queue_remaining": self._iter_latency}

        if self._memory_context is not None:
            self._memory_context.apply_wait_condition(req)

        return req

    def build_policy_obs(self, robot_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Build (state_seq_len, state_width) state from the robot obs.

        Layout: [slave, master, ..., phase@phase_col, ..., mask@-1].
        Frames whose master is padded (not served by the robot) are
        marked with mask=1, matching the training-time random_drop
        augmentation.
        """
        if self._memory_context is not None:
            self._memory_context.observe(robot_obs)

        past_count = self._state_history_size + 1

        slave_seq = np.asarray(robot_obs["slave_state"], dtype=np.float32)
        slave_seq = np.concatenate(
            [slave_seq, np.repeat(slave_seq[-1:], self._state_future_size, axis=0)]
        )

        input_state_width = (
            self._memory_input_state_dim if self._memory_context is not None else self._state_width
        )
        state = np.zeros((self._state_seq_len, input_state_width), dtype=np.float32)
        state[:, : self._slave_dim] = slave_seq
        master_pad = 0
        if not self._s2m:
            master_seq = np.asarray(robot_obs["master_state"], dtype=np.float32)
            master_pad = self._state_seq_len - len(master_seq)
            if master_pad > 0:
                master_seq = np.concatenate(
                    [master_seq, np.repeat(master_seq[-1:], master_pad, axis=0)]
                )

            state[:, self._slave_dim : self._master_end] = master_seq

        if self._has_phase:
            # Single scalar filled into every row, matching training.
            phase = float(np.asarray(robot_obs["phase"]).reshape(-1)[0])
            state[:, self._phase_col] = phase
        if self._memory_context is None and self._memory_representation == "full_state":
            state[:, self._memory_slice] = self._dense_memory

        # Mask padded (inpainting) master frames
        if master_pad > 0 and self._memory_context is None:
            state[past_count + self._iter_master_future_count :, -1] = 1.0

        images = robot_obs["images"]
        if self._image_format is not None and self._image_format.get("encoding") == "jpeg":
            from robot_bridge.utils.image import decode_jpeg
            images = {name: decode_jpeg(data) for name, data in images.items()}

        policy_obs = {
            "images": {
                "left_wrist_view": np.asarray(images["left_wrist_view"][-1], dtype=np.uint8),
                "face_view": np.asarray(images["face_view"][-1], dtype=np.uint8),
                "right_wrist_view": np.asarray(images["right_wrist_view"][-1], dtype=np.uint8),
            },
            "prompt": robot_obs.get("prompt") or self._default_prompt,
            "state": state[0] if self._s2m else state,
        }
        if self._memory_context is not None:
            self._memory_context.add_inputs(policy_obs)
        elif self._memory_ids is not None:
            policy_obs["key_state_input_ids"] = self._memory_ids.copy()
        return policy_obs

    def build_act_request(self, policy_result: Dict[str, Any], robot_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Extract master (+phase) predictions; no interpolation.

        The first latency_step predictions are skipped (they "execute
        during inference"); with latency_step = 0 nothing is skipped.
        """
        if self._pending_memory_prediction is not None:
            prediction, _, _, _ = self._pending_memory_prediction
            assert self._memory_context is not None
            self._memory_context.discard_prediction(prediction, "superseded before execute")
        self._pending_memory_prediction = None
        self._pending_feedback = None
        feedback = {}
        actions = np.asarray(policy_result["actions"], dtype=np.float32)

        if actions.ndim != 2:
            raise ValueError(f"Policy returned actions with shape {actions.shape}, expected (rows, columns)")

        # New-schema transforms return robot actions separately from the
        # decoded semantic IDs.  Legacy branches below keep their established
        # dense-tail / key-state wire contracts.
        if (
            self._memory_context is not None
            and actions.shape[-1] != self._memory_context.spec.robot_dim
        ):
            raise ValueError(
                "Memory v1 actions must contain only the declared robot width "
                f"{self._memory_context.spec.robot_dim}, got {actions.shape[-1]}"
            )
        if self._memory_context is None and self._memory_representation == "full_state":
            if actions.shape[1] < self._memory_slice.stop:
                raise ValueError(
                    f"Full-state actions width {actions.shape[1]} does not contain {self._memory_slice}"
                )
            feedback["dense_memory"] = np.array(actions[0, self._memory_slice], dtype=np.float32, copy=True)
        elif self._memory_ids is not None:
            if "key_state_prediction" not in policy_result:
                raise ValueError("Serial-memory policy response is missing key_state_prediction")
            predicted = np.asarray(policy_result["key_state_prediction"], dtype=np.int32)
            if predicted.shape != self._memory_ids.shape:
                raise ValueError(
                    f"key_state_prediction shape {predicted.shape} does not match memory {self._memory_ids.shape}"
                )
            feedback["memory_ids"] = predicted.copy()

        start = self._iter_latency
        end = start + self._move_steps
        if end > len(actions):
            raise ValueError(
                f"Policy returned {len(actions)} action rows, but this iteration needs rows [0, {end})"
            )
        lo, hi = self._action_range
        if self._s2m and actions.shape[1] != self._policy_meta["action_dim"]:
            raise ValueError("S2M action width does not match checkpoint metadata")
        master_actions = actions[start:end, lo:hi]

        exec_actions: Dict[str, Any] = {"arms": master_actions}
        if self._has_phase:
            exec_actions["phase"] = actions[start:end, self._phase_col]

        memory_prediction = None
        if self._memory_context is not None and self._memory_context.requires_prediction:
            # Decode exactly once: this object drives both feedback lifecycle
            # and the evaluation-only payload sent to the offline controller.
            memory_prediction = self._memory_context.decode_prediction(policy_result)
            self._pending_memory_prediction = (
                memory_prediction,
                robot_obs,
                tuple(range(start, end)),
                (1,) * self._move_steps,
            )

        if self._s2m and self._memory_context is None:
            # Evaluation payload never becomes model input or robot arms.
            exec_actions["prediction_target_indices"] = (
                int(robot_obs["offline_target_index"]) + np.arange(start, min(end, len(actions)))
            )
            exec_actions["query_target_index"] = int(robot_obs["offline_target_index"])
            exec_actions["memory_prediction"] = (
                actions[start:end, self._memory_slice].copy()
                if self._dense_memory is not None else feedback["memory_ids"][None, :]
            )
        if self._s2m and memory_prediction is not None:
            exec_actions["memory_prediction_ids"] = memory_prediction.selected_ids.copy()
            exec_actions["memory_query_target_index"] = int(robot_obs["offline_target_index"])
            exec_actions["memory_model_rows"] = np.arange(start, end, dtype=np.int64)
        self._pending_feedback = feedback

        return {
            "cmd": "execute",
            "actions": exec_actions,
            "blocking": False,
        }

    def after_execute(self, act_req: Dict[str, Any]):
        """Commit query feedback only after the robot accepts the chunk."""
        feedback = self._pending_feedback
        self._pending_feedback = None
        pending_memory = self._pending_memory_prediction
        self._pending_memory_prediction = None
        if feedback is None:
            if pending_memory is not None:
                assert self._memory_context is not None
                self._memory_context.discard_prediction(pending_memory[0], "missing execute feedback")
            return
        if self._memory_context is not None and self._memory_context.requires_prediction:
            if pending_memory is None:
                raise RuntimeError("Missing Memory v1 prediction for accepted offline chunk")
            prediction, source_obs, rows, commands_per_row = pending_memory
            self._memory_context.accept(
                prediction,
                executed_rows=rows,
                commands_per_row=commands_per_row,
                robot_obs=source_obs,
            )
        if "dense_memory" in feedback:
            self._dense_memory = feedback["dense_memory"]
        if "memory_ids" in feedback:
            self._memory_ids = feedback["memory_ids"]
        self._auto_starting = False

    def get_status(self) -> Dict[str, Any]:
        status = super().get_status()
        status.update({
            "move_steps": self._move_steps,
            "memory_representation": self._memory_representation,
            "memory": None if self._memory_context is None else self._memory_context.status(),
            "memory_diagnostics": (
                None if self._memory_context is None else self._memory_context.diagnostics()
            ),
        })
        return status
