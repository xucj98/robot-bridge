"""CPU regressions for the OpenPI Memory v1 policy-transform boundary.

Run this module from the task OpenPI environment.  It uses the registered
RMBench configs, real tokenizer and transform chain, and ``MemoryContext``.
Only model sampling is replaced with small deterministic CPU models.
"""

from __future__ import annotations

import copy
import dataclasses
from typing import Any

import numpy as np
import pytest

pytest.importorskip("openpi", reason="requires the task OpenPI CPU environment")

import jax.numpy as jnp
from openpi import transforms
from openpi.models import tokenizer
from openpi.policies import policy as policy_module
from openpi.shared import nnx_utils
from openpi.training import config

from robot_bridge.scheduler.memory_context import MemoryContext

_ROBOT_DIM = 14
_PROGRESS_CAPABILITIES = {
    "capabilities": {
        "execution_progress": {
            "observation": "execution_progress",
            "completed": "completed",
            "queued": "queued",
            "unit": "policy_rows",
        }
    }
}


def _full_config(fields: tuple[str, ...] | None) -> config.TrainConfig:
    """Select fields from the registered full config without recreating a schema."""

    train_config = config.get_config("pi05_rmbench_rearrange_blocks_full_t_plus_1")
    if fields is None:
        return train_config
    selected = set(fields)
    schema = copy.deepcopy(train_config.memory_config)
    assert schema is not None
    protocol = schema["protocol"]
    schema["memory"] = [field for field in schema["memory"] if field["name"] in selected]
    for mapping in (
        protocol["input"]["train"],
        protocol["input"]["infer"],
        protocol["target"]["fields"],
        protocol["representation"]["encoding"],
        protocol["feedback"]["decoders"],
        protocol["feedback"]["updates"],
    ):
        for name in tuple(mapping):
            if name not in selected:
                del mapping[name]
    bindings = train_config.memory_bindings
    assert bindings is not None
    return dataclasses.replace(
        train_config,
        memory_config=schema,
        memory_bindings=dataclasses.replace(
            bindings,
            series={
                name: value
                for name, value in bindings.series.items()
                if name == "robot_action_target" or name in selected
            },
            availability={name: value for name, value in bindings.availability.items() if name in selected},
        ),
    )


def _data_and_context(train_config: config.TrainConfig):
    data_config = train_config.create_data_config(training=False)
    context = MemoryContext.from_checkpoint_metadata(
        {"memory_config": train_config.memory_config},
        robot_dim=_ROBOT_DIM,
        padded_dim=train_config.model.action_dim,
    )
    assert context is not None
    # OpenPI owns ``openpi_client.MemoryModelSpec`` while the bridge keeps a
    # deliberately local parser/runtime copy.  They are distinct dataclass
    # types in a real three-worktree run, so compare their canonical fields
    # rather than Python class identity.
    assert dataclasses.asdict(data_config.memory_model_spec) == dataclasses.asdict(context.spec)
    context.configure_execution_progress(_PROGRESS_CAPABILITIES)
    return data_config, context


def _policy(train_config: config.TrainConfig, data_config, model):
    """Mirror the policy factory's real transform order around a cheap model."""

    return policy_module.Policy(
        model,
        transforms=(
            *data_config.repack_transforms.inputs,
            transforms.InjectDefaultPrompt(None),
            *data_config.data_transforms.inputs,
            transforms.Normalize(
                data_config.norm_stats,
                use_quantiles=data_config.use_quantile_norm,
                clip_quantiles=data_config.clip_quantiles,
            ),
            *data_config.model_transforms.inputs,
        ),
        output_transforms=(
            *data_config.model_transforms.outputs,
            transforms.Unnormalize(data_config.norm_stats, use_quantiles=data_config.use_quantile_norm),
            *data_config.data_transforms.outputs,
            *data_config.repack_transforms.outputs,
        ),
        metadata={"memory_config": train_config.memory_config},
    )


def _request() -> dict[str, Any]:
    image = np.zeros((3, 4, 4), dtype=np.uint8)
    return {
        "state": np.linspace(-0.5, 0.5, _ROBOT_DIM, dtype=np.float32),
        "images": {"cam_high": image, "cam_left_wrist": image, "cam_right_wrist": image},
        "prompt": "rearrange the blocks",
    }


def _selected_rows(context: MemoryContext) -> np.ndarray:
    return np.asarray(
        [
            [(row + field) % len(values) for field, values in enumerate(context.spec.field_values)]
            for row in range(context.action_horizon)
        ],
        dtype=np.int32,
    )


def _noninitial_ids(context: MemoryContext) -> np.ndarray:
    return np.asarray(
        [(initial + 1) % len(values) for initial, values in zip(context.spec.initial_ids, context.spec.field_values)],
        dtype=np.int32,
    )


class _FullModel:
    key_state_token_mode = "disabled"

    def __init__(self, context: MemoryContext, selected_ids: np.ndarray):
        self.action_horizon = context.action_horizon
        self._context = context
        self._selected_ids = selected_ids
        self.observations = []

    def sample_actions(self, _rng, observation, **_kwargs):
        self.observations.append(observation)
        actions = np.zeros((1, self.action_horizon, self._context.spec.padded_dim), dtype=np.float32)
        actions[0, :, _ROBOT_DIM : _ROBOT_DIM + self._context.spec.dense_memory_dim] = self._context.spec.encode_dense_ids(
            self._selected_ids
        )
        return jnp.asarray(actions)


@pytest.mark.parametrize("fields", [("phase",), None], ids=("single_field", "multiple_fields"))
def test_full_transform_uses_cache_and_consumes_model_row_30(monkeypatch, fields):
    monkeypatch.setattr(nnx_utils, "module_jit", lambda function: function)
    train_config = _full_config(fields)
    data_config, context = _data_and_context(train_config)
    prompt_transform = next(item for item in data_config.model_transforms.inputs if isinstance(item, transforms.TokenizePrompt))
    assert isinstance(prompt_transform.tokenizer, tokenizer.PaligemmaTokenizer)

    selected_ids = _selected_rows(context)
    model = _FullModel(context, selected_ids)
    policy = _policy(train_config, data_config, model)
    initial = _request()
    context.add_inputs(initial)
    policy.infer(initial)

    cached_ids = _noninitial_ids(context)
    for name, value in zip(context.spec.field_names, cached_ids, strict=True):
        context.set_value(name, int(value))
    cached = _request()
    context.add_inputs(cached)
    result = policy.infer(cached)

    np.testing.assert_array_equal(cached["memory_input_ids"], cached_ids)
    assert not np.array_equal(model.observations[0].tokenized_prompt, model.observations[1].tokenized_prompt)
    assert result["actions"].shape == (context.action_horizon, _ROBOT_DIM)
    np.testing.assert_array_equal(result["memory_prediction_ids"], selected_ids)

    prediction = context.decode_prediction(result)
    context.accept(
        prediction,
        executed_rows=range(context.execution_rows),
        commands_per_row=(1,) * context.execution_rows,
        robot_obs={"execution_progress": {"completed": 0, "queued": 0}},
    )
    context.observe({"execution_progress": {"completed": context.execution_rows, "queued": 0}})
    np.testing.assert_array_equal(context.input_ids(), selected_ids[29])
    update = context.diagnostics()["traces"][-1]["updates"][-1]
    assert update["actual_k"] == 30
    for field in update["fields"].values():
        assert field["model_index"] == 29
        assert field["row_number"] == 30


@pytest.mark.parametrize(
    "config_name",
    [
        "pi05_rmbench_rearrange_blocks_full_initial",
        "pi05_rmbench_put_back_block_full_initial",
    ],
)
def test_full_initial_transform_keeps_initial_input_after_feedback(monkeypatch, config_name):
    """The U control retains full outputs but never feeds cache back as input."""

    monkeypatch.setattr(nnx_utils, "module_jit", lambda function: function)
    train_config = config.get_config(config_name)
    data_config, context = _data_and_context(train_config)
    initial_ids = np.asarray(context.spec.initial_ids, dtype=np.int32)
    selected_ids = _selected_rows(context)
    model = _FullModel(context, selected_ids)
    policy = _policy(train_config, data_config, model)

    first_request = _request()
    context.add_inputs(first_request)
    np.testing.assert_array_equal(first_request["memory_input_ids"], initial_ids)
    first_result = policy.infer(first_request)
    assert first_result["actions"].shape == (context.action_horizon, _ROBOT_DIM)
    np.testing.assert_array_equal(first_result["memory_prediction_ids"], selected_ids)

    prediction = context.decode_prediction(first_result)
    context.accept(
        prediction,
        executed_rows=range(context.execution_rows),
        commands_per_row=(1,) * context.execution_rows,
        robot_obs={"execution_progress": {"completed": 0, "queued": 0}},
    )
    context.observe({"execution_progress": {"completed": context.execution_rows, "queued": 0}})
    cached_values = np.asarray([field["value"] for field in context.status()["fields"]], dtype=np.int32)
    np.testing.assert_array_equal(cached_values, selected_ids[29])

    second_request = _request()
    context.add_inputs(second_request)
    np.testing.assert_array_equal(second_request["memory_input_ids"], initial_ids)
    second_result = policy.infer(second_request)
    assert second_result["actions"].shape == (context.action_horizon, _ROBOT_DIM)
    np.testing.assert_array_equal(second_result["memory_prediction_ids"], selected_ids)
    np.testing.assert_array_equal(model.observations[0].tokenized_prompt, model.observations[1].tokenized_prompt)


def test_serial_feedback_is_the_action_conditioned_id(monkeypatch):
    monkeypatch.setattr(nnx_utils, "module_jit", lambda function: function)
    train_config = config.get_config("pi05_rmbench_rearrange_blocks_serial_lag30")
    data_config, context = _data_and_context(train_config)
    conditioned_ids = _noninitial_ids(context)
    for name, value in zip(context.spec.field_names, conditioned_ids, strict=True):
        context.set_value(name, int(value))

    class SerialModel:
        action_horizon = context.action_horizon
        key_state_token_mode = "serial"

        def sample_actions(self, *_args, **_kwargs):
            raise AssertionError("serial policy must use sample_actions_with_key_state")

        def sample_actions_with_key_state(self, _rng, observation, **_kwargs):
            self.input_ids = np.asarray(observation.key_state_input_ids)
            logits = np.zeros((1, len(context.spec.field_names), 4), dtype=np.float32)
            logits[..., 1] = 1.0
            return (
                jnp.zeros((1, self.action_horizon, context.spec.padded_dim), dtype=jnp.float32),
                jnp.zeros((1, len(context.spec.field_names)), dtype=jnp.int32),
                jnp.asarray(logits),
            )

    model = SerialModel()
    request = _request()
    context.add_inputs(request)
    result = _policy(train_config, data_config, model).infer(request)

    np.testing.assert_array_equal(model.input_ids, conditioned_ids[None, :])
    np.testing.assert_array_equal(result["memory_prediction_ids"], [[0, 0, 0]])
    assert np.all(np.argmax(result["key_state_logits"], axis=-1) != result["memory_prediction_ids"][0])
    prediction = context.decode_prediction(result)
    np.testing.assert_array_equal(prediction.previous_ids, conditioned_ids)
    np.testing.assert_array_equal(context.input_ids(), [0, 0, 0])


def test_no_memory_config_has_no_request_or_response_wire_field(monkeypatch):
    monkeypatch.setattr(nnx_utils, "module_jit", lambda function: function)
    train_config = config.get_config("pi05_rmbench_rearrange_blocks_no_memory")
    data_config, context = _data_and_context(train_config)

    request = _request()
    context.add_inputs(request)
    result = _policy(
        train_config,
        data_config,
        _FullModel(context, np.empty((context.action_horizon, 0), dtype=np.int32)),
    ).infer(request)
    assert "memory_input_ids" not in request
    assert result["actions"].shape == (context.action_horizon, _ROBOT_DIM)
    assert "memory_prediction_ids" not in result
