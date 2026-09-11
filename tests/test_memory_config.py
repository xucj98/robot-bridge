import copy
import json
import random

import numpy as np
import pytest

from robot_bridge.memory_config import EpisodeMemoryData, MemoryConfigError, load_memory_config


PHASES = ["wash_1", "wash_2", "wash_3", "wash_4", "wash_5"]
DRAWERS = ["unknown", "left", "right"]


def _fields():
    return [
        {
            "name": "phase",
            "domain": {"kind": "categorical", "values": PHASES},
            "initial": "wash_1",
            "reference": {"kind": "series", "key": "phase"},
        },
        {
            "name": "drawer_side",
            "domain": {"kind": "categorical", "values": DRAWERS},
            "initial": "unknown",
            "reference": {"kind": "series", "key": "drawer_side"},
        },
    ]


def _config(
    *,
    fields=None,
    representation="joint_dense",
    lags=None,
    initial_inputs=(),
    decoders=None,
    phase_validity=None,
    phase_reduction=None,
    horizon=50,
    rows=30,
    dimensions=True,
):
    fields = _fields() if fields is None else copy.deepcopy(fields)
    names = [field["name"] for field in fields]
    layout = "action_rows" if representation == "joint_dense" else "query"
    train, infer, targets = {}, {}, {}
    for name in names:
        if name in initial_inputs:
            train[name] = {"source": "initial"}
            infer[name] = {"source": "initial"}
        else:
            time = {"anchor": "query", "offset": 0, "stride": 0}
            if lags:
                time["lag"] = next(iter(lags))
            train[name] = {"time": time, "mask": {"kind": "none"}}
            infer[name] = {"source": "cache"}
        targets[name] = {
            "anchor": "query",
            "offset": 1 if layout == "action_rows" else 0,
            "stride": 1 if layout == "action_rows" else 0,
        }
    if phase_validity is not None and "phase" in targets:
        targets["phase"]["validity"] = phase_validity
    if phase_reduction is not None and "phase" in targets:
        targets["phase"]["loss_reduction"] = phase_reduction
    representation_config = {
        "kind": representation,
        "encoding": {name: "one_hot" if representation == "joint_dense" else "token" for name in names},
        "normalization": "model_config",
        "loss": {"kind": "joint_action" if representation == "joint_dense" else "cross_entropy", "weight": 1.0},
    }
    if dimensions:
        representation_config.update({"robot_dim": 2, "padded_dim": 16})
    if representation == "serial_token":
        representation_config["current_condition"] = {"train": "reference", "infer": "selected"}
    return {
        "schema_version": 1,
        "id": "wash_memory",
        "memory": fields,
        "protocol": {
            "lags": {} if lags is None else lags,
            "input": {"train": train, "infer": infer},
            "target": {"layout": layout, "fields": targets},
            "representation": representation_config,
            "action": {
                "horizon": horizon,
                "robot_target": {"key": "robot", "time": {"anchor": "query", "offset": 1, "stride": 1}},
                "boundary": {"kind": "preserve"},
                "tail": "clamp",
            },
            "execution": {"rows": rows, "completion": "synchronous_rows"},
            "feedback": {"decoders": {} if decoders is None else decoders, "updates": {}, "reset": "episode_started"},
        },
        "record": {"results": [{"source_only": True}]},
    }


def _episode(length=60):
    return EpisodeMemoryData(
        series={
            "phase": [PHASES[index % len(PHASES)] for index in range(length)],
            "drawer_side": [DRAWERS[index % len(DRAWERS)] for index in range(length)],
            "robot": [np.asarray([index, index + 0.5], dtype=np.float32) for index in range(length)],
        }
    )


def _public_mask():
    return {
        "kind": "all_in_bounds",
        "times": [
            {"anchor": "query", "offset": 1, "stride": 1},
            {"anchor": "query", "offset": 30, "stride": 0},
        ],
    }


def test_metadata_round_trips_without_record_or_compatibility_aliases():
    resolved = load_memory_config(_config())
    metadata = resolved.to_dict()

    assert metadata["schema_version"] == 1
    assert "record" not in metadata
    assert "model_spec" not in metadata
    assert load_memory_config(json.loads(json.dumps(metadata))).to_dict() == metadata
    assert not hasattr(resolved, "model_spec")
    assert not hasattr(resolved, "build_training_sample")
    assert not hasattr(resolved, "validate_first_batch_protocol")
    spec = resolved.compile_model_spec()
    assert not hasattr(spec, "to_dict")
    assert not hasattr(spec, "pi0_kwargs")


def test_yaml_duplicate_keys_fail_before_schema_validation(tmp_path):
    path = tmp_path / "duplicate.yaml"
    path.write_text("schema_version: 1\nid: one\nid: two\n", encoding="utf-8")

    with pytest.raises(MemoryConfigError, match="duplicate YAML key"):
        load_memory_config(path)


def test_dense_helpers_preserve_yaml_order_and_default_wash_phase_is_unconstrained():
    spec = load_memory_config(_config()).compile_model_spec()

    assert spec.field_names == ("phase", "drawer_side")
    assert spec.field_values == (tuple(PHASES), tuple(DRAWERS))
    assert spec.initial_values == ("wash_1", "unknown")
    assert spec.dense_offsets == ((2, 7), (7, 10))
    np.testing.assert_array_equal(spec.encode_dense_ids(np.asarray([[4, 2]]))[0], [0, 0, 0, 0, 1, 0, 0, 1])
    np.testing.assert_array_equal(spec.decode_ids(np.asarray([[4, 2]])), [["wash_5", "right"]])

    actions = np.zeros((1, 16), dtype=np.float32)
    actions[0, 6], actions[0, 9] = 10.0, 9.0
    np.testing.assert_array_equal(spec.decode_dense_actions(actions, np.asarray([0, 0])), [[4, 2]])


def test_dense_and_serial_share_the_same_declared_field_vocabularies():
    dense = load_memory_config(_config()).compile_model_spec()
    serial = load_memory_config(_config(representation="serial_token")).compile_model_spec()

    assert dense.field_names == serial.field_names == ("phase", "drawer_side")
    assert dense.field_values == serial.field_values == (tuple(PHASES), tuple(DRAWERS))
    assert dense.initial_ids == serial.initial_ids == (0, 0)


def test_explicit_ordered_and_conditional_decoders_are_the_only_constraints():
    ordered = load_memory_config(
        _config(decoders={"phase": {"kind": "ordered_step", "max_advance": 1}})
    ).compile_model_spec()
    actions = np.zeros((1, 16), dtype=np.float32)
    actions[0, 6], actions[0, 3] = 10.0, 1.0
    assert ordered.decode_dense_actions(actions, np.asarray([0, 0]))[0, 0] == 1

    fields = [
        {
            "name": "phase",
            "domain": {"kind": "categorical", "values": ["move", "press"]},
            "initial": "move",
            "reference": {"kind": "series", "key": "phase"},
        },
        {
            "name": "button",
            "domain": {"kind": "categorical", "values": ["NA", "unconfirmed", "confirmed"]},
            "initial": "NA",
            "reference": {"kind": "series", "key": "drawer_side"},
        },
    ]
    decoders = {
        "button": {
            "kind": "conditional",
            "cases": [
                {
                    "when": {"previous": {"button": "NA"}, "selected": {"phase": "press"}},
                    "allow": ["unconfirmed"],
                }
            ],
            "otherwise": ["NA"],
        }
    }
    serial = load_memory_config(
        _config(fields=fields, representation="serial_token", decoders=decoders)
    ).compile_model_spec()
    np.testing.assert_array_equal(serial.decode_token_logits([[0, 9, 0], [0, 1, 20]], [0, 0]), [1, 1])


def test_named_lag_is_shared_and_initial_inputs_keep_supervision_without_feedback():
    lagged = load_memory_config(_config(lags={"previous": {"min": 2, "max": 2}}))
    sample = lagged.make_training_sample(_episode(), 4, random.Random(3))

    assert sample.lag_draws == {"previous": 2}
    np.testing.assert_array_equal(sample.input_ids, [2, 2])

    auxiliary = load_memory_config(_config(initial_inputs={"phase", "drawer_side"}))
    sample = auxiliary.make_training_sample(_episode(), 4)
    np.testing.assert_array_equal(sample.input_ids, [0, 0])
    assert sample.target_mask.all()
    assert auxiliary.compile_model_spec().feedback["updates"] == {}


def test_availability_uses_initial_and_zeroes_only_missing_memory_ground_truth():
    resolved = load_memory_config(_config(phase_validity=_public_mask(), phase_reduction="fixed_horizon"))
    source = _episode()
    phase = list(source.series["phase"])
    availability = np.ones(60, dtype=np.bool_)
    availability[[4, 5, 59]] = False  # Interior input/target and the annotated tail are absent.
    for index in (4, 5, 59):
        phase[index] = "not_ground_truth"
    episode = EpisodeMemoryData(series={**source.series, "phase": phase}, availability={"phase": availability})

    interior = resolved.make_training_sample(episode, 4)
    assert interior.input_ids[0] == 0
    assert not interior.target_mask[0, 0]
    assert interior.target_ids[0, 0] == 0
    np.testing.assert_array_equal(interior.target_dense[0, :5], 0.0)
    np.testing.assert_array_equal(interior.dense_actions[0, 2:7], 0.0)
    np.testing.assert_array_equal(interior.action_loss_weights[0, 2:7], 0.0)
    assert interior.target_mask[0, 1]
    assert interior.action_loss_weights[:, :2].all()

    tail = resolved.make_training_sample(episode, 29)
    assert tail.target_mask[:29, 0].all()
    assert not tail.target_mask[29:, 0].any()
    np.testing.assert_array_equal(tail.target_dense[29:, :5], 0.0)
    assert tail.action_loss_weights[:, :2].all()

    with pytest.raises(MemoryConfigError, match="equal-length bool arrays"):
        resolved.make_training_sample(
            EpisodeMemoryData(series=source.series, availability={"phase": np.ones(59, dtype=np.bool_)}), 4
        )


@pytest.mark.parametrize("representation", ["joint_dense", "serial_token"])
def test_availability_checks_clamped_source_for_dense_and_query_targets(representation):
    config = _config(representation=representation, horizon=4, rows=2)
    config["protocol"]["target"]["fields"]["phase"]["offset"] = 1
    resolved = load_memory_config(config)
    episode = _episode(length=2)
    omitted = resolved.make_training_sample(episode, 1)
    explicit = resolved.make_training_sample(
        EpisodeMemoryData(series=episode.series, availability={"phase": [True, True]}), 1
    )
    assert explicit.target_mask.all()
    np.testing.assert_array_equal(explicit.target_ids[:, 0], 1)
    for name in ("input_ids", "target_ids", "target_mask", "dense_actions", "action_loss_mask", "action_loss_weights"):
        np.testing.assert_array_equal(getattr(explicit, name), getattr(omitted, name))

    missing = resolved.make_training_sample(
        EpisodeMemoryData(
            series={**episode.series, "phase": [PHASES[0], "not_ground_truth"]},
            availability={"phase": [True, False]},
        ),
        1,
    )
    assert missing.input_ids[0] == 0
    np.testing.assert_array_equal(missing.target_ids[:, 0], 0)
    assert not missing.target_mask[:, 0].any()
    assert missing.target_mask[:, 1].all()
    np.testing.assert_array_equal(missing.robot_targets, omitted.robot_targets)
    assert missing.action_loss_weights[:, :2].all()
    if representation == "joint_dense":
        np.testing.assert_array_equal(explicit.target_dense, omitted.target_dense)
        np.testing.assert_array_equal(missing.target_dense[:, :5], 0.0)
        np.testing.assert_array_equal(missing.dense_actions[:, 2:7], 0.0)
        assert not missing.action_loss_weights[:, 2:7].any()
        assert missing.action_loss_weights[:, 7:10].all()

    with pytest.raises(MemoryConfigError, match="missing 'phase'"):
        resolved.make_training_sample(
            EpisodeMemoryData(series={"robot": episode.series["robot"]}, availability={"phase": [False, False]}), 1
        )


@pytest.mark.parametrize("horizon", [4, 50])
def test_feedback_index_is_bounded_by_horizon_at_load(horizon):
    config = _config(horizon=horizon, rows=2)
    update = {"source": "selected", "event": "chunk_completed", "frequency": "every"}
    config["protocol"]["feedback"]["updates"]["phase"] = update
    for index in (0, horizon - 1):
        update["row"] = {"kind": "index", "value": index}
        spec = load_memory_config(config).compile_model_spec()
        assert spec.feedback["updates"]["phase"]["row"]["value"] == index
    for index in (-1, horizon, horizon + 1):
        update["row"] = {"kind": "index", "value": index}
        with pytest.raises(MemoryConfigError, match="feedback row"):
            load_memory_config(config)


def test_empty_memory_is_a_distinct_dense_baseline():
    resolved = load_memory_config(_config(fields=[]))
    sample = resolved.make_training_sample(EpisodeMemoryData(series={"robot": _episode().series["robot"]}), 4)

    assert resolved.field_names == ()
    assert sample.input_ids.shape == (0,)
    assert sample.target_ids.shape == (50, 0)
    assert sample.input_dense.shape == (0,)
    assert sample.target_dense.shape == (50, 0)
    assert sample.action_loss_weights[:, :2].all()
    assert not sample.action_loss_weights[:, 2:].any()


@pytest.mark.parametrize("explicit_availability", [False, True])
def test_p2_public_mask_zeroes_invalid_dense_targets_but_not_robot_or_other_field_weights(explicit_availability):
    episode = _episode(length=50)
    if explicit_availability:
        episode = EpisodeMemoryData(series=episode.series, availability={"phase": np.ones(50, dtype=np.bool_)})
    sample = load_memory_config(
        _config(phase_validity=_public_mask(), phase_reduction="fixed_horizon")
    ).make_training_sample(episode, 0)

    assert sample.target_mask[:, 0].sum() == 49
    assert sample.target_ids[-1, 0] == 0
    assert not sample.target_mask[-1, 0]
    np.testing.assert_array_equal(sample.target_dense[-1, :5], 0.0)
    np.testing.assert_array_equal(sample.dense_actions[-1, 2:7], 0.0)
    np.testing.assert_array_equal(sample.action_loss_weights[-1, 2:7], 0.0)
    assert sample.action_loss_weights[:, 2:7].sum() == 49 * 5
    assert sample.action_loss_weights[:, 2:7].sum() / 5 / 50 == pytest.approx(49 / 50)
    assert sample.action_loss_weights[:, 7:10].all()
    assert sample.action_loss_weights[:, :2].all()
    np.testing.assert_array_equal(sample.robot_targets[-1], [49.0, 49.5])


@pytest.mark.parametrize("explicit_availability", [False, True])
def test_p2_all_invalid_phase_has_zero_vectors_and_preserves_other_losses(explicit_availability):
    episode = _episode(length=20)
    if explicit_availability:
        episode = EpisodeMemoryData(series=episode.series, availability={"phase": np.ones(20, dtype=np.bool_)})
    sample = load_memory_config(
        _config(phase_validity=_public_mask(), phase_reduction="fixed_horizon")
    ).make_training_sample(episode, 0)

    assert not sample.target_mask[:, 0].any()
    np.testing.assert_array_equal(sample.target_dense[:, :5], 0.0)
    assert not sample.action_loss_weights[:, 2:7].any()
    assert sample.target_mask[:, 1].all()
    assert sample.action_loss_weights[:, 7:10].all()
    assert sample.action_loss_weights[:, :2].all()


def test_omitted_dimensions_bind_from_data_and_model_without_assuming_robot_width():
    resolved = load_memory_config(_config(dimensions=False))
    sample = resolved.make_training_sample(_episode(), 4)
    spec = resolved.compile_model_spec(type("Model", (), {"action_dim": 12})(), robot_dim=2)

    assert sample.dense_actions.shape == (50, 10)
    assert spec.robot_dim == 2
    assert spec.padded_dim == 12
    resolved.validate_model_dimensions(2, 12)

    declared = load_memory_config(_config())
    with pytest.raises(MemoryConfigError, match="robot_dim"):
        declared.make_training_sample(
            EpisodeMemoryData(series={**_episode().series, "robot": [np.zeros(3, dtype=np.float32)] * 60}), 4
        )


def test_rejects_unsupported_paths_future_input_and_horizon_specific_aliases():
    scalar = _config()
    scalar["memory"][0]["domain"] = {"kind": "scalar"}
    with pytest.raises(MemoryConfigError, match="categorical"):
        load_memory_config(scalar)

    parallel = _config()
    parallel["protocol"]["representation"]["kind"] = "parallel_token"
    with pytest.raises(MemoryConfigError, match="joint_dense"):
        load_memory_config(parallel)

    future = _config()
    future["protocol"]["input"]["train"]["phase"]["time"]["offset"] = 1
    with pytest.raises(MemoryConfigError, match="future"):
        load_memory_config(future)

    short = load_memory_config(_config(horizon=7, rows=3))
    assert short.make_training_sample(_episode(), 4).dense_actions.shape[0] == 7
