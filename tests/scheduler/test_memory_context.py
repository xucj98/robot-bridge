"""Memory v1 lifecycle tests independent of any robot transport."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import numpy as np
import pytest

from robot_bridge.robot.controllers.execution_progress import ExecutionProgressTracker
from robot_bridge.scheduler.memory_context import MemoryContext

_PHASES = ["observe", "move", "press"]
_SIDES = ["unknown", "left", "right"]
_HORIZON = 50
_ROWS = 30


def _config(
    *,
    representation: str = "joint_dense",
    completion: str = "synchronous_rows",
    updates: dict | None = None,
    infer_sources: dict[str, dict] | None = None,
) -> dict:
    """Return a small, real Memory v1 configuration."""

    names = ("phase", "side")
    layout = "action_rows" if representation == "joint_dense" else "query"
    infer = {name: {"source": "cache"} for name in names}
    if infer_sources is not None:
        infer.update(infer_sources)
    target = {
        name: {
            "anchor": "query",
            "offset": 1 if layout == "action_rows" else 0,
            "stride": 1 if layout == "action_rows" else 0,
        }
        for name in names
    }
    if representation == "joint_dense":
        representation_config = {
            "kind": "joint_dense",
            "encoding": {name: "one_hot" for name in names},
            "robot_dim": 2,
            "padded_dim": 16,
            "normalization": "model_config",
            "loss": {"kind": "joint_action", "weight": 1.0},
        }
    else:
        representation_config = {
            "kind": "serial_token",
            "encoding": {name: "token" for name in names},
            "robot_dim": 2,
            "padded_dim": 16,
            "normalization": "model_config",
            "loss": {"kind": "cross_entropy", "weight": 1.0},
            "current_condition": {"train": "reference", "infer": "selected"},
        }
    return {
        "schema_version": 1,
        "id": "scheduler_memory_test",
        "memory": [
            {
                "name": "phase",
                "domain": {"kind": "categorical", "values": _PHASES},
                "initial": "observe",
                "reference": {"kind": "series", "key": "phase"},
            },
            {
                "name": "side",
                "domain": {"kind": "categorical", "values": _SIDES},
                "initial": "unknown",
                "reference": {"kind": "series", "key": "side"},
            },
        ],
        "protocol": {
            "lags": {},
            "input": {
                "train": {
                    name: {
                        "time": {"anchor": "query", "offset": 0, "stride": 0},
                        "mask": {"kind": "none"},
                    }
                    for name in names
                },
                "infer": infer,
            },
            "target": {"layout": layout, "fields": target},
            "representation": representation_config,
            "action": {
                "horizon": _HORIZON,
                "robot_target": {
                    "key": "robot",
                    "time": {"anchor": "query", "offset": 1, "stride": 1},
                },
                "boundary": {"kind": "preserve"},
                "tail": "clamp",
            },
            "execution": {"rows": _ROWS, "completion": completion},
            "feedback": {
                "decoders": {},
                "updates": {} if updates is None else updates,
                "reset": "episode_started",
            },
        },
    }


def _context(config: dict) -> MemoryContext:
    result = MemoryContext.from_checkpoint_metadata({"memory_config": config}, robot_dim=2, padded_dim=16)
    assert result is not None
    return result


@pytest.mark.parametrize(
    ("fixture_name", "layout", "prediction_shape"),
    [
        ("wash_full_20k_metadata.json", "action_rows", (50, 1)),
        ("wash_serial_20k_metadata.json", "query", (1, 1)),
    ],
)
def test_real_wash_metadata_builds_context_from_bridge_schema(
    fixture_name: str, layout: str, prediction_shape: tuple[int, int]
) -> None:
    """Both shipped wash metadata variants parse through the bridge schema."""

    fixture = Path(__file__).with_name("fixtures") / fixture_name
    metadata = json.loads(fixture.read_text(encoding="utf-8"))
    context = MemoryContext.from_checkpoint_metadata(
        metadata,
        robot_dim=metadata["slave_state_dim"],
        padded_dim=metadata["model_action_dim"],
    )

    assert context is not None
    assert context.spec.target_layout == layout
    assert context.action_horizon == 50
    assert context.execution_rows == 30
    assert context.prediction_shape == prediction_shape
    request: dict = {}
    context.add_inputs(request)
    np.testing.assert_array_equal(request["memory_input_ids"], [0])


def _progress(completed: int, queued: int) -> dict:
    return {"execution_progress": {"completed": completed, "queued": queued}}


def _configure_progress(context: MemoryContext, unit: str = "policy_rows") -> None:
    context.configure_execution_progress(
        {
            "capabilities": {
                "execution_progress": {
                    "observation": "execution_progress",
                    "completed": "completed",
                    "queued": "queued",
                    "unit": unit,
                }
            }
        }
    )


def _prediction_ids(context: MemoryContext) -> np.ndarray:
    """Give every model row deliberately different two-field predictions."""

    result = np.zeros((_HORIZON, len(context.spec.field_names)), dtype=np.int32)
    for row in range(_HORIZON):
        result[row, 0] = row % len(_PHASES)
        result[row, 1] = (row + 1) % len(_SIDES)
    return result


def _accept_dense(context: MemoryContext, prediction, *, commands_per_row=None) -> None:
    context.accept(
        prediction,
        executed_rows=range(_ROWS),
        commands_per_row=(1,) * _ROWS if commands_per_row is None else commands_per_row,
        robot_obs=_progress(0, 0),
    )


def _values(context: MemoryContext) -> dict[str, int]:
    return {field["name"]: field["value"] for field in context.status()["fields"]}


def test_joint_dense_encodes_semantic_cache_and_updates_multiple_fields_on_accept() -> None:
    context = _context(
        _config(
            updates={
                "phase": {
                    "source": "selected",
                    "event": "chunk_accepted",
                    "row": {"kind": "index", "value": 19},
                    "frequency": "every",
                },
                "side": {
                    "source": "selected",
                    "event": "chunk_accepted",
                    "row": {"kind": "first"},
                    "frequency": "every",
                },
            }
        )
    )
    state = np.zeros((3, 16), dtype=np.float32)
    policy_obs: dict = {}
    context.add_inputs(policy_obs)
    np.testing.assert_array_equal(policy_obs["memory_input_ids"], [0, 0])
    # The scheduler never writes categorical one-hot values into a padded
    # robot state. The policy input transform owns that encoding.
    np.testing.assert_array_equal(state, np.zeros_like(state))

    prediction = context.decode_prediction({"memory_prediction_ids": _prediction_ids(context)})
    _accept_dense(context, prediction)

    assert _values(context) == {"phase": 1, "side": 1}
    request = {"cmd": "get_obs", "wait_condition": {"action_queue_remaining": 7}}
    context.apply_wait_condition(request)
    assert request["wait_condition"] == {"action_queue_remaining": 0}


def test_serial_uses_logits_and_query_feedback_without_an_action_row() -> None:
    context = _context(
        _config(
            representation="serial_token",
            updates={
                name: {
                    "source": "selected",
                    "event": "query_selected",
                    "row": {"kind": "query"},
                    "frequency": "every",
                }
                for name in ("phase", "side")
            },
            infer_sources={"phase": {"source": "initial"}},
        )
    )
    context.set_value("side", 2)
    np.testing.assert_array_equal(context.input_ids(), [0, 2])

    # Serial policy inference returns the IDs selected by the actual action
    # conditioning path. Runtime does not re-argmax its diagnostic logits.
    prediction = context.decode_prediction(
        {"memory_prediction_ids": np.asarray([[2, 1]], dtype=np.int32)}
    )

    np.testing.assert_array_equal(prediction.selected_ids, [[2, 1]])
    assert _values(context) == {"phase": 2, "side": 1}
    trace = context.diagnostics()["traces"][-1]
    np.testing.assert_array_equal(trace["memory_input_ids"], [0, 2])
    assert trace["updates"][0]["event"] == "query_selected"
    assert trace["updates"][0]["fields"]["phase"]["row_number"] == 1


def test_full_initial_inputs_ignore_an_accepted_cache_update() -> None:
    context = _context(
        _config(
            infer_sources={name: {"source": "initial"} for name in ("phase", "side")},
            updates={
                "phase": {
                    "source": "selected",
                    "event": "chunk_accepted",
                    "row": {"kind": "first"},
                    "frequency": "every",
                },
                "side": {
                    "source": "selected",
                    "event": "chunk_accepted",
                    "row": {"kind": "first"},
                    "frequency": "every",
                },
            },
        )
    )
    prediction = context.decode_prediction({"memory_prediction_ids": _prediction_ids(context)})
    _accept_dense(context, prediction)

    assert _values(context) == {"phase": 0, "side": 1}
    request: dict = {}
    context.add_inputs(request)
    np.testing.assert_array_equal(request["memory_input_ids"], [0, 0])


def test_reference_sources_are_rejected_for_ordinary_inference() -> None:
    config = _config(
        infer_sources={
            "phase": {
                "source": "reference",
                "time": {"anchor": "query", "offset": 0, "stride": 0},
            }
        }
    )

    with pytest.raises(ValueError, match="Oracle"):
        _context(config)


def test_completion_uses_actual_policy_rows_and_records_next_consumption() -> None:
    context = _context(
        _config(
            completion="wait_condition",
            updates={
                "phase": {
                    "source": "selected",
                    "event": "action_completed",
                    "row": {"kind": "last_executed"},
                    "frequency": "every",
                },
                "side": {
                    "source": "selected",
                    "event": "chunk_completed",
                    "row": {"kind": "index", "value": 19},
                    "frequency": "every",
                },
            },
        )
    )
    _configure_progress(context)
    prediction = context.decode_prediction({"memory_prediction_ids": _prediction_ids(context)})
    _accept_dense(context, prediction)

    context.observe(_progress(20, 10))
    assert _values(context) == {"phase": 1, "side": 0}
    partial = context.diagnostics()["traces"][-1]
    assert partial["actual_k"] == 20
    assert partial["next_consumption"] == {
        "model_index": 20,
        "row_number": 21,
        "remaining_rows": 10,
        "remaining_units": 10,
    }
    assert partial["updates"][-1]["fields"]["phase"] == {
        "selector": {"kind": "last_executed"},
        "model_index": 19,
        "row_number": 20,
        "value": 1,
        "label": "move",
    }

    context.observe(_progress(30, 0))
    assert _values(context) == {"phase": 2, "side": 2}
    completed = context.diagnostics()["traces"][-1]
    assert completed["actual_k"] == 30
    assert completed["next_consumption"] is None
    assert completed["updates"][-1]["fields"]["side"] == {
        "selector": {"kind": "index", "value": 19},
        "model_index": 19,
        "row_number": 20,
        "value": 2,
        "label": "right",
    }


def test_control_command_progress_maps_each_interpolated_policy_row() -> None:
    context = _context(
        _config(
            updates={
                "phase": {
                    "source": "selected",
                    "event": "action_completed",
                    "row": {"kind": "last_executed"},
                    "frequency": "every",
                }
            }
        )
    )
    _configure_progress(context, unit="control_commands")
    prediction = context.decode_prediction({"memory_prediction_ids": _prediction_ids(context)})
    _accept_dense(context, prediction, commands_per_row=(2,) * _ROWS)

    context.observe(_progress(39, 21))
    assert _values(context)["phase"] == 0  # 19 complete policy rows → model row 18.
    context.observe(_progress(40, 20))
    assert _values(context)["phase"] == 1  # 20 complete policy rows → model row 19.


def test_control_command_prefix_handoff_maps_a_late_endpoint_to_its_model_row() -> None:
    """A real-time tick can skip commands but still reaches a later row."""

    config = _config(
        updates={
            "phase": {
                "source": "selected",
                "event": "action_completed",
                "row": {"kind": "last_executed"},
                "frequency": "every",
            }
        }
    )
    config["protocol"]["execution"]["rows"] = 3
    context = _context(config)
    _configure_progress(context, unit="control_commands")
    prediction = context.decode_prediction({"memory_prediction_ids": _prediction_ids(context)})

    tracker = ExecutionProgressTracker()
    context.accept(
        prediction,
        executed_rows=range(3),
        commands_per_row=(1, 1, 1),
        robot_obs=_progress(0, 0),
    )
    tracker.enqueue([1.0, 2.0, 3.0])
    # Only target 3 was actually handed to transport. Its successful hand-off
    # proves the executor advanced through the accepted trajectory prefix.
    assert tracker.mark_processed(3.0, 4.0)
    progress = tracker.observe(4.0)
    context.observe(_progress(progress["completed"], progress["queued"]))

    trace = context.diagnostics()["traces"][-1]
    assert trace["actual_k"] == 3
    assert trace["updates"][-1]["fields"]["phase"]["model_index"] == 2
    assert _values(context)["phase"] == 2
    assert trace["next_consumption"] is None


def test_p1_row30_baseline_and_independent_row20_selector_keep_predictions_distinct() -> None:
    last_config = _config(
        updates={
            "phase": {
                "source": "selected",
                "event": "chunk_completed",
                "row": {"kind": "last_executed"},
                "frequency": "every",
            }
        }
    )
    index_config = copy.deepcopy(last_config)
    index_config["protocol"]["feedback"]["updates"]["phase"]["row"] = {
        "kind": "index",
        "value": 19,
    }
    row30 = _context(last_config)
    row20 = _context(index_config)
    for context in (row30, row20):
        _configure_progress(context)
        prediction = context.decode_prediction({"memory_prediction_ids": _prediction_ids(context)})
        _accept_dense(context, prediction)
        context.observe(_progress(30, 0))

    # The generated row 20 and row 30 predictions differ.  The K=30 old-full
    # baseline must therefore consume row 30, while the diagnostic schema can
    # explicitly choose row 20 without changing execution length.
    assert _values(row30)["phase"] == 2
    assert _values(row20)["phase"] == 1
    baseline_update = row30.diagnostics()["traces"][-1]["updates"][-1]["fields"]["phase"]
    assert baseline_update["model_index"] == 29
    assert baseline_update["row_number"] == 30
    selector_update = row20.diagnostics()["traces"][-1]["updates"][-1]["fields"]["phase"]
    assert selector_update["model_index"] == 19
    assert selector_update["row_number"] == 20


def test_p2_only_treats_identical_actual_predictions_as_row_selection_equivalent() -> None:
    updates = {
        "phase": {
            "source": "selected",
            "event": "chunk_completed",
            "row": {"kind": "last_executed"},
            "frequency": "every",
        }
    }
    last = _context(_config(updates=updates))
    explicit_updates = copy.deepcopy(updates)
    explicit_updates["phase"]["row"] = {"kind": "index", "value": 29}
    explicit = _context(_config(updates=explicit_updates))
    for context in (last, explicit):
        _configure_progress(context)
        prediction = context.decode_prediction({"memory_prediction_ids": _prediction_ids(context)})
        _accept_dense(context, prediction)
        context.observe(_progress(30, 0))
    assert _values(last) == _values(explicit)


def test_rejected_or_interrupted_chunk_never_applies_completion_feedback() -> None:
    context = _context(
        _config(
            updates={
                "phase": {
                    "source": "selected",
                    "event": "chunk_completed",
                    "row": {"kind": "last_executed"},
                    "frequency": "every",
                }
            }
        )
    )
    _configure_progress(context)
    rejected = context.decode_prediction({"memory_prediction_ids": _prediction_ids(context)})
    context.discard_prediction(rejected, "execute rejected")
    assert _values(context)["phase"] == 0
    assert context.diagnostics()["traces"][-1]["discarded"] == "execute rejected"

    accepted = context.decode_prediction({"memory_prediction_ids": _prediction_ids(context)})
    _accept_dense(context, accepted)
    context.drop_pending("takeover")
    context.observe(_progress(30, 0))
    assert _values(context)["phase"] == 0
    assert context.diagnostics()["traces"][-1]["discarded"] == "takeover"


def test_invalid_or_missing_execution_progress_is_a_startup_error() -> None:
    context = _context(
        _config(
            updates={
                "phase": {
                    "source": "selected",
                    "event": "action_completed",
                    "row": {"kind": "last_executed"},
                    "frequency": "every",
                }
            }
        )
    )
    with pytest.raises(ValueError, match="policy_rows or control_commands"):
        _configure_progress(context, unit="ticks")
    prediction = context.decode_prediction({"memory_prediction_ids": _prediction_ids(context)})
    with pytest.raises(RuntimeError, match="without an execution_progress"):
        _accept_dense(context, prediction)


def test_prediction_ids_require_public_layout_and_categorical_range() -> None:
    context = _context(_config())
    expected = _prediction_ids(context)

    with pytest.raises(ValueError, match="missing memory_prediction_ids"):
        context.decode_prediction({})
    with pytest.raises(ValueError, match=r"expected \(50, 2\)"):
        context.decode_prediction({"memory_prediction_ids": expected[:-1]})
    with pytest.raises(TypeError, match="integer categorical IDs"):
        context.decode_prediction({"memory_prediction_ids": expected.astype(np.float32)})
    invalid = expected.copy()
    invalid[0, 1] = len(_SIDES)
    with pytest.raises(ValueError, match="out-of-range category for 'side'"):
        context.decode_prediction({"memory_prediction_ids": invalid})


def test_no_memory_schema_does_not_require_a_wire_field() -> None:
    config = _config()
    config["memory"] = []
    protocol = config["protocol"]
    protocol["input"] = {"train": {}, "infer": {}}
    protocol["target"]["fields"] = {}
    protocol["representation"]["encoding"] = {}
    protocol["feedback"]["updates"] = {}
    context = _context(config)

    assert not context.has_fields
    assert not context.requires_prediction
    assert context.prediction_shape == (_HORIZON, 0)
    policy_obs: dict[str, object] = {}
    context.add_inputs(policy_obs)
    assert policy_obs == {}
    with pytest.raises(RuntimeError, match="does not request memory_prediction_ids"):
        context.decode_prediction({"memory_prediction_ids": np.zeros((_HORIZON, 0), dtype=np.int32)})
