"""CPU-only metadata coverage for standalone OpenPI checkpoints."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import yaml

from robot_bridge.policy.backends.openpi import OpenPiBackend


def _memory_field(name: str, start: int, stop: int, labels: list[str]) -> dict:
    return {
        "name": name,
        "initial_value": labels[0],
        "labels": labels,
        "dense_encoding": {"type": "implicit_zero_one_hot", "dims": [start, stop]},
    }


def _rearrange_snapshot() -> dict:
    phase = {"name": "phase", "initial_value": "move", "labels": ["move", "press", "finish"], "dim": [14, 17]}
    side = {"name": "empty_mat_side", "initial_value": "unknown", "labels": ["unknown", "left", "right"], "dim": [17, 20]}
    button = {"name": "button_press_status", "initial_value": "na", "labels": ["na", "pending", "confirmed"], "dim": [20, 23]}
    return {
        "dataset": {"task": "rearrange_blocks", "fps": 50},
        "state_layout": {"robot_dim": 14},
        "phase": phase,
        "attributes": [side],
        "execution": [button],
        "semantic_memory": {"fields": [phase, side, button]},
        "structured_state_tokens": {"fields": [phase, side, button], "query_stride": 20},
    }


def _backend(
    policy_dir: Path,
    *,
    key_state_token_mode: str = "disabled",
    datasets: dict | None = None,
    policy_metadata: dict | None = None,
    data: object | None = None,
) -> OpenPiBackend:
    backend = object.__new__(OpenPiBackend)
    backend._policy_dir = str(policy_dir)
    backend._policy_hz_override = None
    backend._datasets_metadata = datasets or {}
    backend._train_config = SimpleNamespace(
        model=SimpleNamespace(
            action_horizon=50,
            action_dim=32,
            key_state_token_mode=key_state_token_mode,
        ),
        data=data or SimpleNamespace(),
    )
    backend._policy = SimpleNamespace(metadata=policy_metadata or {})
    return backend


@pytest.mark.parametrize(
    ("token_mode", "representation", "action_dim"),
    [
        ("disabled", "full_state", 23),
        ("serial", "state_token_serial_soft", 14),
    ],
)
def test_rearrange_snapshot_recovers_full_and_serial_metadata(
    tmp_path: Path, token_mode: str, representation: str, action_dim: int
) -> None:
    snapshot_path = tmp_path / "metadata/rmbench_data_meta/key_state_config.yaml"
    snapshot_path.parent.mkdir(parents=True)
    snapshot_path.write_text(yaml.safe_dump(_rearrange_snapshot()), encoding="utf-8")

    metadata = _backend(tmp_path, key_state_token_mode=token_mode).get_metadata()

    assert metadata["policy_hz"] == 50.0
    assert metadata["query_stride"] == 20
    assert metadata["action_dim"] == action_dim
    assert metadata["memory"]["representation"] == representation
    assert metadata["memory"]["initial_ids"] == [0, 0, 0]
    assert "prompts" not in metadata
    if token_mode == "disabled":
        assert metadata["memory"]["dense_layout"] == {"robot_dim": 14, "memory_dim": [14, 23]}
    else:
        assert "dense_layout" not in metadata["memory"]


@pytest.mark.parametrize(
    ("representation", "expected_action_dim"),
    [("full_state", 20), ("state_token_serial_soft", 14)],
)
def test_drawer_s2m_metadata_keeps_v2_field_layout(
    tmp_path: Path, representation: str, expected_action_dim: int
) -> None:
    fields = [
        _memory_field("completed_layers", 14, 17, ["completed_0", "completed_1", "completed_2", "completed_3"]),
        _memory_field("drawer_target", 17, 20, ["observe", "item_1", "item_2", "item_3"]),
    ]
    dataset_fields = [{key: value for key, value in field.items() if key != "dense_encoding"} for field in fields]
    key_state = {
        "encoding": "shared_memory",
        "fields": dataset_fields,
        "dense_layout": {
            "mode": "s2m",
            "robot_state_dim": [0, 14],
            "robot_action_dim": [0, 14],
            "memory_fields": {"completed_layers": [14, 17], "drawer_target": [17, 20]},
        },
        "query_stride": 15,
        "episodes": [],
    }
    datasets = {"datasets": [{"fps": 15, "features": {}, "key_state": key_state}]}
    policy_metadata = {
        "representation": representation,
        "memory_schema": fields,
        "x2robot": {
            "mode": "s2m",
            "source_fps": 30,
            "target_fps": 15,
            "query_stride": 15,
            "slave_state_dim": 14,
        },
    }
    data = SimpleNamespace(mode="s2m", action_dim=14, slave_state_dim=14)

    metadata = _backend(
        tmp_path,
        datasets=datasets,
        policy_metadata=policy_metadata,
        data=data,
    ).get_metadata()

    assert metadata["mode"] == "s2m"
    assert metadata["policy_hz"] == 15.0
    assert metadata["query_stride"] == 15
    assert metadata["action_dim"] == expected_action_dim
    layout = metadata["memory"]["dense_layout"]
    assert layout["mode"] == "s2m"
    assert layout["robot_dim"] == 14
    assert layout["memory_dim"] == [14, 20]
    assert metadata["memory"]["initial_ids"] == [0, 0]


def test_backend_keeps_serial_sidecars_and_normalizes_actions() -> None:
    backend = object.__new__(OpenPiBackend)
    backend._policy = SimpleNamespace(
        infer=lambda _: {
            "actions": np.ones((2, 14), dtype=np.float64),
            "key_state_prediction": np.asarray([2, 1], dtype=np.int64),
        }
    )

    result = backend.infer({"state": np.zeros(14, dtype=np.float32)})

    assert result["actions"].dtype == np.float32
    np.testing.assert_array_equal(result["key_state_prediction"], [2, 1])


def test_backend_reset_is_explicit_stateless_noop() -> None:
    backend = object.__new__(OpenPiBackend)
    assert backend.reset() is None


def test_backend_forwards_checkpoint_memory_config_unchanged(tmp_path: Path) -> None:
    memory_config = {
        "schema_version": 1,
        "memory": [],
    }

    metadata = _backend(
        tmp_path,
        policy_metadata={"memory_config": memory_config},
    ).get_metadata()

    assert metadata["memory_config"] is memory_config
    assert "memory" not in metadata


def test_backend_omits_memory_config_for_legacy_checkpoint(tmp_path: Path) -> None:
    metadata = _backend(tmp_path).get_metadata()

    assert "memory_config" not in metadata
