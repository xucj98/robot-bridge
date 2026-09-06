import json

import pytest

from robot_bridge.policy.deployment_metadata import (
    load_manifest,
    mode_requires_phase,
    normalize_phase,
    runtime_metadata,
    summary,
)


def manifest():
    return {
        "schema_version": 1,
        "model": {"family": "pi05", "action_horizon": 20, "model_action_dim": 32},
        "data": {
            "mode": "smp2smp",
            "action_dim": 29,
            "policy_hz": 15,
            "state_history_size": 3,
            "state_future_size": 3,
        },
        "prompts": {"type": "episode_text", "values": ["salt", "chili"]},
        "phase": {
            "type": "autoregressive_scalar",
            "input_dim_index": 28,
            "output_dim_index": 28,
            "base_sm2sm_dim": 28,
            "initial_value": 0,
            "labels": {"0": "not grasped", "1": "grasped"},
        },
    }


def test_load_and_flatten_manifest(tmp_path):
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    (metadata / "deployment.json").write_text(json.dumps(manifest()))

    payload = load_manifest(tmp_path)
    runtime = runtime_metadata(payload)
    assert runtime["mode"] == "smp2smp"
    assert runtime["prompts"] == ["salt", "chili"]
    assert runtime["phase"]["input_dim_index"] == 28
    assert summary(payload) == {
        "mode": "smp2smp",
        "policy_hz": 15,
        "action_horizon": 20,
        "state_history_size": 3,
        "state_future_size": 3,
        "family": "pi05",
        "prompt_count": 2,
        "has_phase": True,
        "phase_count": 2,
    }


def test_missing_manifest_is_legacy_compatible(tmp_path):
    assert load_manifest(tmp_path) is None


def test_smp2smp_requires_explicit_phase(tmp_path):
    value = manifest()
    del value["phase"]
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    (metadata / "deployment.json").write_text(json.dumps(value))
    with pytest.raises(ValueError, match="requires phase"):
        load_manifest(tmp_path)


def test_legacy_key_state_normalizes_without_mixing_prompts():
    phase = normalize_phase({
        "phase_dim_index": 28,
        "base_sm2sm_dim": 28,
        "phase_labels": {"0": "start"},
        "episodes": [{"prompt": "not part of phase"}],
    })
    assert phase == {
        "type": "autoregressive_scalar",
        "input_dim_index": 28,
        "output_dim_index": 28,
        "initial_value": 0.0,
        "labels": {"0": "start"},
        "base_sm2sm_dim": 28,
    }
    assert mode_requires_phase("smp2smp")
    assert not mode_requires_phase("sm2sm")
