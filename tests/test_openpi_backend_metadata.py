from types import SimpleNamespace

import pytest

from robot_bridge.policy.backends.openpi import (
    OpenPiBackend,
    _parse_prompt_catalogs,
    _prompts_from_datasets,
)


def _backend_for_metadata(*, mode="sm2sm", action_dim=28, deployment=None, datasets=None):
    backend = OpenPiBackend.__new__(OpenPiBackend)
    backend._policy_dir = "/checkpoint"
    backend._attention_config = {"enabled": False, "layer": 12, "head": 3}
    backend._train_config = SimpleNamespace(
        data=SimpleNamespace(
            mode=mode,
            project_from_sm2sm=False,
            state_history_size=3,
            state_future_size=3,
            state_step=1,
            slave_state_dim=14,
            action_dim=action_dim,
            random_drop_master=0.1,
            random_drop_future=0.0,
            random_drop_history=0.3,
        ),
        model=SimpleNamespace(action_horizon=20, action_dim=32),
    )
    backend._datasets_metadata = {"datasets": datasets or []}
    backend._prompt_catalogs = {}
    backend._deployment_manifest = deployment
    backend._policy_hz_override = None
    return backend


def test_checkpoint_task_list_wins_over_deployment_catalog():
    datasets = [{"repo_id": "sushi", "tasks": ["eel", "tuna"]}]
    catalogs = {"sushi": ["stale fallback"]}

    assert _prompts_from_datasets(datasets, catalogs) == ["eel", "tuna"]


def test_prompt_catalog_falls_back_by_dataset_repo_id():
    datasets = [{"repo_id": "sushi"}, {"repo_id": "other"}]
    catalogs = {"sushi": ["eel", "tuna"], "unused": ["wrong"]}

    assert _prompts_from_datasets(datasets, catalogs) == ["eel", "tuna"]


def test_key_state_prompts_remain_supported_and_deduplicated():
    datasets = [{
        "repo_id": "phase-task",
        "key_state": {"episodes": [
            {"prompt": "pour"}, {"prompt": "pour"}, {"prompt": "serve"},
        ]},
    }]

    assert _prompts_from_datasets(datasets, {}) == ["pour", "serve"]


def test_backend_prefers_portable_prompt_and_phase_contract():
    deployment = {
        "schema_version": 1,
        "model": {"family": "pi05", "action_horizon": 20, "model_action_dim": 32},
        "data": {"mode": "smp2smp", "action_dim": 29, "policy_hz": 15},
        "prompts": {"values": ["salt", "chili"]},
        "phase": {"input_dim_index": 28, "output_dim_index": 28},
    }
    meta = _backend_for_metadata(
        mode="smp2smp", action_dim=29, deployment=deployment
    ).get_metadata()
    assert meta["prompts"] == ["salt", "chili"]
    assert meta["phase"]["input_dim_index"] == 28
    assert meta["policy_hz"] == 15


def test_backend_refuses_phase_mode_without_phase_contract():
    with pytest.raises(ValueError, match="requires phase metadata"):
        _backend_for_metadata(mode="smp2smp", action_dim=29).get_metadata()


@pytest.mark.parametrize("value", [[], {"sushi": []}, {"sushi": [""]}, {"sushi": ["x", "x"]}])
def test_invalid_prompt_catalog_is_rejected(value):
    with pytest.raises(ValueError):
        _parse_prompt_catalogs(value)
