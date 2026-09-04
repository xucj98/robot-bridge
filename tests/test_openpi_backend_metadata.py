import pytest

from robot_bridge.policy.backends.openpi import (
    _parse_prompt_catalogs,
    _prompts_from_datasets,
)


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


@pytest.mark.parametrize("value", [[], {"sushi": []}, {"sushi": [""]}, {"sushi": ["x", "x"]}])
def test_invalid_prompt_catalog_is_rejected(value):
    with pytest.raises(ValueError):
        _parse_prompt_catalogs(value)
