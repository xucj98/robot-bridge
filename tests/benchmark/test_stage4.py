"""Four stage3 review boundary checks; no model or simulator loading."""
import ast
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import yaml

from robot_bridge.benchmark import runner as r
from robot_bridge.benchmark.provenance import require_pinned_gitlinks, verify_audited_metadata


def test_metadata_has_its_own_audited_digest(tmp_path):
    root = tmp_path / "metadata"
    root.mkdir()
    config = root / "train_config.yaml"
    config.write_text("model: audited\n")
    rows = [{"path": config.name, "size": config.stat().st_size, "sha256": r.sha256_file(config)}]
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    evidence = tmp_path / "evidence.json"
    evidence.write_text(json.dumps({"checkpoints": [{"id": "pi05", "metadata": rows}]}))
    checkpoint = {"tree_hash": {"entry_id": "pi05", "evidence": evidence.name, "evidence_sha256": r.sha256_file(evidence)}, "metadata": {"hash": digest}}
    assert verify_audited_metadata(root, checkpoint, tmp_path / "manifest.json")["digest"] == digest
    config.write_text("model: changed\n")
    with pytest.raises(r.ArtifactError, match="differs from audit"):
        verify_audited_metadata(root, checkpoint, tmp_path / "manifest.json")


@pytest.mark.parametrize("state,checkout,accepted", [("clean", "pin", True), ("dirty", "pin", False), ("clean", "other", False), ("uninitialized", None, True), ("missing", None, True)])
def test_gitlink_state_is_not_dirty_content_proof(state, checkout, accepted):
    source = {"method": "git-visible-name-mode-sha256+gitlink-state-v1", "gitlinks": {
        "unused_or_pinned": {"state": state, "index_commit": "pin", "checkout_commit": checkout}}}
    if accepted:
        require_pinned_gitlinks(source)
    else:
        with pytest.raises(r.ArtifactError, match="gitlink"):
            require_pinned_gitlinks(source)


def test_original_rm_reader_receives_runtime_and_effective_horizon(tmp_path):
    module = ast.parse((Path(os.environ["RMBENCH_SOURCE_ROOT"]) / "script/eval_policy.py").read_text())
    names = {"to_yaml_safe", "load_yaml_file", "load_key_state_config_for_wandb", "build_wandb_config"}
    namespace = {"Path": Path, "np": np, "yaml": yaml}
    exec(compile(ast.Module(body=[node for node in module.body if isinstance(node, ast.FunctionDef) and node.name in names], type_ignores=[]), "original_rm_reader", "exec"), namespace)  # noqa: S102 - run only the original pure reader functions, without simulator imports
    config = {"usr_args": {"test_num": 100}, "runtime": {"bridge_commit": "actual"},
              "effective_settings": {"test_num": 2, "action_horizon": 30}, "task_args": {"camera": "resolved"},
              "policy_metadata": {"actual_model": "dm05"}}
    path = tmp_path / "config.yaml"
    r.write_run_config(path, config)
    r.write_run_config(path, config)  # Rewrites must not create a runtime/overrides cycle.
    saved = yaml.safe_load(path.read_text())
    result = namespace["build_wandb_config"](tmp_path, saved["usr_args"], saved["task_args"])
    assert result["runtime"]["bridge_commit"] == "actual"
    assert result["runtime"]["components"]["policy_metadata"]["actual_model"] == "dm05"
    assert result["eval"]["test_num"] == 2 and result["eval"]["action_horizon"] == 30
    assert "_runtime" not in result["runtime"]["overrides"]
