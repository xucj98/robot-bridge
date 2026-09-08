"""Four stage3 review boundary checks; no model or simulator loading."""
import hashlib
import json
import pytest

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
