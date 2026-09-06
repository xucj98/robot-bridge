"""Local store: layout scan, sidecar semantics, delete safety, disk."""

import json

import pytest

from robot_bridge.policy_manager.backends import BackendSpec
from robot_bridge.policy_manager.store import LocalStore
from tests.policy_manager.conftest import make_step


@pytest.fixture
def store(tmp_path):
    spec = BackendSpec(name="openpi", config="x.yaml", ckpt_root=tmp_path / "ckpts")
    return LocalStore(spec)


def test_scan_empty_root(store):
    assert store.scan() == []


def test_scan_layout_and_sidecar(store, tmp_path):
    root = tmp_path / "ckpts"
    # complete model (sidecar), with metadata
    d1 = make_step(root / "zx-data" / "g1" / "run_a", "10000")
    store.write_sidecar(d1, source="zx-data:/ckpts", nbytes=1234)
    # incomplete (no sidecar), legacy (no metadata dir)
    make_step(root / "zx-data" / "g1" / "run_b", "20000", legacy=True)
    # non-numeric step dir and legacy flat run dir are not managed entries
    (root / "zx-data" / "g1" / "run_a" / "notastep").mkdir()
    (root / "flat_legacy_run" / "params").mkdir(parents=True)

    models = {(m.host, m.path): m for m in store.scan()}
    assert set(models) == {("zx-data", "g1/run_a/10000"), ("zx-data", "g1/run_b/20000")}

    complete = models[("zx-data", "g1/run_a/10000")]
    assert complete.complete and not complete.legacy
    assert complete.size == 1234 and complete.synced_at is not None

    incomplete = models[("zx-data", "g1/run_b/20000")]
    assert not incomplete.complete and incomplete.legacy
    assert incomplete.size is None


def test_corrupt_sidecar_means_incomplete(store, tmp_path):
    d = make_step(tmp_path / "ckpts" / "h" / "g" / "r", "1")
    store.sidecar(d).write_text("{not json")
    (m,) = store.scan()
    assert not m.complete


def test_scan_exposes_deployment_summary_and_errors(store, tmp_path):
    d = make_step(tmp_path / "ckpts" / "h" / "g" / "r", "1")
    store.write_sidecar(d, source="s", nbytes=1)
    deployment = {
        "schema_version": 1,
        "model": {"family": "pi05", "action_horizon": 20, "model_action_dim": 32},
        "data": {"mode": "smp2smp", "action_dim": 29, "policy_hz": 15},
        "prompts": {"values": ["salt", "chili"]},
        "phase": {"input_dim_index": 28, "output_dim_index": 28},
    }
    (d / "metadata" / "deployment.json").write_text(json.dumps(deployment))
    (model,) = store.scan()
    assert model.metadata_error is None
    assert model.deployment["family"] == "pi05"
    assert model.deployment["prompt_count"] == 2
    assert model.deployment["has_phase"] is True

    del deployment["phase"]
    (d / "metadata" / "deployment.json").write_text(json.dumps(deployment))
    (model,) = store.scan()
    assert model.deployment is None
    assert "requires phase" in model.metadata_error


def test_delete(store, tmp_path):
    d = make_step(tmp_path / "ckpts" / "h" / "g" / "r", "1")
    store.write_sidecar(d, source="s", nbytes=1)
    store.delete("h", "g/r/1")
    assert not d.exists() and not store.sidecar(d).exists()
    with pytest.raises(FileNotFoundError):
        store.delete("h", "g/r/1")


@pytest.mark.parametrize("host,path", [
    ("h", "g/r"),                  # too shallow
    ("h", "g/r/1/deeper"),         # too deep
    ("h", "../../etc/passwd"),     # traversal
    ("..", "g/r/1"),
    ("h", "g/../1/2"),
])
def test_delete_rejects_bad_paths(store, host, path):
    with pytest.raises(ValueError):
        store.step_dir(host, path)


def test_disk_free(store):
    d = store.disk_free()
    assert d["free"] > 0 and d["total"] >= d["free"]
