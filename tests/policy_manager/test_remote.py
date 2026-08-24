"""Remote scanning against a local-path TrainSource (no ssh)."""

import pytest

from robot_bridge.policy_manager import remote
from robot_bridge.policy_manager.sources import TrainSource, parse_train_url


def test_parse_train_url():
    s = parse_train_url("zx-data:/mnt/public3/xcj/openpi/checkpoints")
    assert (s.alias, s.ssh_host, s.root) == \
        ("zx-data", "zx-data", "/mnt/public3/xcj/openpi/checkpoints")
    s = parse_train_url("/some/local/dir")
    assert (s.alias, s.ssh_host, s.root) == ("local", None, "/some/local/dir")


def test_scan(train_root):
    source = TrainSource(alias="local", ssh_host=None, root=str(train_root))
    models = {m.path: m for m in remote.scan(source)}
    assert set(models) == {"g1/run_a/10000", "g1/run_a/20000",
                           "g1/run_b/10000", "g2/run_c/5000"}
    assert models["g1/run_a/10000"].committed and not models["g1/run_a/10000"].legacy
    assert models["g1/run_b/10000"].committed and models["g1/run_b/10000"].legacy
    assert not models["g2/run_c/5000"].committed
    assert all(m.mtime > 0 for m in models.values())


def test_scan_follows_symlinked_group(tmp_path):
    root = tmp_path / "train"
    target = tmp_path / "external" / "linked_run" / "30000"
    (target / "metadata").mkdir(parents=True)
    (target / "_CHECKPOINT_METADATA").write_text("")
    root.mkdir()
    (root / "linked_group").symlink_to(target.parent.parent, target_is_directory=True)

    source = TrainSource(alias="local", ssh_host=None, root=str(root))
    models = {m.path: m for m in remote.scan(source)}

    assert set(models) == {"linked_group/linked_run/30000"}
    model = models["linked_group/linked_run/30000"]
    assert model.committed and not model.legacy


def test_scan_bad_root_raises():
    source = TrainSource(alias="local", ssh_host=None, root="/nonexistent/dir")
    with pytest.raises(RuntimeError):
        remote.scan(source)


def test_du_step(train_root):
    source = TrainSource(alias="local", ssh_host=None, root=str(train_root))
    size = remote.du_step(source, "g1/run_a/10000")
    assert size >= 4096  # at least the params payload
