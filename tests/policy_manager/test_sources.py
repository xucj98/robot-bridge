"""Train server list: parsing, alias rules, and the state file that is its
only authority (the list is runtime state, not config)."""

import json

import pytest

from robot_bridge.policy_manager import sources
from robot_bridge.policy_manager.backends import load_backend_specs
from robot_bridge.policy_manager.sources import TrainSource, parse_train_url


def _config(tmp_path):
    return {"backends": {"openpi": {
        "config": "configs/policy_backends/openpi.yaml",
        "ckpt_root": str(tmp_path / "ckpts"),
    }}}


def test_parse_train_url_alias_defaults_to_host():
    s = parse_train_url("zx-data:/mnt/public3/xcj/openpi/checkpoints")
    assert (s.alias, s.ssh_host, s.root) == \
        ("zx-data", "zx-data", "/mnt/public3/xcj/openpi/checkpoints")


def test_parse_train_url_explicit_alias_separates_two_roots_on_one_host():
    a = parse_train_url("zx-jzc:/mnt/a/checkpoints", alias="jzc-a")
    b = parse_train_url("zx-jzc:/mnt/b/checkpoints", alias="jzc-b")
    assert a.alias != b.alias
    assert a.ssh_host == b.ssh_host == "zx-jzc"


@pytest.mark.parametrize("url", ["zx-data:", ":/mnt/x"])
def test_parse_train_url_rejects_half_urls(url):
    with pytest.raises(ValueError, match="invalid train url"):
        parse_train_url(url)


@pytest.mark.parametrize("alias", ["zx-data", "a", "gpu_box.1", "a-b_c.d"])
def test_validate_alias_accepts(alias):
    sources.validate_alias(alias)


@pytest.mark.parametrize("alias", ["", ".hidden", "..", "a/b", "a b", "-x", "a:b"])
def test_validate_alias_rejects_anything_unsafe_as_a_dirname(alias):
    with pytest.raises(ValueError, match="invalid alias"):
        sources.validate_alias(alias)


def test_save_load_roundtrip(tmp_path):
    assert sources.load(tmp_path) == []            # never written
    listed = [TrainSource("zx-data", "zx-data", "/mnt/a"),
              TrainSource("local", None, str(tmp_path))]
    sources.save(tmp_path, listed)
    assert sources.load(tmp_path) == listed
    assert sources.state_file(tmp_path).name == ".rb_train_sources.json"


def test_save_creates_ckpt_root(tmp_path):
    root = tmp_path / "not" / "there"
    sources.save(root, [])
    assert sources.load(root) == []


@pytest.mark.parametrize("body", ["{not json", '{"nope": 1}', '{"sources": [{"a": 1}]}',
                                  '{"sources": [{"alias": "../x", "root": "/r"}]}'])
def test_corrupt_state_file_raises_instead_of_degrading_to_empty(tmp_path, body):
    """An empty list means "all removed"; it must not also mean "unreadable"."""
    sources.state_file(tmp_path).write_text(body)
    with pytest.raises(ValueError):
        sources.load(tmp_path)


def test_specs_take_the_train_server_list_from_disk_only(tmp_path):
    """There is no yaml/env seed — a fresh machine starts with none."""
    config = _config(tmp_path)
    assert load_backend_specs(config)["openpi"].sources == []

    ckpt_root = load_backend_specs(config)["openpi"].ckpt_root
    sources.save(ckpt_root, [TrainSource("jc_yu-nx", "jc_yu-nx", "/mnt/b")])
    spec = load_backend_specs(config)["openpi"]
    assert [(s.alias, s.root) for s in spec.sources] == [("jc_yu-nx", "/mnt/b")]


def test_saved_file_is_json_an_operator_can_read(tmp_path):
    sources.save(tmp_path, [TrainSource("zx-data", "zx-data", "/mnt/a")])
    payload = json.loads(sources.state_file(tmp_path).read_text())
    assert payload == {"sources": [
        {"alias": "zx-data", "ssh_host": "zx-data", "root": "/mnt/a"}]}
