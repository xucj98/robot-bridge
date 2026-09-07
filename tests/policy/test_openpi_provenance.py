"""CPU evidence checks using a real source tree and a mocked model loader."""
import dataclasses
import hashlib
import subprocess
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

from robot_bridge.policy.backends.openpi import OpenPiBackend


@dataclasses.dataclass
class Normalize:
    use_quantiles: bool = True
    clip_quantiles: bool = False


@dataclasses.dataclass
class Composite:
    transforms: tuple = (Normalize(),)


def test_loaded_module_checkpoint_and_transforms_are_cached(tmp_path, monkeypatch):
    source = tmp_path / "source"
    module_file = source / "src/openpi/policies/policy_config.py"
    module_file.parent.mkdir(parents=True)
    module_file.write_text("# actual mock loader")
    (source / "uv.lock").write_text("fixed lock")
    subprocess.run(["git", "init", str(source)], check=True, capture_output=True)
    real_check = subprocess.check_output
    def git(command, **kwargs):
        if command[-2:] == ["rev-parse", "HEAD"]:
            return b"mock-source-commit\n"
        return real_check(command, **kwargs)
    monkeypatch.setattr(subprocess, "check_output", git)
    checkpoint = tmp_path / "30000"
    checkpoint.mkdir()
    alias = tmp_path / "alias"
    alias.symlink_to(checkpoint, target_is_directory=True)
    cfg = SimpleNamespace(name="saved-config", data=SimpleNamespace(), model=SimpleNamespace())
    policy = SimpleNamespace(metadata={}, _input_transform=Composite(), _output_transform=Composite(), _sample_kwargs={})
    loaded = []
    def create(config, directory, **kwargs):
        loaded.append(directory)
        return policy
    modules = {name: ModuleType(name) for name in (
        "openpi", "openpi.shared", "openpi.shared.download", "openpi.policies",
        "openpi.policies.policy_config", "openpi.training", "openpi.training.checkpoint_metadata")}
    modules["openpi.shared.download"].maybe_download = lambda path: Path(path)
    modules["openpi.policies.policy_config"].__file__ = str(module_file)
    modules["openpi.policies.policy_config"].create_trained_policy = create
    modules["openpi.training.checkpoint_metadata"].load_train_config = lambda path: cfg
    modules["openpi.training.checkpoint_metadata"].load_datasets = lambda path: {}
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    backend = OpenPiBackend({"policy_dir": str(alias)})
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **k: (_ for _ in ()).throw(AssertionError("rehash")))
    for _ in range(2):
        backend.reset()
        evidence = backend.get_metadata()["provenance"]
        assert evidence["source"]["root"] == str(source)
        assert evidence["source"]["commit"] == "mock-source-commit"
        assert evidence["interpreter"]["executable"] == sys.executable
        assert evidence["interpreter"]["lock"]["sha256"] == hashlib.sha256(b"fixed lock").hexdigest()
        assert evidence["checkpoint"]["actual_path"] == str(checkpoint)
        assert evidence["checkpoint"]["step"] == 30000
        params = evidence["effective_settings"]["input_transforms"]["params"]["transforms"][0]["params"]
        assert params == {"use_quantiles": True, "clip_quantiles": False}
    assert loaded == [checkpoint]


def test_real_submodule_missing_uninitialized_clean_dirty_and_moved(tmp_path):
    from robot_bridge.policy.backends.openpi import _openpi_provenance

    def git(root, *args):
        return subprocess.check_output(
            ["git", "-C", str(root), "-c", "user.name=CPU Fixture", "-c", "user.email=cpu@example.invalid",
             "-c", "protocol.file.allow=always", *args], stderr=subprocess.DEVNULL,
        ).decode().strip()

    dependency, root = tmp_path / "dependency", tmp_path / "openpi"
    dependency.mkdir()
    root.mkdir()
    git(dependency, "init")
    (dependency / "module.py").write_text("original")
    git(dependency, "add", ".")
    git(dependency, "commit", "-m", "fixture")
    pinned = git(dependency, "rev-parse", "HEAD")
    git(root, "init")
    git(root, "submodule", "add", str(dependency), "third_party/aloha")
    module = root / "src/openpi/policies/policy_config.py"
    module.parent.mkdir(parents=True)
    module.write_text("# fixture")
    (root / "uv.lock").write_text("fixture lock")
    git(root, "add", ".")
    git(root, "commit", "-m", "fixture with submodule")
    cfg = SimpleNamespace(name="fixture", model=SimpleNamespace())
    policy = SimpleNamespace(_input_transform=Composite(), _output_transform=Composite(), _sample_kwargs={})
    def evidence():
        return _openpi_provenance(SimpleNamespace(__file__=str(module)), tmp_path / "30000", cfg, policy)["source"]
    clean = evidence()
    assert clean["gitlinks"]["third_party/aloha"] == {
        "index_commit": pinned, "checkout_commit": pinned, "state": "clean", "status_porcelain_hex": "",
    }
    submodule = root / "third_party/aloha"
    (submodule / "module.py").write_text("dirty")
    dirty = evidence()
    assert dirty["gitlinks"]["third_party/aloha"]["state"] == "dirty"
    assert dirty["content_sha256"] != clean["content_sha256"]
    git(submodule, "add", ".")
    git(submodule, "commit", "-m", "fixture moved checkout")
    moved = evidence()
    assert moved["gitlinks"]["third_party/aloha"]["index_commit"] == pinned
    assert moved["gitlinks"]["third_party/aloha"]["checkout_commit"] != pinned
    git(root, "submodule", "deinit", "--force", "third_party/aloha")
    uninitialized = evidence()
    assert uninitialized["gitlinks"]["third_party/aloha"]["state"] == "uninitialized"
    assert uninitialized["content_sha256"] != clean["content_sha256"]
    submodule.rmdir()
    assert evidence()["gitlinks"]["third_party/aloha"]["state"] == "missing"
