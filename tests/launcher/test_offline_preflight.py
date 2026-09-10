"""CPU failure gates for the manifest offline launcher."""
import copy
import importlib.util
import json
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.fixture
def launcher():
    path = Path(__file__).parents[2] / 'scripts/launch/drawer_offline.py'
    spec = importlib.util.spec_from_file_location('offline_launcher', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def source(tmp_path, monkeypatch):
    root = tmp_path / 'actual-policy'
    package = root / 'openpi/policies'
    package.mkdir(parents=True)
    (root / 'openpi/__init__.py').write_text('')
    (package / '__init__.py').write_text('')
    (package / 'policy_config.py').write_text('raise RuntimeError("model module must not be imported")\n')
    def git(*args):
        subprocess.run(['git', '-C', str(root), *args], check=True, capture_output=True)
    git('init')
    git('add', '.')
    git('-c', 'user.name=Test', '-c', 'user.email=test@example.com', 'commit', '-m', 'fixture')
    monkeypatch.setenv('PYTHONPATH', str(root))
    return root


def test_probe_resolves_actual_source_and_rejects_dirty(launcher, source, tmp_path):
    identity = launcher._policy_identity(Path(sys.executable), tmp_path)
    assert identity['source']['root'] == str(source)
    assert identity['interpreter']['binary']['path'] == str(Path(sys.executable).resolve())
    launcher._validate_policy_identity({'provenance': identity}, identity)
    (source / 'openpi/policies/policy_config.py').write_text('# dirty\n')
    with pytest.raises(RuntimeError, match='Commit runtime changes'):
        launcher._policy_identity(Path(sys.executable), tmp_path)
    with pytest.raises(RuntimeError, match='Commit runtime changes'):
        launcher._validate_policy_identity({'provenance': identity}, identity)


@pytest.mark.parametrize('section,key', [('source', 'root'), ('source', 'commit'),
                                        ('source', 'module_path'), ('interpreter', 'executable'),
                                        ('interpreter', 'binary')])
def test_handshake_mismatch(launcher, source, tmp_path, section, key):
    identity = launcher._policy_identity(Path(sys.executable), tmp_path)
    served = copy.deepcopy(identity)
    served[section][key] = 'wrong'
    with pytest.raises(ValueError, match='identity mismatch'):
        launcher._validate_policy_identity({'provenance': served}, identity)


@pytest.mark.parametrize('key,value', [('target_fps', 16), ('horizon', 51), ('query_stride', 31)])
def test_conflicting_metadata(launcher, key, value):
    replay = {'dataset': {'target_fps': 15, 'horizon': 50, 'query_stride': 30},
              'expected_policy_metadata': {'policy_hz': 15, 'action_horizon': 50, 'query_stride': 30}}
    assert launcher._expected_metadata(replay) == replay['expected_policy_metadata']
    replay['dataset'][key] = value
    with pytest.raises(ValueError, match='Conflicting timing'):
        launcher._expected_metadata(replay)


def test_execution_conflict_and_real_manifests(launcher):
    with pytest.raises(ValueError, match='Conflicting timing'):
        launcher._expected_execution_rows({'dataset': {'execution_rows': 30}, 'expected_execution_rows': 32})
    root = Path(__file__).parents[2] / 'configs/input_manifests'
    for filename, horizon, stride in [('wash_cup_memory_v1_offline5.json', 50, 30),
                                       ('unified_sim_real_runtime.json', 30, 15)]:
        _, replay = launcher._select_replay(json.loads((root / filename).read_text()))
        assert launcher._expected_metadata(replay) == {
            'policy_hz': 15, 'action_horizon': horizon, 'query_stride': stride}


def test_main_mismatch_stops_policy_before_episode(launcher, tmp_path, monkeypatch):
    manifest = tmp_path / 'manifest.json'
    manifest.write_text(json.dumps({'offline_replay': {'models': ['model']}}))
    checkpoint = tmp_path / 'checkpoint'
    (checkpoint / 'metadata').mkdir(parents=True)
    output = tmp_path / 'output'
    monkeypatch.setattr(sys, 'argv', ['launcher', '--manifest', str(manifest), '--raw-root', str(tmp_path),
                                     '--policy-python', sys.executable, '--output', str(output),
                                     '--policy-port', '0', '--robot-port', '1'])
    class Socket:
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def bind(self, *args): pass
    monkeypatch.setattr(launcher.socket, 'socket', Socket)
    monkeypatch.setattr(launcher, '_preflight', lambda *a, **k: (
        {'input_hash_evidence': None, 'expected_policy_metadata': {}, 'expected_execution_rows': 30},
        {'model': {'id': 'model', 'path': str(checkpoint)}}, None))
    monkeypatch.setattr(launcher, '_require_clean', lambda root: None)
    monkeypatch.setattr(launcher, '_policy_identity', lambda *a: {'source': {'root': 'actual', 'commit': 'abc'}})
    monkeypatch.setattr(launcher, '_commit', lambda root: 'bridge-commit')
    stopped = []
    monkeypatch.setattr(launcher.subprocess, 'Popen', lambda *a, **k: object())
    monkeypatch.setattr(launcher, 'stop', lambda *a: stopped.append(True))
    class Client:
        def __init__(self, *a, **k): pass
        def call(self, request): return {'status': 'ok', 'metadata': {'provenance': {'source': {'root': 'wrong'}}}}
        def close(self): pass
    monkeypatch.setattr(launcher, 'WebSocketClient', Client)
    monkeypatch.setattr(launcher, '_episodes', lambda *a: pytest.fail('episode reached'))
    with pytest.raises(ValueError, match='identity mismatch'):
        launcher.main()
    assert stopped == [True]
    provenance = json.loads((output / 'provenance.json').read_text())
    assert provenance['source_commits']['OpenPI'] == 'abc'
    assert provenance['policy_runtime']['source']['root'] == 'actual'


@pytest.fixture
def real_wash_timing():
    # Timing/schema projection of the first real 20k served_metadata.json,
    # wash_memory_v1_20k_offline5ep/wash_full (2026-09-11).
    return json.loads((Path(__file__).parent / 'fixtures/wash_full_20k_timing.json').read_text())


def test_real_wash_missing_sampling_stride_uses_schema_k(launcher, real_wash_timing):
    from types import SimpleNamespace
    assert 'query_stride' not in real_wash_timing
    expected = {'policy_hz': 15, 'action_horizon': 50, 'query_stride': 7}
    # Sampling stride 7 is deliberately different from execution K30.
    launcher._validate_served_metadata(
        real_wash_timing, expected, 30, SimpleNamespace(_move_steps=30), requires_memory_config=True)
    real_wash_timing['query_stride'] = None
    launcher._validate_served_metadata(
        real_wash_timing, expected, 30, SimpleNamespace(_move_steps=30), requires_memory_config=True)
    real_wash_timing['query_stride'] = 7
    launcher._validate_served_metadata(
        real_wash_timing, expected, 30, SimpleNamespace(_move_steps=30), requires_memory_config=True)
    real_wash_timing['query_stride'] = 8
    with pytest.raises(ValueError, match='query_stride'):
        launcher._validate_served_metadata(
            real_wash_timing, expected, 30, SimpleNamespace(_move_steps=30), requires_memory_config=True)


@pytest.mark.parametrize('expected_k,scheduler_k,schema_k', [(31, 30, 30), (30, 29, 30), (30, 30, 29)])
def test_execution_k_conflicts_rejected(launcher, real_wash_timing, expected_k, scheduler_k, schema_k):
    from types import SimpleNamespace
    real_wash_timing['memory_config']['protocol']['execution']['rows'] = schema_k
    with pytest.raises(ValueError, match='execution.rows'):
        launcher._validate_served_metadata(
            real_wash_timing, {'policy_hz': 15, 'action_horizon': 50}, expected_k,
            SimpleNamespace(_move_steps=scheduler_k), requires_memory_config=True)


@pytest.mark.parametrize('name,value', [('policy_hz', 16), ('action_horizon', 51)])
def test_real_wash_frequency_horizon_still_checked(launcher, real_wash_timing, name, value):
    from types import SimpleNamespace
    real_wash_timing[name] = value
    with pytest.raises(ValueError, match=name):
        launcher._validate_served_metadata(
            real_wash_timing, {'policy_hz': 15, 'action_horizon': 50}, 30,
            SimpleNamespace(_move_steps=30), requires_memory_config=True)


def test_legacy_still_requires_sampling_stride(launcher):
    from types import SimpleNamespace
    metadata = {'policy_hz': 15, 'action_horizon': 30, 'query_stride': 15}
    expected = dict(metadata)
    launcher._validate_served_metadata(
        metadata, expected, None, SimpleNamespace(_move_steps=15), requires_memory_config=False)
    for value in (None, 30):
        metadata['query_stride'] = value
        with pytest.raises(ValueError, match='query_stride'):
            launcher._validate_served_metadata(
                metadata, expected, None, SimpleNamespace(_move_steps=15), requires_memory_config=False)
