"""Sync jobs: rsync pull, sidecar timing, queue limit, cancel/resume."""

import time

import pytest

from robot_bridge.policy_manager.backends import BackendSpec
from robot_bridge.policy_manager.sources import TrainSource
from robot_bridge.policy_manager.store import LocalStore
from robot_bridge.policy_manager.sync import SyncJob, SyncManager
from tests.policy_manager.conftest import make_step


@pytest.fixture
def spec(tmp_path):
    return BackendSpec(name="openpi", config="x.yaml", ckpt_root=tmp_path / "ckpts")


@pytest.fixture
def source(train_root):
    return TrainSource(alias="local", ssh_host=None, root=str(train_root))


def wait_state(job, states, timeout=30.0):
    deadline = time.monotonic() + timeout
    while job.state not in states:
        assert time.monotonic() < deadline, f"job stuck in {job.state} ({job.error})"
        time.sleep(0.05)


def test_sync_pulls_step_only_and_writes_sidecar(spec, source):
    sm = SyncManager(max_concurrent=2)
    job = sm.submit(spec, source, "g1/run_a/10000", size=8192)
    wait_state(job, ("done", "failed"))
    assert job.state == "done", job.error
    assert job.progress == 1.0

    store = LocalStore(spec)
    dst = store.step_dir("local", "g1/run_a/10000")
    assert (dst / "params" / "weights.bin").read_bytes() == b"x" * 4096
    assert (dst / "metadata" / "train_config.yaml").exists()
    # nothing outside <step>/ comes along — the run dir holds the step
    # dir and its sidecar, not the train server's scatter files
    assert not (dst.parent / "wandb_id.txt").exists()
    assert {p.name for p in dst.parent.iterdir()} == {"10000", "10000.rb_sync.json"}
    # sidecar written only after full success
    meta = store.read_sidecar(dst)
    assert meta is not None and meta["bytes"] == 8192
    (model,) = store.scan()
    assert model.complete and not model.legacy


def test_sync_failure_leaves_no_sidecar(spec, source):
    sm = SyncManager(max_concurrent=2)
    job = sm.submit(spec, source, "g1/run_a/99999", size=None)  # no such step
    wait_state(job, ("done", "failed"))
    assert job.state == "failed" and job.error
    store = LocalStore(spec)
    dst = store.step_dir("local", "g1/run_a/99999")
    assert store.read_sidecar(dst) is None


def test_duplicate_and_queue_and_cancel(spec, source, train_root):
    # a slow job: 2MB at 100KB/s ≈ 20s
    make_step(train_root / "g9" / "slow", "1", payload=b"y" * (2 * 1024 * 1024))
    sm = SyncManager(max_concurrent=1, bwlimit_kbps=100)

    j1 = sm.submit(spec, source, "g9/slow/1", size=2 * 1024 * 1024)
    with pytest.raises(ValueError, match="already syncing"):
        sm.submit(spec, source, "g9/slow/1", size=None)
    assert sm.is_syncing("openpi", "local", "g9/slow/1")

    # second job queues behind the semaphore; cancelling it never runs rsync
    j2 = sm.submit(spec, source, "g1/run_a/10000", size=None)
    time.sleep(0.3)
    assert j2.state == "queued"
    sm.cancel(j2.id)
    wait_state(j2, ("cancelled",))

    # cancel the running one: no sidecar, partial data allowed
    wait_state(j1, ("running",))
    time.sleep(0.5)
    sm.cancel(j1.id)
    wait_state(j1, ("cancelled",))
    store = LocalStore(spec)
    assert store.read_sidecar(store.step_dir("local", "g9/slow/1")) is None

    with pytest.raises(ValueError, match="cannot cancel"):
        sm.cancel(j1.id)

    # resume after cancel: same path can be submitted again and completes
    j3 = sm.submit(spec, source, "g9/slow/1", size=2 * 1024 * 1024)
    sm._bwlimit_kbps = None  # full speed for the retry
    wait_state(j3, ("done", "failed"), timeout=60)
    assert j3.state == "done", j3.error
    assert store.read_sidecar(store.step_dir("local", "g9/slow/1")) is not None


def test_resync_complete_model_is_idempotent(spec, source):
    sm = SyncManager(max_concurrent=2)
    for _ in range(2):
        job = sm.submit(spec, source, "g1/run_a/20000", size=None)
        wait_state(job, ("done", "failed"))
        assert job.state == "done", job.error


def test_metadata_only_refresh_does_not_touch_weights(spec, source):
    sm = SyncManager(max_concurrent=2)
    full = sm.submit(spec, source, "g1/run_a/10000", size=8192)
    wait_state(full, ("done", "failed"))
    assert full.state == "done", full.error

    store = LocalStore(spec)
    dst = store.step_dir("local", "g1/run_a/10000")
    weights = dst / "params" / "weights.bin"
    before = weights.stat().st_mtime_ns
    remote_metadata = source.root + "/g1/run_a/10000/metadata/deployment.json"
    from pathlib import Path
    Path(remote_metadata).write_text('{"schema_version": 1, "model": {}, "data": {}}')

    refresh = sm.submit_metadata(spec, source, "g1/run_a/10000")
    wait_state(refresh, ("done", "failed"))
    assert refresh.state == "done", refresh.error
    assert refresh.kind == "metadata"
    assert (dst / "metadata" / "deployment.json").exists()
    assert weights.stat().st_mtime_ns == before
    assert store.read_sidecar(dst) is not None


def test_progress_parsing():
    job = SyncJob(id=1, backend="b", host="h", path="p", size=1000_000_000)
    sm = SyncManager()
    sm._update_progress(job, "    123,456,789  45%   10.23MB/s    0:01:23")
    assert job.progress == pytest.approx(0.123456789)
    assert job.rate_bps == pytest.approx(10.23e6)
    assert job.eta_s == 83.0
    # percent fallback when size unknown
    job2 = SyncJob(id=2, backend="b", host="h", path="p", size=None)
    sm._update_progress(job2, "  1,000  45%  512.00kB/s  1:02:03")
    assert job2.progress == 0.45
    assert job2.eta_s == 3723.0


def test_file_done_line_updates_progress_but_not_eta():
    """rsync repeats the line with "(xfr#…)" whenever a file finishes,
    and there the time column is *elapsed*, not remaining."""
    job = SyncJob(id=1, backend="b", host="h", path="p", size=1000_000_000)
    sm = SyncManager()
    sm._update_progress(job, "    100,000,000  10%   10.00MB/s    0:00:09")
    assert job.eta_s == 9.0
    sm._update_progress(job, "  1,000,000,000 100%    9.28MB/s    0:20:34 (xfr#5, to-chk=0/10)")
    assert job.progress == 1.0            # progress still tracked
    assert job.eta_s == 9.0               # 20m34s was elapsed — not an ETA
    assert job.rate_bps == pytest.approx(10.00e6)
