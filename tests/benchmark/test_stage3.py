"""Stage2 review regressions: real child, config resolution and simulation exit."""
import os
import shlex
import sys
from pathlib import Path

import pytest

from robot_bridge.benchmark import runner as r
from robot_bridge.benchmark.provenance import require_runtime_provenance
from robot_bridge.scheduler.simulation import SimulationSchedulerBase


@pytest.mark.parametrize("exit_code,stale", [(0, False), (3, False), (0, True), (3, True)])
def test_terminal_waits_for_final_update(tmp_path, exit_code, stale):
    events = []
    supervisor = r._Supervisor(tmp_path, tmp_path, os.environ, events.append, lambda _: None)
    marker = tmp_path / "updated"
    child = supervisor.start("scheduler", shlex.join([sys.executable, "-c",
        f"import time; from pathlib import Path; time.sleep(.1); Path({str(marker)!r}).touch(); raise SystemExit({exit_code})"]), {})
    class Terminal:
        calls = 0
        def call(self, _):
            self.calls += 1
            if stale and self.calls == 1:
                child.process.wait(timeout=2)
            status = {"terminal": not (stale and self.calls == 1), "success": True}
            return {"status": "ok", "episode_status": status, "obs": {"episode_status": status}}
    runner = object.__new__(r.BenchmarkRunner)
    runner.client, runner.supervisor = Terminal(), supervisor
    runner.episode_timeout, runner.poll_interval = 2, .01
    try:
        if exit_code:
            with pytest.raises(r.EpisodeFailure, match="scheduler (exit=3|exited with returncode 3)"):
                runner._wait(child)
        else:
            runner._wait(child)
        assert marker.exists() and child.process.returncode == exit_code
    finally:
        supervisor.close()


def test_simulation_finishes_iteration_before_stopping():
    scheduler = object.__new__(SimulationSchedulerBase)
    scheduler._iteration, scheduler._debug_iterations = 0, 0
    scheduler._episode_terminal = False
    updates = []
    def iteration():
        scheduler._episode_terminal = True  # final observation arrived
        updates.append("final policy update completed")
        return "ok"
    scheduler.run_iteration = iteration
    assert scheduler._loop_step() is False
    assert updates == ["final policy update completed"]


def test_content_identity_allows_commit_but_requires_content_and_environment():
    before = {"runtime": {"sources": {"bridge": {"commit": "old"}}, "source_files_sha256": {"worker": "a"}, "python_executable": "py"}}
    after = {"runtime": {"sources": {"bridge": {"commit": "new"}}, "source_files_sha256": {"worker": "a"}, "python_executable": "py"}}
    assert r.content_identity(before) == r.content_identity(after)
    after["runtime"]["source_files_sha256"]["worker"] = "b"
    assert r.content_identity(before) != r.content_identity(after)


def test_resolved_config_snapshot_cannot_reapply_env(tmp_path, monkeypatch):
    path = tmp_path / "scheduler.yaml"
    path.write_text("scheduler: dm05_simulation\nparams: {action_horizon: 30}\nenv_map: {params.action_horizon: REVIEW_HORIZON}\n")
    monkeypatch.setenv("REVIEW_HORIZON", "15")
    config, environment = r.resolved_scheduler_config(path)
    assert environment == {"REVIEW_HORIZON": "15"}
    assert config["params"]["action_horizon"] == 15
    assert "env_map" not in config


@pytest.mark.parametrize("controller", [False, True])
def test_absent_runtime_provenance_rejected(controller):
    with pytest.raises(r.ArtifactError, match="provenance is missing"):
        require_runtime_provenance({}, controller=controller)


@pytest.mark.parametrize("reason,runtime_error", [("video_finalize_error", {}), ("observation_error", {"type": "Error", "message": "failed"})])
def test_controller_error_cannot_become_normal_fail(tmp_path, reason, runtime_error):
    import io
    from types import SimpleNamespace
    runner = object.__new__(r.BenchmarkRunner)
    runner.files, runner.runtime_errors = SimpleNamespace(eval_log=io.StringIO()), []
    runner.recorder = r._diagnostics_recorder(Path(os.environ["RMBENCH_SOURCE_ROOT"]))(tmp_path)
    runner._record(0, 100000, "task", {"terminal": True, "failure_reason": reason}, {"runtime_error": runtime_error})
    assert runner.runtime_errors and len(runner.recorder.records) == 1
    assert runner.recorder.records[0]["diagnostics"]["runtime_error"]


def test_opendm_runtime_uses_service_evidence_and_requires_profile():
    identity = {"sha256": "a" * 64, "path": "profile"}
    runtime = {"source": {"commit": "commit", "content_sha256": "b" * 64},
               "interpreter": {"executable": "python", "packages": {"torch": "2.11"},
                               "binary": identity, "lock": identity, "profile_script": identity},
               "effective_settings": {"history": True}}
    metadata = {"model_family": "dm05", "service_info": {"runtime": runtime}}
    require_runtime_provenance(metadata)
    runtime["interpreter"]["profile_script"] = None
    with pytest.raises(r.ArtifactError, match="provenance is missing"):
        require_runtime_provenance(metadata)
