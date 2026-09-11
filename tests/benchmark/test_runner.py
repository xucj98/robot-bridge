"""CPU coverage for the bridge lifecycle runner without an RMBench result schema."""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
from pathlib import Path

import pytest

from robot_bridge.benchmark import runner as runtime
from robot_bridge.benchmark.runner import BenchmarkRunner, InputNotReady, drawer_replay_plan


def _status(success: bool = True, terminal: bool = True, state: str | None = None) -> dict:
    return {
        "state": state or ("success" if success else "failed"),
        "terminal": terminal,
        "success": success,
        "logical_step": 3,
        "failure_reason": None if success else "reset_failed",
    }


class _Robot:
    def __init__(self, *, reject_first: bool = False, reset_error_once: bool = False):
        self.reject_first, self.reset_error_once = reject_first, reset_error_once
        self.reset_requests: list[dict] = []
        self.current: dict | None = None
        self.closed = False

    def _finalize_video(self) -> None:
        if self.current and self.current["video"]["enabled"]:
            Path(self.current["video"]["output_path"]).write_bytes(b"video")

    def call(self, request: dict, **_kwargs) -> dict:
        if request["cmd"] == "get_metadata":
            return {"status": "ok", "metadata": {"controller": "fake"}}
        if request["cmd"] == "reset":
            self._finalize_video()
            self.reset_requests.append(request)
            if self.reject_first:
                self.reject_first = False
                return {"status": "ok", "accepted": False, "episode_status": _status(False, False, "rejected")}
            self.current = request
            if self.reset_error_once:
                self.reset_error_once = False
                return {"status": "error", "episode_status": _status(False), "diagnostics": {"success": False}}
            return {"status": "ok", "accepted": True, "episode_info": {"id": request["episode_id"]},
                    "episode_status": _status(False, False, "ready"), "diagnostics": {}}
        if request["cmd"] == "get_episode_status":
            self._finalize_video()
            return {"status": "ok", "episode_status": _status()}
        if request["cmd"] == "get_obs":
            return {"status": "ok", "obs": {"episode_status": _status(), "diagnostics": {"success": True}}}
        raise AssertionError(request)

    def close(self) -> None:
        self.closed = True


def _recorder_file(tmp_path: Path) -> Path:
    path = tmp_path / "recorder.py"
    path.write_text(
        '''import json
from pathlib import Path

class Recorder:
    def __init__(self, context):
        self.run_dir = Path(__file__).parent / "recorded" / context["experiment_group"] / context.get("result_run", context["run_id"])
        self.run_dir.mkdir(parents=True)
        self.events, self.context, self.finished = [], dict(context), None

    def path_for(self, kind, **context):
        path = self.run_dir / "paths" / f"{kind}-{context.get('episode_id', context.get('ordinal', 'run'))}"
        path.parent.mkdir(exist_ok=True)
        return path

    def event(self, kind, payload):
        self.events.append((kind, dict(payload)))

    def save(self, kind, payload, **context):
        path = self.path_for(kind, **context)
        path.write_text(json.dumps(payload), encoding="utf-8")
        return path

    def update_context(self, context):
        self.context = dict(context)

    def finish(self, **kwargs):
        self.finished = kwargs

def create_result_recorder(context):
    return Recorder(context)
''',
        encoding="utf-8",
    )
    return path


def _prepared_manifest(tmp_path: Path, *, pending: bool = False, complete: bool = True) -> tuple[Path, Path, dict]:
    root = tmp_path / "RMBench"
    (root / "checkpoint" / "metadata").mkdir(parents=True)
    (root / "checkpoint" / "metadata" / "train_config.yaml").write_text("name: fake\n", encoding="utf-8")
    checkpoint = {"id": "checkpoint", "path": "RMBench/checkpoint", "metadata": {"path": "RMBench/checkpoint/metadata"},
                  "tree_hash": {"status": "ready", "digest": "a" * 64}}
    if pending:
        checkpoint.update(transfer={"status": "in_progress"}, tree_hash={"status": "pending_after_transfer"})
    payload = {
        "schema_version": 1,
        "stage": {"status": "test"},
        "checkpoints": [checkpoint],
        "run_profiles": {"simulation": {"fixed": {"task_name": "swap_blocks", "task_config": "demo_clean",
            "policy_name": "fake", "instruction_type": "unseen", "seed": 0, "test_num": 100,
            "eval_video_log": True, "eval_video_count": 1}}},
        "simulation_runs": [{"id": "fake-run", "profile": "simulation", "checkpoint_ref": "checkpoint",
            "baseline": {"success": 36, "total": 100, "complete": complete, "first_50": {"success": 25, "total": 50}}}],
        "drawer_offline_replay": {"dataset": {"content_tree_hash": {"status": "pending"}}, "models": ["drawer-model"],
            "episodes": [{"episode_index": index, "name": name} for index, name in enumerate(("one", "two", "three", "four", "five"))]},
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path, root, payload


def _runner(tmp_path: Path, manifest: Path, root: Path, robot: _Robot, **kwargs) -> BenchmarkRunner:
    return BenchmarkRunner(
        manifest_path=manifest, run_id="fake-run", experiment_group=kwargs.pop("experiment_group", "unified_runtime_reproduction_20260908"),
        result_recorder=kwargs.pop("result_recorder", _recorder_file(tmp_path)),
        robot_url="ws://robot", policy_url="ws://policy", scheduler_command="true", source_roots={"RMBench": root},
        robot_client_factory=lambda **_: robot,
        video_validator=lambda path, enabled: {"path": str(path), "enabled": enabled, "ok": path.exists() if enabled else not path.exists()},
        poll_interval=.001, episode_timeout=2, **kwargs,
    )


def _git_root(path: Path) -> Path:
    path.mkdir(exist_ok=True)
    for command in (["git", "init", "-q", str(path)], ["git", "-C", str(path), "config", "user.email", "test@example.invalid"],
                    ["git", "-C", str(path), "config", "user.name", "Test"]):
        subprocess.run(command, check=True)
    (path / "README").write_text("test\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "README"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-qm", "test"], check=True)
    return path


def test_smoke_keeps_reset_scheduler_and_video_lifecycle(tmp_path: Path):
    manifest, root, _ = _prepared_manifest(tmp_path)
    robot = _Robot()
    runner = _runner(tmp_path, manifest, root, robot, mode="smoke", bridge_root=_git_root(tmp_path / "bridge"))
    run_dir = runner.run()

    assert run_dir.parts[-2:] == ("unified_runtime_reproduction_20260908", "fake-run")
    assert "result_run" not in runner.result_recorder.context
    assert [(item["seed"], item["video"]["enabled"]) for item in robot.reset_requests] == [(100000, True), (100001, False)]
    assert all(item["config"]["overrides"]["test_num"] == 100 for item in robot.reset_requests)
    assert robot.closed and runner.result_recorder.finished["status"] == "completed"
    assert [kind for kind, _ in runner.result_recorder.events].count("process") == 4
    assert [kind for kind, _ in runner.result_recorder.events].count("episode") == 2
    assert runner._context({}, {}, {"task_name": "swap_blocks", "task_config": "demo_clean"})["result_run"] == "fake-run"


def test_diagnostic_runs_one_original_episode_without_smoke_semantics(tmp_path: Path):
    manifest, root, _ = _prepared_manifest(tmp_path)
    robot = _Robot()
    runner = _runner(
        tmp_path,
        manifest,
        root,
        robot,
        mode="diagnostic",
        diagnostic_episode=17,
        bridge_root=_git_root(tmp_path / "bridge"),
    )

    runner.run()

    assert [(item["episode_id"], item["seed"], item["video"]["enabled"]) for item in robot.reset_requests] == [(17, 100017, False)]
    assert runner.result_recorder.context["target_episodes"] == 1
    assert runner.result_recorder.context["diagnostic"] == {
        "episode_id": 17,
        "seed": 100017,
        "purpose": "first_observation_timeline",
    }
    assert [kind for kind, _ in runner.result_recorder.events].count("episode") == 1


def test_runtime_records_actual_rmbench_execution_tree_separately_from_manifest(tmp_path: Path):
    manifest, root, _ = _prepared_manifest(tmp_path)
    root = _git_root(root)
    runner = _runner(tmp_path, manifest, root, _Robot(), mode="smoke", bridge_root=_git_root(tmp_path / "bridge"))

    runner.run()

    execution_tree = runner.result_recorder.context["runtime"]["rmbench_execution_tree"]
    assert execution_tree == {
        "root": str(root.resolve()),
        "git_commit": subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"], check=True, text=True, capture_output=True
        ).stdout.strip(),
    }
    # The manifest lives outside the execution tree, so its source identity
    # remains a separate field rather than being mistaken for the launcher HEAD.
    assert runner.result_recorder.context["input_manifest"]["source_commit"] == "unknown"


def test_result_run_is_delegated_without_changing_manifest_selection(tmp_path: Path):
    manifest, root, _ = _prepared_manifest(tmp_path)
    runner = _runner(tmp_path, manifest, root, _Robot(), mode="smoke", result_run="opaque-smoke",
                     bridge_root=_git_root(tmp_path / "bridge"))

    run_dir = runner.run()

    assert runner.run_id == "fake-run"
    assert runner.result_recorder.context["result_run"] == "opaque-smoke"
    assert run_dir.parts[-2:] == ("unified_runtime_reproduction_20260908", "opaque-smoke")
    assert runner._context({}, {}, {"task_name": "swap_blocks", "task_config": "demo_clean"})["result_run"] == "opaque-smoke"


def test_child_command_expands_opaque_result_run_after_tokenizing(tmp_path: Path):
    events = []
    supervisor = runtime._Supervisor(
        tmp_path,
        {},
        events.append,
        lambda _text: None,
        lambda role, ordinal: tmp_path / f"{role}-{ordinal}.log",
    )
    workspace = tmp_path / "workspace with spaces"
    result_run = "formal run's leaf"
    expected_warp = f"WARP_CACHE_PATH={workspace}/warp-cache/{result_run}/robot"
    expected_log = f"params.worker_log_path={workspace}/warp-cache/{result_run}/robot/rmbench_sim_worker.stderr.log"
    command = shlex.join([sys.executable, "-c", "pass", expected_warp.replace(result_run, "{result_run}"),
                          expected_log.replace(result_run, "{result_run}")])

    child = supervisor.start("robot", command, {"result_run": result_run})
    child.process.wait(timeout=2)
    supervisor.observe(child, "test_complete")

    assert events[0]["command"] == [sys.executable, "-c", "pass", expected_warp, expected_log]


def test_rejected_seed_retries_and_retains_accepted_reset_failure(tmp_path: Path):
    manifest, root, _ = _prepared_manifest(tmp_path)
    runner = _runner(tmp_path, manifest, root, _Robot(reject_first=True, reset_error_once=True), mode="smoke",
                     bridge_root=_git_root(tmp_path / "bridge"))
    with pytest.raises(runtime.EpisodeFailure, match="accepted_reset_error"):
        runner.run()
    episodes = [payload for kind, payload in runner.result_recorder.events if kind == "episode"]
    assert [item["seed"] for item in episodes] == [100001]
    assert episodes[0]["reason"] == "accepted_reset_error"
    assert runner.result_recorder.finished["status"] == "failed"


def test_unready_formal_input_and_drawer_are_blocked(tmp_path: Path):
    manifest, root, payload = _prepared_manifest(tmp_path, pending=True, complete=False)
    with pytest.raises(InputNotReady, match="transfer"):
        _runner(tmp_path, manifest, root, _Robot(), mode="formal", gpu="0", bridge_root=_git_root(tmp_path / "bridge")).run()
    assert len(drawer_replay_plan(payload, "drawer-model", formal=False)["episodes"]) == 5
    with pytest.raises(InputNotReady, match="content-tree hash"):
        drawer_replay_plan(payload, "drawer-model", formal=True)


def test_episode_prompt_uses_reset_text_and_rejects_real_robot(tmp_path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("benchmark_scheduler_entry", Path(__file__).parents[2] / "scripts/run_scheduler.py")
    entry = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(entry)
    path = tmp_path / "episode.json"
    path.write_text(json.dumps({"instruction": "move seed-specific blue block"}))
    params = {"prompt": "stale"}
    entry.apply_episode_prompt("dm05_simulation", params, path)
    assert params["prompt"] == "move seed-specific blue block"
    params["prompt"] = "official global task"
    entry.apply_episode_prompt("mem0_simulation", params, path)
    assert params["prompt"] == "official global task"
    with pytest.raises(ValueError, match="only supported"):
        entry.apply_episode_prompt("openpi", params, path)
    path.write_text("{}")
    with pytest.raises(ValueError, match="nonempty instruction"):
        entry.apply_episode_prompt("mem0_simulation", params, path)


def test_content_hash_matches_dirty_then_committed_content(tmp_path: Path):
    root = _git_root(tmp_path / "bridge")
    (root / "new.py").write_text("value = 1\n")
    dirty = runtime.source_content_hash(root)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "new"], check=True)
    assert runtime.source_content_hash(root) == dirty
    (root / "new.py").write_text("value = 2\n")
    assert runtime.source_content_hash(root) != dirty


@pytest.mark.parametrize("method", ["json_rows", "sha256sum_lines"])
def test_startup_checkpoint_verifies_contents(tmp_path, method):
    import hashlib

    from robot_bridge.benchmark.provenance import verify_checkpoint_files
    path = tmp_path / "weight"
    path.write_bytes(b"weights")
    rows = [{"path": "weight", "size": 7, "sha256": runtime.sha256_file(path)}]
    payload = json.dumps(rows, sort_keys=True, separators=(",", ":")) if method == "json_rows" else f"{rows[0]['sha256']}  ./weight\n"
    digest = hashlib.sha256(payload.encode()).hexdigest()
    if method == "sha256sum_lines":
        rows[0].pop("size")
    assert verify_checkpoint_files(tmp_path, rows, digest, method=method)["verified_bytes"] == 7
    path.write_bytes(b"changed")
    with pytest.raises(runtime.ArtifactError, match="differs from audit"):
        verify_checkpoint_files(tmp_path, rows, digest, method=method)
