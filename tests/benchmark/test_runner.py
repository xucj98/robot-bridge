"""Small CPU coverage for the audited bridge benchmark entry point."""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest
import yaml

from robot_bridge.benchmark import runner as runtime
from robot_bridge.benchmark.runner import BenchmarkRunner, InputNotReady, drawer_replay_plan, midpoint_check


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


def _prepared_manifest(tmp_path: Path, *, pending: bool = False, complete: bool = True) -> tuple[Path, Path, dict]:
    root = tmp_path / "RMBench"
    (root / "checkpoint" / "metadata").mkdir(parents=True)
    helper = Path(os.environ["RMBENCH_SOURCE_ROOT"]) / "script" / "eval_diagnostics.py"
    (root / "script").mkdir()
    (root / "script" / "eval_diagnostics.py").symlink_to(helper)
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
        manifest_path=manifest, run_id="fake-run", batch_id=kwargs.pop("batch_id", "run"),
        output_root=tmp_path / "eval_result", robot_url="ws://robot", policy_url="ws://policy",
        scheduler_command="true", source_roots={"RMBench": root}, robot_client_factory=lambda **_: robot,
        video_validator=lambda path, enabled: {"path": str(path), "enabled": enabled, "ok": path.exists() if enabled else not path.exists()},
        poll_interval=.001, episode_timeout=2, **kwargs,
    )


def _git_root(path: Path) -> Path:
    path.mkdir()
    for command in (["git", "init", "-q", str(path)], ["git", "-C", str(path), "config", "user.email", "test@example.invalid"],
                    ["git", "-C", str(path), "config", "user.name", "Test"]):
        subprocess.run(command, check=True)
    (path / "README").write_text("test\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(path), "add", "README"], check=True)
    subprocess.run(["git", "-C", str(path), "commit", "-qm", "test"], check=True)
    return path


def test_smoke_writes_two_rollouts_artifacts_and_owned_child_exits(tmp_path: Path):
    manifest, root, _ = _prepared_manifest(tmp_path)
    robot = _Robot()
    run_dir = _runner(tmp_path, manifest, root, robot, mode="smoke", bridge_root=_git_root(tmp_path / "bridge")).run()

    assert [(item["seed"], item["video"]["enabled"]) for item in robot.reset_requests] == [(100000, True), (100001, False)]
    assert all(item["config"]["overrides"]["test_num"] == 100 for item in robot.reset_requests)
    assert robot.closed and (run_dir / "episode0.mp4").is_file() and not (run_dir / "episode1.mp4").exists()
    assert all((run_dir / name).is_file() for name in ("_result.txt", "eval_log.txt", "stdout.log", "command.txt", "config.yaml",
                                                       "episode_diagnostics.jsonl", "diagnostics_summary.json", "checkpoint_metadata/inheritance.json"))
    assert (run_dir / "checkpoint_metadata" / "train_config.yaml").is_file()
    config = yaml.safe_load((run_dir / "config.yaml").read_text())
    assert config["usr_args"]["test_num"] == config["effective_settings"]["test_num"] == 2
    assert config["profile"]["fixed"]["test_num"] == 100
    assert config["effective_settings"]["episode_video_enabled"] == [True, False]
    events = [json.loads(line) for line in (run_dir / "processes.jsonl").read_text().splitlines()]
    assert all(item["reason"] == "episode_terminal" for item in events if item["event"] == "exit")
    assert sum(item["event"] == "start" for item in events) == sum(item["event"] == "exit" for item in events) == 2


def test_rejected_seed_retries_but_accepted_reset_error_is_retained(tmp_path: Path):
    manifest, root, _ = _prepared_manifest(tmp_path)
    with pytest.raises(runtime.EpisodeFailure, match="accepted_reset_error"):
        _runner(tmp_path, manifest, root, _Robot(reject_first=True, reset_error_once=True), mode="smoke", bridge_root=_git_root(tmp_path / "bridge")).run()
    run_dir = tmp_path / "eval_result" / "run" / "fake-run"
    assert json.loads((run_dir / "diagnostics_summary.json").read_text())["benchmark"]["status"] == "failed"

    records = [json.loads(line) for line in (run_dir / "episode_diagnostics.jsonl").read_text().splitlines()]
    preflight = [json.loads(line) for line in (run_dir / "seed_preflight.jsonl").read_text().splitlines()]
    assert [item["seed"] for item in records] == [100001]
    assert records[0]["diagnostics"]["primary_failure_reason"] == "accepted_reset_error"
    assert preflight[0]["accepted"] is False


def test_formal_runs_100_and_records_50_and_100_gates(tmp_path: Path):
    manifest, root, _ = _prepared_manifest(tmp_path)
    bridge = _git_root(tmp_path / "bridge")
    smoke_dir = _runner(tmp_path, manifest, root, _Robot(), mode="smoke", batch_id="smoke", bridge_root=bridge).run()
    formal_dir = _runner(tmp_path, manifest, root, _Robot(), mode="formal", batch_id="formal", bridge_root=bridge,
                         gpu="0", smoke_run_dir=smoke_dir).run()

    assert len((formal_dir / "episode_diagnostics.jsonl").read_text().splitlines()) == 100
    checks = [json.loads(line) for line in (formal_dir / "midpoint_checks.jsonl").read_text().splitlines()]
    assert [item["accepted_episodes"] for item in checks] == [50, 100] and all(item["triggered"] for item in checks)
    assert yaml.safe_load((formal_dir / "config.yaml").read_text())["smoke_verification"]["path"] == str(smoke_dir)


def test_unready_formal_input_and_drawer_are_blocked_and_mem0_style_baseline_is_labeled(tmp_path: Path):
    manifest, root, payload = _prepared_manifest(tmp_path, pending=True, complete=False)
    with pytest.raises(InputNotReady, match="transfer"):
        _runner(tmp_path, manifest, root, _Robot(), mode="formal", gpu="0", bridge_root=_git_root(tmp_path / "bridge")).run()
    assert not (tmp_path / "eval_result").exists()
    assert len(drawer_replay_plan(payload, "drawer-model", formal=False)["episodes"]) == 5
    with pytest.raises(InputNotReady, match="content-tree hash"):
        drawer_replay_plan(payload, "drawer-model", formal=True)
    check = midpoint_check(payload["simulation_runs"][0], [{"diagnostics": {"success": False}}] * 50)
    assert check["comparisons"][0]["available"] is False and check["comparisons"][1]["available"] is True


@pytest.mark.parametrize("successes,trigger", [(18, False), (23, False), (24, True), (12, True), (13, False)])
def test_gate_uses_exact_main_baseline_only(successes, trigger):
    run = {"baseline": {"complete": True, "success": 36, "total": 100, "first_50": {"success": 0, "total": 50}}}
    assert midpoint_check(run, [{"diagnostics": {"success": i < successes}} for i in range(50)])["triggered"] is trigger


def test_preserves_task_failure_reason():
    task = runtime._DiagnosticTask("task", {"failure_reason": "step_limit"}, {"primary_failure_reason": "button_not_pressed"}, None, None)
    assert task.get_eval_diagnostics(False)["primary_failure_reason"] == "button_not_pressed"


def test_content_hash_matches_dirty_then_committed_content(tmp_path):
    root = _git_root(tmp_path / "bridge")
    (root / "new.py").write_text("value = 1\n")
    dirty = runtime.source_content_hash(root)
    subprocess.run(["git", "-C", str(root), "add", "."], check=True)
    subprocess.run(["git", "-C", str(root), "commit", "-qm", "new"], check=True)
    assert runtime.source_content_hash(root) == dirty
    (root / "new.py").write_text("value = 2\n")
    assert runtime.source_content_hash(root) != dirty


def test_episode_prompt_uses_reset_text_and_rejects_real_robot(tmp_path):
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


def test_smoke_accepts_task_failure_but_rejects_changed_code(tmp_path):
    manifest, root, _ = _prepared_manifest(tmp_path)
    bridge = _git_root(tmp_path / "bridge")
    run_dir = _runner(tmp_path, manifest, root, _Robot(), mode="smoke", bridge_root=bridge).run()
    path = run_dir / "episode_diagnostics.jsonl"
    records = runtime._jsonl(path)
    for record in records:
        record["result"] = "Fail"
        record["diagnostics"]["success"] = False
    path.write_text("".join(json.dumps(record) + "\n" for record in records))
    runtime.validate_smoke_run(run_dir, "fake-run", runtime.sha256_file(manifest), bridge)
    (bridge / "README").write_text("changed\n")
    with pytest.raises(InputNotReady, match="source content differs"):
        runtime.validate_smoke_run(run_dir, "fake-run", runtime.sha256_file(manifest), bridge)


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
        rows[0].pop("size")  # static-hashes evidence has no sizes
    assert verify_checkpoint_files(tmp_path, rows, digest, method=method)["verified_bytes"] == 7
    path.write_bytes(b"changed")
    with pytest.raises(runtime.ArtifactError, match="differs from audit"):
        verify_checkpoint_files(tmp_path, rows, digest, method=method)
