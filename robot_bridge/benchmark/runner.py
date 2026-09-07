"""Run audited RMBench simulations through Robot Server, Scheduler and Policy Server."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath
from types import SimpleNamespace
from typing import Any

import yaml

from robot_bridge.benchmark.artifacts import ArtifactError, copy_metadata, create_run_dir, json_safe, sha256_file
from robot_bridge.benchmark.provenance import (
    require_pinned_gitlinks,
    require_runtime_provenance,
    verify_audited_checkpoint,
    verify_audited_metadata,
)
from robot_bridge.config import apply_overrides, load_config
from robot_bridge.transport import WebSocketClient


class InputNotReady(RuntimeError):
    """A formal run lacks an audited, usable input."""


class EpisodeFailure(RuntimeError):
    """An accepted episode failed after seed preflight."""

    def __init__(self, reason: str, message: str, status: Mapping[str, Any] | None = None,
                 diagnostics: Mapping[str, Any] | None = None):
        super().__init__(message)
        self.reason, self.status, self.diagnostics = reason, dict(status or {}), dict(diagnostics or {})


def _git(root: Path, *args: str) -> str:
    try:
        return subprocess.run(["git", "-C", str(root), *args], check=True, text=True, capture_output=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def source_content_hash(root: Path) -> str:
    """Hash Git-visible contents, including dirty/untracked files; store no snapshot."""
    paths = subprocess.run(["git", "-C", str(root), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                           check=True, capture_output=True).stdout.split(b"\0")
    gitlinks = {entry.split(b"\t", 1)[1]: entry.split()[1].decode() for entry in
                subprocess.check_output(["git", "-C", str(root), "ls-files", "--stage", "-z"]).split(b"\0")
                if entry.startswith(b"160000 ")}
    digest = hashlib.sha256()
    for name in sorted(set(paths) - {b""}):
        path = root / os.fsdecode(name)
        if name in gitlinks:
            initialized = (path / ".git").exists()
            state = {"index_commit": gitlinks[name], "checkout_commit": _git(path, "rev-parse", "HEAD") if initialized else None,
                     "state": ("dirty" if _git(path, "status", "--porcelain") else "clean") if initialized else "uninitialized"}
            require_pinned_gitlinks({"gitlinks": {os.fsdecode(name): state}})
            digest.update(name + b"\0gitlink\0" + json.dumps(state, sort_keys=True).encode())
            continue
        if not path.exists() and not path.is_symlink():
            continue
        content = os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
        mode = b"symlink" if path.is_symlink() else b"executable" if path.stat().st_mode & 0o111 else b"file"
        digest.update(name + b"\0" + mode + b"\0" + hashlib.sha256(content).digest())
    return digest.hexdigest()


def content_identity(value: Any) -> Any:
    """Compare source bytes and environment; retain raw commits in artifacts."""
    if isinstance(value, Mapping):
        value = dict(value)
        if value.get("source_files_sha256") and value.get("sources"):
            value["sources"] = {name: {key: item for key, item in source.items() if key != "commit"}
                                for name, source in value["sources"].items()}
        proven = any(value.get(key) for key in ("content_sha256", "sha256", "source_files_sha256"))
        return {key: content_identity(item) for key, item in value.items()
                if not (proven and key in {"commit", "git_commit", "dirty", "git_status"})}
    if isinstance(value, list):
        return [content_identity(item) for item in value]
    return value


def resolved_scheduler_config(path: Path) -> tuple[dict, dict]:
    config = load_config(str(path))
    env_map = config.pop("env_map", {})
    return apply_overrides(config, env_map=env_map), {key: os.environ.get(key) for key in env_map.values()}


def write_run_config(path: Path, config: dict) -> None:
    """Keep the existing RMBench usr_args._runtime view without self-reference."""
    args, runtime = config["usr_args"], config["runtime"]
    args.update(config["effective_settings"])
    runtime["overrides"] = {key: value for key, value in args.items() if key != "_runtime"}
    runtime["components"] = {key: config[key] for key in ("robot_metadata", "policy_metadata", "recorder_source") if key in config}
    args["_runtime"] = dict(runtime)
    path.write_text(yaml.safe_dump(json_safe(config), allow_unicode=True, sort_keys=False), encoding="utf-8")


def _load_manifest(path: Path) -> dict[str, Any]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise InputNotReady(f"cannot read input manifest {path}: {exc}") from exc
    if not isinstance(data, dict) or data.get("schema_version") != 1:
        raise InputNotReady("unsupported unified runtime input manifest")
    return data


def _find(items: Any, identifier: str, kind: str) -> dict[str, Any]:
    for item in items or []:
        if isinstance(item, dict) and item.get("id") == identifier:
            return item
    raise InputNotReady(f"{kind} {identifier!r} is not in the input manifest")


def _profile(manifest: Mapping[str, Any], name: str) -> dict[str, Any]:
    profile = (manifest.get("run_profiles") or {}).get(name)
    if not isinstance(profile, dict) or not isinstance(profile.get("fixed"), dict):
        raise InputNotReady(f"run profile {name!r} has no fixed settings")
    return profile


def effective_settings(profile: Mapping[str, Any], run: Mapping[str, Any]) -> dict[str, Any]:
    fixed, overrides = profile["fixed"], run.get("overrides", {})
    if not isinstance(overrides, Mapping) or {"seed", "test_num"}.intersection(overrides):
        raise InputNotReady("seed and test_num are fixed by the audited profile")
    settings = dict(fixed)
    for key in ("task_name", "task_config", "instruction_type", "eval_video_log", "eval_video_count"):
        if key in overrides:
            settings[key] = overrides[key]
    return settings


def _ready(status: Any) -> bool:
    return str(status).lower() in {"ready", "complete", "completed", "verified", "verified_complete"}


def formal_input_problems(checkpoint: Mapping[str, Any]) -> list[str]:
    problems: list[str] = []
    transfer, tree, metadata, weight = (checkpoint.get(name) for name in ("transfer", "tree_hash", "metadata", "weight"))
    if isinstance(transfer, Mapping) and not _ready(transfer.get("status")):
        problems.append(f"checkpoint transfer is {transfer.get('status')!r}")
    if isinstance(tree, Mapping) and (not _ready(tree.get("status")) or not tree.get("digest")):
        problems.append(f"checkpoint tree hash is {tree.get('status')!r}")
    if isinstance(metadata, Mapping) and str(metadata.get("hash", "")).lower().startswith("pending"):
        problems.append("checkpoint metadata hash is pending")
    if isinstance(weight, Mapping) and not weight.get("sha256"):
        problems.append("checkpoint weight has no SHA-256")
    return problems


def _jsonl(path: Path) -> list[dict[str, Any]]:
    try:
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        raise InputNotReady(f"invalid JSONL {path}: {exc}") from exc


def validate_smoke_run(run_dir: Path, run_id: str, manifest_hash: str, bridge_root: Path) -> dict[str, Any]:
    required = ("_result.txt", "eval_log.txt", "stdout.log", "command.txt", "config.yaml", "episode_diagnostics.jsonl",
                "diagnostics_summary.json", "checkpoint_metadata/inheritance.json", "video_checks.jsonl", "processes.jsonl")
    missing = [name for name in required if not (run_dir / name).is_file()]
    if missing:
        raise InputNotReady("formal run is blocked by smoke evidence: missing " + ", ".join(missing))
    config = yaml.safe_load((run_dir / "config.yaml").read_text(encoding="utf-8")) or {}
    benchmark, input_manifest, runtime = (config.get(key, {}) for key in ("benchmark", "input_manifest", "runtime"))
    records, videos, processes = (_jsonl(run_dir / name) for name in ("episode_diagnostics.jsonl", "video_checks.jsonl", "processes.jsonl"))
    problems = []
    if benchmark.get("mode") != "smoke" or benchmark.get("run_id") != run_id or benchmark.get("target_episodes") != 2:
        problems.append("wrong smoke config")
    if input_manifest.get("sha256") != manifest_hash:
        problems.append("manifest hash differs")
    if len(records) != 2 or any(record.get("diagnostics", {}).get("runtime_error") for record in records):
        problems.append("two normally completed accepted rollouts are required")
    video_by_episode = {record.get("episode_id"): record for record in videos}
    if any(not video_by_episode.get(index, {}).get("ok") or video_by_episode[index].get("enabled") is not enabled
           for index, enabled in ((0, True), (1, False))):
        problems.append("video ON/OFF evidence is incomplete")
    starts = {(item.get("role"), item.get("ordinal"), item.get("pid")) for item in processes if item.get("event") == "start"}
    exits = {(item.get("role"), item.get("ordinal"), item.get("pid")) for item in processes if item.get("event") == "exit"}
    if sum(item.get("role") == "scheduler" and item.get("event") == "start" for item in processes) != 2 or not starts <= exits:
        problems.append("owned child exit evidence is incomplete")
    summary = json.loads((run_dir / "diagnostics_summary.json").read_text(encoding="utf-8"))
    if (summary.get("benchmark") or {}).get("status") != "completed":
        problems.append("smoke did not complete")
    smoke_commit = runtime.get("bridge_commit")
    if runtime.get("bridge_content_sha256") != source_content_hash(bridge_root):
        problems.append("smoke tested source content differs from formal source")
    if problems:
        raise InputNotReady("formal run is blocked by smoke evidence: " + "; ".join(problems))
    return {"path": str(run_dir), "config_sha256": sha256_file(run_dir / "config.yaml"), "bridge_commit": smoke_commit}


def drawer_replay_plan(manifest: Mapping[str, Any], model_id: str, formal: bool) -> dict[str, Any]:
    replay = manifest.get("drawer_offline_replay") or {}
    episodes, dataset = replay.get("episodes"), replay.get("dataset") or {}
    if model_id not in replay.get("models", []) or not isinstance(episodes, list) or len(episodes) != 5:
        raise InputNotReady("drawer replay plan is not the audited five-episode plan")
    identities = [(item.get("episode_index"), item.get("name")) for item in episodes if isinstance(item, Mapping)]
    if len(identities) != 5 or len(set(identities)) != 5 or any(not isinstance(name, str) for _, name in identities):
        raise InputNotReady("drawer replay plan has invalid episode identities")
    if formal:
        content_hash = dataset.get("content_tree_hash") if isinstance(dataset, Mapping) else {}
        if not isinstance(content_hash, Mapping) or not _ready(content_hash.get("status")):
            raise InputNotReady("drawer input content-tree hash is pending; formal replay is forbidden")
        checkpoint = _find(manifest.get("checkpoints"), model_id, "checkpoint")
        if problems := formal_input_problems(checkpoint):
            raise InputNotReady("drawer replay is blocked: " + "; ".join(problems))
    return {"model": model_id, "dataset": dataset, "episodes": episodes, "requirements": replay.get("replay_requirements", [])}


def midpoint_check(run: Mapping[str, Any], records: list[dict[str, Any]]) -> dict[str, Any] | None:
    count = len(records)
    if count not in {50, 100}:
        return None
    successes = sum(bool(record["diagnostics"].get("success")) for record in records)
    observed = successes / count
    baseline, comparisons = run.get("baseline") or {}, []
    if baseline.get("complete"):
        rate = int(baseline["success"]) / int(baseline["total"])
        comparisons.append({"name": "complete_historical_baseline", "available": True,
                            "baseline_rate": rate, "absolute_delta_percentage_points": abs(observed - rate) * 100,
                            "triggered": 10 * abs(successes * int(baseline["total"]) - int(baseline["success"]) * count) > count * int(baseline["total"])})
    else:
        comparisons.append({"name": "complete_historical_baseline", "available": False,
                            "note": "历史 100 episode baseline 不完整；不可作为主要比较。"})
    if count == 50:
        first = baseline.get("first_50") or {}
        if {"success", "total"} <= first.keys():
            rate = int(first["success"]) / int(first["total"])
            comparisons.append({"name": "fixed_seed_first_50_auxiliary", "available": True,
                                "baseline_rate": rate, "absolute_delta_percentage_points": abs(observed - rate) * 100,
                                "triggered": 10 * abs(successes * int(first["total"]) - int(first["success"]) * count) > count * int(first["total"])})
    return {"accepted_episodes": count, "observed": {"success": round(observed * count), "total": count, "rate": observed},
            "threshold_percentage_points": 10, "comparisons": comparisons,
            "triggered": bool(comparisons[0].get("triggered"))}


@dataclass
class _Child:
    role: str
    ordinal: int
    process: subprocess.Popen
    log: Any
    exited: bool = False


class _Supervisor:
    def __init__(self, run_dir: Path, cwd: Path, env: Mapping[str, str], event: Callable[[dict[str, Any]], None], note: Callable[[str], None]):
        self.run_dir, self.cwd, self.env, self.event, self.note, self.children = run_dir, cwd, dict(env), event, note, []

    def start(self, role: str, command: str, context: Mapping[str, str]) -> _Child:
        try:
            argv = shlex.split(command.format_map(context))
        except KeyError as exc:
            raise InputNotReady(f"unknown child command placeholder {exc.args[0]!r}") from exc
        if not argv:
            raise InputNotReady("empty child command")
        ordinal = len(self.children)
        directory = self.run_dir / "processes"
        directory.mkdir(exist_ok=True)
        log = (directory / f"{ordinal:03d}-{role}.stdout.log").open("wb")
        try:
            process = subprocess.Popen(argv, cwd=self.cwd, env=self.env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        except Exception:
            log.close()
            raise
        child = _Child(role, ordinal, process, log)
        self.children.append(child)
        self.event({"event": "start", "role": role, "ordinal": ordinal, "pid": process.pid, "command": argv})
        return child

    def _finish(self, child: _Child, reason: str) -> int | None:
        if child.exited:
            return child.process.returncode
        code = child.process.poll()
        if code is None:
            raise RuntimeError("cannot finish a live child")
        child.exited = True
        child.log.close()
        self.event({"event": "exit", "role": child.role, "ordinal": child.ordinal, "pid": child.process.pid,
                    "returncode": code, "reason": reason})
        return code

    def observe(self, child: _Child, reason: str) -> int | None:
        return None if child.process.poll() is None else self._finish(child, reason)

    def stop(self, child: _Child, reason: str) -> int | None:
        # A launcher can exit before its descendants; its process group is still ours.
        try:
            os.killpg(child.process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(child.process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        child.process.wait(timeout=2)
        return self._finish(child, reason)

    def close(self) -> None:
        for child in reversed(self.children):
            try:
                self.stop(child, "runner_shutdown")
            except Exception as exc:  # noqa: BLE001 - cleanup must retain the original failure
                self.note(f"child cleanup failed for {child.role}: {exc}")


class _Files:
    def __init__(self, run_dir: Path, task: str, policy: str, task_config: str, run_id: str):
        self.run_dir = run_dir
        self.stdout = (run_dir / "stdout.log").open("w", encoding="utf-8")
        self.eval_log = (run_dir / "eval_log.txt").open("w", encoding="utf-8")
        self.preflight = (run_dir / "seed_preflight.jsonl").open("w", encoding="utf-8")
        self.processes = (run_dir / "processes.jsonl").open("w", encoding="utf-8")
        self.videos = (run_dir / "video_checks.jsonl").open("w", encoding="utf-8")
        self.eval_log.write(f"Eval log for {task} | {policy} | {task_config} | {run_id}\nTimestamp: {datetime.now().astimezone():%Y-%m-%d %H:%M:%S}\n\n")

    @staticmethod
    def _write(handle: Any, payload: Mapping[str, Any]) -> None:
        handle.write(json.dumps(json_safe(dict(payload)), ensure_ascii=False, sort_keys=True) + "\n")
        handle.flush()

    def note(self, text: str) -> None:
        line = f"{datetime.now().astimezone().isoformat(timespec='seconds')} {text}"
        print(line, flush=True)
        self.stdout.write(line + "\n")
        self.stdout.flush()

    def close(self) -> None:
        for handle in (self.stdout, self.eval_log, self.preflight, self.processes, self.videos):
            handle.close()


class _DiagnosticTask:
    def __init__(self, task_name: str, status: Mapping[str, Any], diagnostics: Mapping[str, Any], reason: str | None, error: str | None):
        self.task_name, self.status, self.diagnostics, self.reason, self.error = task_name, dict(status), dict(diagnostics), reason, error

    def get_eval_diagnostics(self, success: bool) -> dict[str, Any]:
        result = dict(self.diagnostics)
        result["success"] = bool(success)
        result["conditions"] = result.get("conditions") if isinstance(result.get("conditions"), Mapping) else {}
        result["metrics"] = result.get("metrics") if isinstance(result.get("metrics"), Mapping) else {}
        result["events"] = result.get("events") if isinstance(result.get("events"), list) else []
        if "logical_step" in self.status:
            result["metrics"].setdefault("episode_length", self.status["logical_step"])
        result["episode_status"] = self.status
        result["primary_failure_reason"] = "success" if success else self.reason or result.get("primary_failure_reason") or self.status.get("failure_reason") or "unspecified_failure"
        if self.error:
            result["runtime_error"] = {"reason": self.reason, "message": self.error,
                                       "task_failure_reason": self.diagnostics.get("primary_failure_reason")}
        return result


def _diagnostics_recorder(root: Path):
    path = root / "script" / "eval_diagnostics.py"
    if not path.is_file():
        raise InputNotReady(f"RMBench diagnostics helper is unavailable: {path}")
    spec = importlib.util.spec_from_file_location("robot_bridge_rmbench_diagnostics", path)
    if spec is None or spec.loader is None:
        raise InputNotReady(f"cannot load RMBench diagnostics helper: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.EvalDiagnosticsRecorder


class BenchmarkRunner:
    def __init__(self, *, manifest_path: str | Path, run_id: str, batch_id: str, output_root: str | Path,
                 robot_url: str, policy_url: str, scheduler_command: str, mode: str,
                 robot_command: str | None = None, policy_command: str | None = None,
                 source_roots: Mapping[str, str | Path] | None = None, gpu: str | None = None,
                 scheduler_config: str | Path | None = None,
                 smoke_run_dir: str | Path | None = None, episode_timeout: float = 900, poll_interval: float = .5, startup_timeout: float = 600, reset_timeout: float = 330,
                 robot_client_factory: Callable[..., Any] = WebSocketClient,
                 video_validator: Callable[[Path, bool], dict[str, Any]] | None = None,
                 bridge_root: str | Path | None = None):
        if mode not in {"smoke", "formal"} or episode_timeout <= 0 or poll_interval <= 0 or startup_timeout <= 0 or not math.isfinite(startup_timeout):
            raise ValueError("invalid benchmark mode or timeout")
        self.manifest_path, self.run_id, self.batch_id = Path(manifest_path).resolve(), run_id, batch_id
        self.output_root, self.robot_url, self.policy_url = Path(output_root).resolve(), robot_url, policy_url
        self.scheduler_command, self.mode = scheduler_command, mode
        self.scheduler_config = Path(scheduler_config).resolve() if scheduler_config else None
        self.robot_command, self.policy_command, self.gpu = robot_command, policy_command, gpu
        self.smoke_run_dir = Path(smoke_run_dir).resolve() if smoke_run_dir else None
        self.episode_timeout, self.poll_interval, self.robot_client_factory = episode_timeout, poll_interval, robot_client_factory
        if reset_timeout <= 0 or not math.isfinite(reset_timeout):
            raise ValueError("reset_timeout must be positive and finite")
        self.reset_timeout = reset_timeout
        self.startup_timeout = startup_timeout
        self.video_validator = video_validator or self._validate_video
        self.bridge_root = Path(bridge_root or Path(__file__).resolve().parents[2]).resolve()
        self.roots = {name: Path(value).expanduser().resolve() for name, value in (source_roots or {}).items()}
        self.files: _Files | None = None
        self.recorder: Any = None
        self.supervisor: _Supervisor | None = None
        self.client: Any = None
        self.video_expectations: list[dict[str, Any]] = []
        self.video_errors: list[str] = []
        self.midpoints: list[dict[str, Any]] = []
        self.runtime_errors: list[str] = []

    @staticmethod
    def _validate_video(path: Path, enabled: bool) -> dict[str, Any]:
        if not enabled:
            return {"path": str(path), "enabled": False, "ok": not path.exists()}
        if not path.is_file() or not path.stat().st_size:
            return {"path": str(path), "enabled": True, "ok": False, "reason": "missing_or_empty"}
        try:
            import cv2
            capture = cv2.VideoCapture(str(path))
            frames, readable = int(capture.get(cv2.CAP_PROP_FRAME_COUNT)), capture.read()[0]
            capture.release()
            return {"path": str(path), "enabled": True, "ok": bool(frames and readable), "frames": frames}
        except Exception as exc:  # noqa: BLE001 - backend error is rollout evidence
            return {"path": str(path), "enabled": True, "ok": False, "reason": str(exc)}

    def _source(self, logical: str) -> Path | None:
        if Path(logical).is_absolute():
            raise ArtifactError(f"manifest paths must use an alias: {logical}")
        parts = logical.replace("\\", "/").split("/")
        if not parts or not parts[0] or any(part in {"", ".", ".."} for part in parts):
            raise ArtifactError(f"unsafe manifest path: {logical!r}")
        root = self.roots.get(parts[0])
        if root is None:
            return None
        path = (root.joinpath(*parts[1:])).resolve(strict=False)
        try:
            path.relative_to(root)
        except ValueError as exc:
            raise ArtifactError(f"manifest path escaped alias root: {logical!r}") from exc
        return path

    @staticmethod
    def _metadata_sources(run: Mapping[str, Any], checkpoint: Mapping[str, Any]) -> list[tuple[str, str, tuple[str, ...]]]:
        metadata = checkpoint.get("metadata") or {}
        candidates = tuple(str(metadata[key]) for key in ("path", "destination", "source") if isinstance(metadata, Mapping) and isinstance(metadata.get(key), str))
        path = checkpoint.get("path")
        if not candidates and isinstance(path, str) and not PurePosixPath(path).suffix:
            candidates = (path.rstrip("/") + "/metadata",)
        sources = [("checkpoint_metadata", "", candidates)] if candidates else []
        for name in ("command_source", "config_source"):
            if isinstance(run.get(name), str):
                sources.append((name, f"lineage/{name}", (run[name],)))
        return sources

    def _require_sources(self, sources: list[tuple[str, str, tuple[str, ...]]]) -> None:
        missing = [label for label, _, candidates in sources if not any((path := self._source(name)) and path.exists() for name in candidates)]
        if missing:
            raise InputNotReady("required metadata/config/command source is unavailable: " + ", ".join(missing))

    def _formal_gate(self, checkpoint: Mapping[str, Any], run_dir_hash: str) -> dict[str, Any]:
        if self.scheduler_config:
            for role, command in (("robot", self.robot_command), ("policy", self.policy_command)):
                if not command or Path(shlex.split(command)[0]).name in {"true", "echo", "false"}:
                    raise InputNotReady(f"formal run requires an actual {role} launch command")
        if problems := formal_input_problems(checkpoint):
            raise InputNotReady("formal run is blocked: " + "; ".join(problems))
        if self.gpu is None or not str(self.gpu).isdigit():
            raise InputNotReady("formal run requires one assigned integer GPU id")
        if _git(self.bridge_root, "status", "--porcelain"):
            raise InputNotReady("formal run requires a clean bridge commit")
        if self.smoke_run_dir is None:
            raise InputNotReady("formal run requires --smoke-run-dir")
        path = checkpoint.get("path")
        if not isinstance(path, str) or not (resolved := self._source(path)) or not resolved.exists():
            raise InputNotReady("formal run requires an available checkpoint under --source-root")
        return validate_smoke_run(self.smoke_run_dir, self.run_id, run_dir_hash, self.bridge_root)

    def _target(self, settings: Mapping[str, Any]) -> int:
        if self.mode == "smoke":
            return 2
        if int(settings.get("test_num", 100)) != 100:
            raise InputNotReady("formal runner requires test_num=100")
        return 100

    def _context(self, profile: Mapping[str, Any], checkpoint: Mapping[str, Any], settings: Mapping[str, Any], episode: int = -1,
                 seed: int = -1, video: Path | None = None) -> dict[str, str]:
        def source_path(value: Any) -> str:
            return str(self._source(value) or value) if isinstance(value, str) else ""
        assert self.files is not None
        return {"bridge_root": str(self.bridge_root), "manifest_path": str(self.manifest_path), "run_dir": str(self.files.run_dir),
                "robot_url": self.robot_url, "policy_url": self.policy_url, "gpu": "" if self.gpu is None else str(self.gpu),
                "episode_id": str(episode), "seed": str(seed), "video_output_path": "" if video is None else str(video),
                "episode_file": str(self.files.run_dir / f"episode{episode}.json"), "profile_config": source_path(profile.get("config")),
                "checkpoint_path": source_path(checkpoint.get("path")), "task_name": str(settings["task_name"]),
                "task_config": str(settings["task_config"])}

    def _record(self, episode: int, seed: int, task: str, status: Mapping[str, Any], diagnostics: Mapping[str, Any],
                reason: str | None = None, error: str | None = None) -> None:
        assert self.files is not None and self.recorder is not None
        controller_failure = status.get("failure_reason") in {"reset_failed", "take_action_error", "observation_error", "video_finalize_error"}
        if diagnostics.get("runtime_error") or controller_failure:
            reason = reason or status.get("failure_reason") or "controller_runtime_error"
            error = error or json.dumps(json_safe(diagnostics.get("runtime_error") or {"message": status["failure_reason"]}), ensure_ascii=False)
        if error:
            self.runtime_errors.append(f"episode {episode}: {reason}: {error}")
        success = bool(status.get("success")) and error is None
        record = self.recorder.record_episode(_DiagnosticTask(task, status, diagnostics, reason, error), episode, seed, success)
        self.files.eval_log.write(f"episode_id={episode}, seed={seed}, result={record['result']}, "
                                  f"failure_reason={record['diagnostics']['primary_failure_reason']}\n")
        self.files.eval_log.flush()

    def _check_videos(self, current_episode: int, final: bool = False) -> None:
        assert self.files is not None
        for item in self.video_expectations:
            if item["checked"] or (not final and item["episode_id"] >= current_episode):
                continue
            result = self.video_validator(item["path"], item["enabled"])
            result.update({"episode_id": item["episode_id"], "phase": "run_end" if final else "episode_terminal"})
            _Files._write(self.files.videos, result)
            item["checked"] = True
            if not result.get("ok"):
                self.video_errors.append(f"episode {item['episode_id']} video validation failed")

    def _midpoint(self, run: Mapping[str, Any]) -> None:
        assert self.files is not None
        check = midpoint_check(run, self.recorder.records)
        if check is None:
            return
        self.midpoints.append(check)
        with (self.files.run_dir / "midpoint_checks.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(json_safe(check), ensure_ascii=False, sort_keys=True) + "\n")
        if check["triggered"]:
            self.files.note("midpoint gate triggered; keeping the same seed sequence and configuration")

    def _check_service_children(self, phase: str):
        for child in self.supervisor.children:
            if child.role not in {"robot", "policy"}:
                continue
            if (code := self.supervisor.observe(child, f"service_exited_during_{phase}")) is not None:
                raise EpisodeFailure(f"service_{phase}_exit", f"{child.role} exited during {phase}: returncode={code}")

    def _connect_service(self, role: str, url: str):
        try:
            client = self.robot_client_factory(url=url, timeout=30.0, connect_timeout=self.startup_timeout, check_connect=lambda: self._check_service_children("startup"))
        except EpisodeFailure:
            raise
        except Exception as exc:
            raise EpisodeFailure("service_startup_failed", f"{role} not ready within {self.startup_timeout:g}s: {exc}") from exc
        return client

    def _wait(self, scheduler: _Child) -> tuple[dict[str, Any], dict[str, Any]]:
        assert self.client is not None and self.supervisor is not None
        deadline, latest = time.monotonic() + self.episode_timeout, {}
        rechecked_exit = False
        while True:
            try:
                response = self.client.call({"cmd": "get_episode_status"})
            except Exception as exc:
                self.supervisor.stop(scheduler, "robot_status_transport_error")
                raise EpisodeFailure("robot_status_transport_error", str(exc), latest) from exc
            if not isinstance(response, Mapping):
                self.supervisor.stop(scheduler, "invalid_episode_status")
                raise EpisodeFailure("invalid_episode_status", str(response), latest)
            status = response.get("episode_status")
            if response.get("status") != "ok" or not isinstance(status, Mapping):
                self.supervisor.stop(scheduler, "invalid_episode_status")
                raise EpisodeFailure("invalid_episode_status", str(response), status if isinstance(status, Mapping) else latest, response.get("diagnostics", {}))
            latest = dict(status)
            if latest.get("terminal"):
                try:
                    code = scheduler.process.wait(timeout=max(.01, deadline - time.monotonic()))
                except subprocess.TimeoutExpired as exc:
                    self.supervisor.stop(scheduler, "terminal_scheduler_timeout")
                    raise EpisodeFailure("terminal_scheduler_timeout", "scheduler did not finish its final update", latest) from exc
                self.supervisor.observe(scheduler, "episode_terminal")
                if code != 0:
                    raise EpisodeFailure("terminal_scheduler_error", f"scheduler exit={code}", latest)
                try:
                    final = self.client.call({"cmd": "get_obs"})
                    if final.get("status") == "ok" and isinstance(final.get("obs"), Mapping):
                        latest = dict(final["obs"].get("episode_status") or latest)
                        return latest, dict(final["obs"].get("diagnostics") or {})
                except Exception as exc:
                    raise EpisodeFailure("terminal_observation_error", str(exc), latest) from exc
                raise EpisodeFailure("terminal_observation_error", str(final), latest)
            if (code := self.supervisor.observe(scheduler, "scheduler_exited_before_terminal")) is not None:
                if code == 0 and not rechecked_exit:
                    rechecked_exit = True
                    continue  # The status snapshot can precede the last update and normal exit.
                raise EpisodeFailure("scheduler_exited_before_terminal", f"scheduler exited with returncode {code}", latest)
            if time.monotonic() >= deadline:
                self.supervisor.stop(scheduler, "episode_timeout")
                raise EpisodeFailure("episode_timeout", f"episode did not finish within {self.episode_timeout:.1f}s", latest)
            time.sleep(self.poll_interval)

    def _accepted_episode(self, episode: int, seed: int, task: str, profile: Mapping[str, Any], checkpoint: Mapping[str, Any],
                          settings: Mapping[str, Any], video: Path, enabled: bool) -> None:
        assert self.supervisor is not None
        status, diagnostics = {}, {}
        try:
            scheduler = self.supervisor.start("scheduler", self.scheduler_command, self._context(profile, checkpoint, settings, episode, seed, video))
            status, diagnostics = self._wait(scheduler)
            self._record(episode, seed, task, status, diagnostics)
        except EpisodeFailure as exc:
            self._record(episode, seed, task, exc.status, exc.diagnostics, exc.reason, str(exc))
        except Exception as exc:  # noqa: BLE001 - an accepted rollout must remain in artifacts
            self._record(episode, seed, task, status, diagnostics, "accepted_rollout_error", str(exc))
        self.video_expectations.append({"episode_id": episode, "path": video, "enabled": enabled, "checked": False})

    def _loop(self, run: Mapping[str, Any], profile: Mapping[str, Any], checkpoint: Mapping[str, Any], settings: Mapping[str, Any]) -> None:
        assert self.files is not None and self.client is not None
        task, overrides, seed, episode = str(settings["task_name"]), run.get("task_overrides", {}), 100000 * (1 + int(settings["seed"])), 0
        if not isinstance(overrides, Mapping):
            raise InputNotReady("task_overrides must be a mapping")
        while episode < self._target(settings):
            enabled = episode == 0 if self.mode == "smoke" else bool(settings.get("eval_video_log", True)) and episode < int(settings.get("eval_video_count", 0))
            video = self.files.run_dir / f"episode{episode}.mp4"
            request = {"cmd": "reset", "task": task, "config": {"task_config": settings["task_config"], "overrides": {**dict(overrides),
                       "test_num": settings["instruction_generation_num"],
                       "instruction_type": settings.get("instruction_type", "unseen")}},
                       "seed": seed, "episode_id": episode, "video": {"enabled": enabled, "output_path": str(video)}}
            try:
                response = self.client.call(request, timeout=self.reset_timeout, check_wait=lambda: self._check_service_children("reset"))
            except Exception as exc:
                _Files._write(self.files.preflight, {"episode_id": episode, "seed": seed, "accepted": None,
                                                     "acceptance": "unknown_after_reset_transport_error", "request": request, "error": str(exc)})
                raise EpisodeFailure("reset_transport_error", str(exc)) from exc
            if not isinstance(response, Mapping):
                raise EpisodeFailure("invalid_reset_response", str(response))
            status = response.get("episode_status") if isinstance(response.get("episode_status"), Mapping) else {}
            diagnostics = response.get("diagnostics") if isinstance(response.get("diagnostics"), Mapping) else {}
            accepted = response.get("accepted")
            _Files._write(self.files.preflight, {"episode_id": episode, "seed": seed, "accepted": accepted, "request": request, "response": response})
            self._check_videos(episode)
            if accepted is False:
                self.files.note(f"expert preflight rejected seed={seed}; trying next seed")
                seed += 1
                continue
            if response.get("status") != "ok":
                if status and status.get("state") != "rejected":
                    self._record(episode, seed, task, status, diagnostics, "accepted_reset_error", str(response))
                    self.video_expectations.append({"episode_id": episode, "path": video, "enabled": enabled, "checked": False})
                else:
                    raise EpisodeFailure("reset_error_without_acceptance", str(response), status, diagnostics)
            elif accepted is not True:
                raise EpisodeFailure("reset_response_missing_acceptance", str(response), status, diagnostics)
            elif status.get("terminal"):
                self._record(episode, seed, task, status, diagnostics)
                self.video_expectations.append({"episode_id": episode, "path": video, "enabled": enabled, "checked": False})
            else:
                episode_file = self.files.run_dir / f"episode{episode}.json"
                if isinstance(response.get("task_args"), Mapping):
                    self.config["task_args"] = response["task_args"]
                    self.config["task_args_episode_id"] = episode
                    write_run_config(self.files.run_dir / "config.yaml", self.config)
                episode_file.write_text(json.dumps(json_safe(response), ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                if self.scheduler_config and (not response.get("instruction") or not isinstance(response.get("task_args"), Mapping)):
                    self._record(episode, seed, task, status, diagnostics, "missing_episode_context",
                                 "controller reset must return instruction and resolved task_args")
                    raise EpisodeFailure("missing_episode_context", "controller reset must return instruction and resolved task_args")
                self._accepted_episode(episode, seed, task, profile, checkpoint, settings, video, enabled)
            episode, seed = episode + 1, seed + 1
            self._check_videos(episode)
            self._midpoint(run)
            if self.runtime_errors:
                raise EpisodeFailure("accepted_infrastructure_failure", "; ".join(self.runtime_errors))

    def run(self) -> Path:
        manifest = _load_manifest(self.manifest_path)
        run = _find(manifest.get("simulation_runs"), self.run_id, "simulation run")
        profile = _profile(manifest, str(run.get("profile", "")))
        settings = effective_settings(profile, run)
        settings["instruction_generation_num"] = int(profile["fixed"]["test_num"])
        if self.mode == "smoke":
            settings.update(test_num=2, eval_video_count=1, episode_video_enabled=[True, False])
        checkpoint = _find(manifest.get("checkpoints"), str(run.get("checkpoint_ref", "")), "checkpoint")
        if not (self.scheduler_command or self.scheduler_config) or not isinstance(settings.get("task_name"), str) or not isinstance(settings.get("task_config"), str):
            raise InputNotReady("scheduler command and task settings are required")
        if "RMBench" not in self.roots:
            raise InputNotReady("--source-root RMBench=PATH is required")
        if self.scheduler_config:
            scheduler, scheduler_env = resolved_scheduler_config(self.scheduler_config)
            if scheduler.get("scheduler") not in {"openpi_simulation", "dm05_simulation", "mem0_simulation"}:
                raise InputNotReady("benchmark requires an existing simulation scheduler config")
            self.scheduler_command = shlex.join([sys.executable, "scripts/run_scheduler.py", "--config", "{run_dir}/scheduler.yaml",
                "--robot-url", self.robot_url, "--policy-url", self.policy_url, "--episode-file", "{episode_file}"])
        sources, manifest_hash = self._metadata_sources(run, checkpoint), sha256_file(self.manifest_path)
        self._require_sources(sources)
        smoke = self._formal_gate(checkpoint, manifest_hash) if self.mode == "formal" else None
        recorder_type = _diagnostics_recorder(self.roots["RMBench"])
        run_dir = create_run_dir(self.output_root, self.batch_id, self.run_id)
        if self.scheduler_config:
            (run_dir / "scheduler.yaml").write_text(yaml.safe_dump(scheduler), encoding="utf-8")
        self.files = _Files(run_dir, settings["task_name"], settings.get("policy_name", "bridge"), settings["task_config"], self.run_id)
        command, commit = shlex.join(sys.argv), _git(self.bridge_root, "rev-parse", "HEAD")
        env = {key: os.environ[key] for key in ("CUDA_VISIBLE_DEVICES", "SAPIEN_RENDER_DEVICE", "PYTHONPATH") if key in os.environ}
        if self.gpu is not None:
            env.update(CUDA_VISIBLE_DEVICES=str(self.gpu))
            env.setdefault("SAPIEN_RENDER_DEVICE", "cuda:0")
        user_args = {**dict(run.get("overrides", {})), **settings, "batch_id": self.batch_id, "run_id": self.run_id,
                     "checkpoint_path": self._context(profile, checkpoint, settings)["checkpoint_path"], "eval_output_dir": str(run_dir)}
        config: dict[str, Any] = {
            "runtime": {"config_path": self._context(profile, checkpoint, settings)["profile_config"], "overrides": user_args,
                        "command": command, "cwd": str(Path.cwd()), "git_commit": commit, "bridge_commit": commit,
                        "bridge_git_status": _git(self.bridge_root, "status", "--porcelain"), "env": env,
                        "bridge_content_sha256": source_content_hash(self.bridge_root),
                        "python_executable": sys.executable, "uv_lock_path": str(self.bridge_root / "uv.lock"),
                        "uv_lock_sha256": sha256_file(self.bridge_root / "uv.lock") if (self.bridge_root / "uv.lock").is_file() else None,
                        "timestamp": datetime.now(UTC).astimezone().isoformat(timespec="seconds"), "save_dir": str(run_dir)},
            "usr_args": user_args, "task_args": {"task_name": settings["task_name"], "task_config": settings["task_config"],
                                                    "overrides": run.get("task_overrides", {})},
            "benchmark": {"mode": self.mode, "batch_id": self.batch_id, "run_id": self.run_id, "target_episodes": self._target(settings),
                          "robot_url": self.robot_url, "policy_url": self.policy_url, "gpu": self.gpu,
                          "episode_timeout_seconds": self.episode_timeout, "startup_timeout_seconds": self.startup_timeout, "reset_timeout_seconds": self.reset_timeout},
            "input_manifest": {"path": str(self.manifest_path), "sha256": manifest_hash,
                               "source_commit": _git(self.manifest_path.parent, "rev-parse", "HEAD"), "stage": manifest.get("stage")},
            "launch": {"scheduler_command": self.scheduler_command, "robot_command": self.robot_command,
                       "policy_command": self.policy_command,
                       "scheduler_config": scheduler if self.scheduler_config else None,
                       "scheduler_env": scheduler_env if self.scheduler_config else {}},
            "recorder_source": {"commit": _git(self.roots["RMBench"], "rev-parse", "HEAD"),
                                "sha256": sha256_file(self.roots["RMBench"] / "script/eval_diagnostics.py")},
            "run": run, "profile": profile, "effective_settings": settings, "checkpoint": checkpoint,
        }
        if smoke:
            config["smoke_verification"] = smoke
        (run_dir / "command.txt").write_text("\n".join([f"commit: {commit}", f"cwd: {Path.cwd()}", f"python: {sys.executable}", "env:",
            *[f"  {key}={value}" for key, value in env.items()], f"manifest_sha256: {manifest_hash}", "command:", f"  {command}"]) + "\n", encoding="utf-8")
        error: BaseException | None = None
        try:
            for label, _, candidates in sources:
                if label == "checkpoint_metadata":
                    selected = next(path for name in candidates if (path := self._source(name)) is not None and path.exists())
                    config["metadata_verification"] = verify_audited_metadata(selected, checkpoint, self.manifest_path)
            inheritance = copy_metadata(run_dir / "checkpoint_metadata", sources, self._source)
            config["checkpoint_metadata_inheritance"] = inheritance
            write_run_config(run_dir / "config.yaml", config)
            self.recorder = recorder_type(run_dir)
            self.files.note(f"benchmark start run_id={self.run_id} mode={self.mode} target_episodes={self._target(settings)}")
            self.supervisor = _Supervisor(run_dir, self.bridge_root, {**os.environ, **env}, lambda item: _Files._write(self.files.processes, item), self.files.note)
            context = self._context(profile, checkpoint, settings)
            if self.robot_command:
                self.supervisor.start("robot", self.robot_command, context)
            if self.policy_command:
                self.supervisor.start("policy", self.policy_command, context)
            self.client = self._connect_service("robot", self.robot_url)
            for role in ("robot", "policy"):
                client = self.client if role == "robot" else self._connect_service("policy", self.policy_url)
                try:
                    response = client.call({"cmd": "get_metadata"})
                    if response.get("status") != "ok" or not isinstance(response.get("metadata"), Mapping):
                        raise InputNotReady(f"{role} metadata handshake failed: {response}")
                    config[f"{role}_metadata"] = response["metadata"]
                finally:
                    if role == "policy":
                        client.close()
            if self.scheduler_config:
                actual = config["policy_metadata"].get("policy_dir")
                expected = self._source(str(checkpoint["path"]))
                if not actual or Path(actual).resolve() != expected:
                    raise InputNotReady("actual policy checkpoint differs from selected checkpoint")
                for source in config["robot_metadata"].get("runtime", {}).get("sources", {}).values():
                    source["content_sha256"] = source_content_hash(Path(source["root"]))
                require_runtime_provenance(config["robot_metadata"], controller=True)
                require_runtime_provenance(config["policy_metadata"])
                config["checkpoint_verification"] = verify_audited_checkpoint(expected, checkpoint, self.manifest_path)
                if checkpoint.get("state_stats"):
                    audited = checkpoint["state_stats"]
                    stats = config["policy_metadata"]["provenance"].get("state_stats", {})
                    stats_path = self._source(audited["path"])
                    if not stats.get("path") or Path(stats["path"]).resolve() != stats_path or sha256_file(stats_path) != audited["sha256"] or stats.get("sha256") != audited["sha256"]:
                        raise InputNotReady("actual state_stats path/hash differs from audit")
                    config["state_stats_verification"] = stats
                    copy_metadata(run_dir / "checkpoint_metadata" / "state_stats", [("state_stats", "", (audited["path"],))], self._source)
                if checkpoint.get("official_release"):
                    config["training_lineage"] = {"status": "upstream_not_provided", "official_release": checkpoint["official_release"],
                        "note": "官方发布未提供训练/转换metadata；保留实际模型/stats身份、模型配置中Qwen来源及历史eval链。"}
                if scheduler["scheduler"] == "dm05_simulation":
                    from robot_bridge.scheduler.base import SchedulerBase
                    horizon = SchedulerBase.resolve_param(
                        SimpleNamespace(_policy_meta=config["policy_metadata"], _cli_overrides=()),
                        "action_horizon", scheduler.get("params", {}).get("action_horizon"))
                    config["effective_settings"]["action_horizon"] = horizon
                    if horizon != 30:
                        raise InputNotReady(f"DM05 benchmark requires effective action_horizon=30, got {horizon!r}")
            write_run_config(run_dir / "config.yaml", config)
            if smoke:
                tested = yaml.safe_load((self.smoke_run_dir / "config.yaml").read_text())
                for key in ("launch", "robot_metadata", "policy_metadata", "recorder_source", "profile", "run"):
                    if content_identity(tested.get(key)) != content_identity(config.get(key)):
                        raise InputNotReady(f"smoke {key} differs from actual formal run")
            self.config = config
            self._loop(run, profile, checkpoint, settings)
            self._check_videos(self._target(settings), final=True)
            if self.runtime_errors:
                raise EpisodeFailure("accepted_infrastructure_failure", "; ".join(self.runtime_errors))
            if self.video_errors:
                raise EpisodeFailure("video_validation_failed", "; ".join(self.video_errors))
        except BaseException as exc:  # noqa: BLE001 - preserve result files and clean owned processes on all paths
            error = exc
            self.files.note(f"benchmark failed: {type(exc).__name__}: {exc}")
        finally:
            write_run_config(run_dir / "config.yaml", config)
            if self.client is not None:
                try:
                    self.client.close()
                except Exception:  # noqa: BLE001, S110 - close errors cannot skip child cleanup
                    pass
            if self.supervisor is not None:
                self.supervisor.close()
            if self.recorder is not None:
                summary = self.recorder.write_summary()
                summary["benchmark"] = {"status": "failed" if error else "completed", "target_episodes": self._target(settings),
                                        "midpoint_checks": self.midpoints, "error": None if error is None else f"{type(error).__name__}: {error}"}
                (run_dir / "diagnostics_summary.json").write_text(json.dumps(json_safe(summary), ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
                reward = summary.get("metrics", {}).get("max_reward", {}).get("mean", "unavailable")
                (run_dir / "_result.txt").write_text(
                    f"Timestamp: {datetime.now().astimezone():%Y-%m-%d %H:%M:%S}\n\nInstruction Type: {settings.get('instruction_type', '')}\n\n"
                    f"Success Rate: {summary['success_rate']}\n\nReward: {reward}\n\n{recorder_type.format_summary(summary)}", encoding="utf-8")
            self.files.close()
        if error:
            raise error
        return run_dir


def _source_roots(values: list[str]) -> dict[str, Path]:
    roots: dict[str, Path] = {}
    for value in values:
        if "=" not in value:
            raise argparse.ArgumentTypeError("--source-root needs ALIAS=PATH")
        alias, path = value.split("=", 1)
        if not alias or not path or "/" in alias or "\\" in alias:
            raise argparse.ArgumentTypeError("--source-root alias must be simple")
        roots[alias] = Path(path)
    return roots


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run one audited RMBench simulation through robot-bridge")
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--run-id")
    parser.add_argument("--drawer-model")
    parser.add_argument("--batch-id")
    parser.add_argument("--output-root")
    parser.add_argument("--mode", choices=("smoke", "formal"), default="smoke")
    parser.add_argument("--robot-url", default=os.environ.get("RB_ROBOT_URL", "ws://127.0.0.1:9946"))
    parser.add_argument("--policy-url", default=os.environ.get("RB_POLICY_URL", "ws://127.0.0.1:8946"))
    parser.add_argument("--robot-command")
    parser.add_argument("--policy-command")
    parser.add_argument("--scheduler-config", help="Existing simulation scheduler YAML")
    parser.add_argument("--source-root", action="append", default=[], metavar="ALIAS=PATH")
    parser.add_argument("--gpu")
    parser.add_argument("--smoke-run-dir")
    parser.add_argument("--reset-timeout", type=float, default=330, help="Simulation reset receive budget; set above controller params.rpc_timeout")
    parser.add_argument("--startup-timeout", type=float, default=600, help="Service connection warmup budget in seconds (RPC timeout stays 30s)")
    parser.add_argument("--episode-timeout", type=float, default=900)
    parser.add_argument("--poll-interval", type=float, default=.5)
    args = parser.parse_args(argv)
    try:
        manifest_path = Path(args.manifest).resolve()
        manifest = _load_manifest(manifest_path)
        if args.drawer_model:
            if any((args.run_id, args.batch_id, args.output_root, args.scheduler_config)):
                raise InputNotReady("--drawer-model only prints the fixed replay plan")
            print(json.dumps(drawer_replay_plan(manifest, args.drawer_model, args.mode == "formal"), ensure_ascii=False, indent=2))
            return 0
        missing = [name for name in ("run_id", "batch_id", "output_root", "scheduler_config") if not getattr(args, name)]
        if missing:
            raise InputNotReady("missing required simulation arguments: " + ", ".join(missing))
        print(BenchmarkRunner(manifest_path=manifest_path, run_id=args.run_id, batch_id=args.batch_id, output_root=args.output_root,
              robot_url=args.robot_url, policy_url=args.policy_url, scheduler_command="", mode=args.mode,
              scheduler_config=args.scheduler_config,
              robot_command=args.robot_command, policy_command=args.policy_command, source_roots=_source_roots(args.source_root),
              gpu=args.gpu, smoke_run_dir=args.smoke_run_dir, episode_timeout=args.episode_timeout,
              poll_interval=args.poll_interval, startup_timeout=args.startup_timeout, reset_timeout=args.reset_timeout).run())
        return 0
    except (ArtifactError, InputNotReady, EpisodeFailure) as exc:
        print(f"benchmark error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
