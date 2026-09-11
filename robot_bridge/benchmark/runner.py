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

from robot_bridge.benchmark.provenance import (
    ArtifactError,
    require_pinned_gitlinks,
    require_runtime_provenance,
    sha256_file,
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


def _load_result_recorder(path: str | Path) -> Any:
    """Load the result owner selected by the launch command."""

    source = Path(path).expanduser().resolve()
    if not source.is_file():
        raise ArtifactError(f"result recorder is unavailable: {source}")
    spec = importlib.util.spec_from_file_location("robot_bridge_result_recorder", source)
    if spec is None or spec.loader is None:
        raise ArtifactError(f"cannot load result recorder: {source}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if not callable(getattr(module, "create_result_recorder", None)):
        raise ArtifactError("result recorder must define create_result_recorder(context)")
    return module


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


def resolved_scheduler_config(path: Path) -> tuple[dict, dict]:
    config = load_config(str(path))
    env_map = config.pop("env_map", {})
    return apply_overrides(config, env_map=env_map), {key: os.environ.get(key) for key in env_map.values()}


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


@dataclass
class _Child:
    role: str
    ordinal: int
    process: subprocess.Popen
    log: Any
    exited: bool = False


class _Supervisor:
    def __init__(self, cwd: Path, env: Mapping[str, str], event: Callable[[dict[str, Any]], None], note: Callable[[str], None],
                 process_log: Callable[[str, int], Path]):
        self.cwd, self.env, self.event, self.note, self.process_log, self.children = cwd, dict(env), event, note, process_log, []

    def start(self, role: str, command: str, context: Mapping[str, str]) -> _Child:
        try:
            argv = [token.format_map(context) for token in shlex.split(command)]
        except KeyError as exc:
            raise InputNotReady(f"unknown child command placeholder {exc.args[0]!r}") from exc
        if not argv:
            raise InputNotReady("empty child command")
        ordinal = len(self.children)
        log = self.process_log(role, ordinal).open("wb")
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


class BenchmarkRunner:
    def __init__(self, *, manifest_path: str | Path, run_id: str, experiment_group: str,
                 result_recorder: str | Path, robot_url: str, policy_url: str, scheduler_command: str, mode: str,
                 result_run: str | None = None,
                 robot_command: str | None = None, policy_command: str | None = None,
                 source_roots: Mapping[str, str | Path] | None = None, gpu: str | None = None,
                 scheduler_config: str | Path | None = None,
                 smoke_run_dir: str | Path | None = None, episode_timeout: float = 900, poll_interval: float = .5, startup_timeout: float = 600, reset_timeout: float = 330,
                 diagnostic_episode: int | None = None,
                 robot_client_factory: Callable[..., Any] = WebSocketClient,
                 video_validator: Callable[[Path, bool], dict[str, Any]] | None = None,
                 bridge_root: str | Path | None = None):
        if mode not in {"smoke", "formal", "diagnostic"} or episode_timeout <= 0 or poll_interval <= 0 or startup_timeout <= 0 or not math.isfinite(startup_timeout):
            raise ValueError("invalid benchmark mode or timeout")
        if mode == "diagnostic":
            if type(diagnostic_episode) is not int or diagnostic_episode < 0:
                raise ValueError("diagnostic mode requires a non-negative diagnostic_episode")
        elif diagnostic_episode is not None:
            raise ValueError("diagnostic_episode is only valid in diagnostic mode")
        self.manifest_path, self.run_id, self.experiment_group = Path(manifest_path).resolve(), run_id, experiment_group
        self.result_run = result_run
        self.robot_url, self.policy_url = robot_url, policy_url
        self.recorder_module = _load_result_recorder(result_recorder)
        self.scheduler_command, self.mode = scheduler_command, mode
        self.scheduler_config = Path(scheduler_config).resolve() if scheduler_config else None
        self.robot_command, self.policy_command, self.gpu = robot_command, policy_command, gpu
        self.smoke_run_dir = Path(smoke_run_dir).resolve() if smoke_run_dir else None
        self.diagnostic_episode = diagnostic_episode
        self.episode_timeout, self.poll_interval, self.robot_client_factory = episode_timeout, poll_interval, robot_client_factory
        if reset_timeout <= 0 or not math.isfinite(reset_timeout):
            raise ValueError("reset_timeout must be positive and finite")
        self.reset_timeout = reset_timeout
        self.startup_timeout = startup_timeout
        self.video_validator = video_validator or self._validate_video
        self.bridge_root = Path(bridge_root or Path(__file__).resolve().parents[2]).resolve()
        self.roots = {name: Path(value).expanduser().resolve() for name, value in (source_roots or {}).items()}
        self.result_recorder: Any = None
        self.run_dir: Path | None = None
        self.scheduler_config_path: Path | None = None
        self.supervisor: _Supervisor | None = None
        self.client: Any = None
        self.video_expectations: list[dict[str, Any]] = []
        self.video_errors: list[str] = []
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

    def _emit(self, kind: str, payload: Mapping[str, Any]) -> None:
        assert self.result_recorder is not None
        self.result_recorder.event(kind, dict(payload))

    def _note(self, text: str) -> None:
        print(text, flush=True)
        self._emit("note", {"text": text})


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
    def _metadata_sources(run: Mapping[str, Any], checkpoint: Mapping[str, Any]) -> list[tuple[str, tuple[str, ...]]]:
        metadata = checkpoint.get("metadata") or {}
        candidates = tuple(str(metadata[key]) for key in ("path", "destination", "source") if isinstance(metadata, Mapping) and isinstance(metadata.get(key), str))
        path = checkpoint.get("path")
        if not candidates and isinstance(path, str) and not PurePosixPath(path).suffix:
            candidates = (path.rstrip("/") + "/metadata",)
        sources = [("checkpoint_metadata", candidates)] if candidates else []
        for name in ("command_source", "config_source"):
            if isinstance(run.get(name), str):
                sources.append((name, (run[name],)))
        return sources

    def _require_sources(self, sources: list[tuple[str, tuple[str, ...]]]) -> None:
        missing = [label for label, candidates in sources if not any((path := self._source(name)) and path.exists() for name in candidates)]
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
        return self.recorder_module.validate_smoke_run(self.smoke_run_dir, {
            "experiment_group": self.experiment_group,
            "manifest_sha256": run_dir_hash,
            "bridge_content_sha256": source_content_hash(self.bridge_root),
        })

    def _target(self, settings: Mapping[str, Any]) -> int:
        if self.mode == "smoke":
            return 2
        if self.mode == "diagnostic":
            return 1
        if int(settings.get("test_num", 100)) != 100:
            raise InputNotReady("formal runner requires test_num=100")
        return 100

    def _context(self, profile: Mapping[str, Any], checkpoint: Mapping[str, Any], settings: Mapping[str, Any], episode: int = -1,
                 seed: int = -1, video: Path | None = None, episode_file: Path | None = None) -> dict[str, str]:
        def source_path(value: Any) -> str:
            return str(self._source(value) or value) if isinstance(value, str) else ""
        assert self.run_dir is not None
        return {"bridge_root": str(self.bridge_root), "manifest_path": str(self.manifest_path), "run_dir": str(self.run_dir),
                "robot_url": self.robot_url, "policy_url": self.policy_url, "gpu": "" if self.gpu is None else str(self.gpu),
                "result_run": self.run_id if self.result_run is None else self.result_run,
                "episode_id": str(episode), "seed": str(seed), "video_output_path": "" if video is None else str(video),
                "episode_file": "" if episode_file is None else str(episode_file),
                "scheduler_config": "" if self.scheduler_config_path is None else str(self.scheduler_config_path),
                "profile_config": source_path(profile.get("config")),
                "checkpoint_path": source_path(checkpoint.get("path")), "task_name": str(settings["task_name"]),
                "task_config": str(settings["task_config"])}

    def _record(self, episode: int, seed: int, task: str, status: Mapping[str, Any], diagnostics: Mapping[str, Any],
                reason: str | None = None, error: str | None = None) -> None:
        controller_failure = status.get("failure_reason") in {"reset_failed", "take_action_error", "observation_error", "video_finalize_error"}
        if diagnostics.get("runtime_error") or controller_failure:
            reason = reason or status.get("failure_reason") or "controller_runtime_error"
            error = error or json.dumps(diagnostics.get("runtime_error") or {"message": status["failure_reason"]}, ensure_ascii=False, default=str)
        if error:
            self.runtime_errors.append(f"episode {episode}: {reason}: {error}")
        success = bool(status.get("success")) and error is None
        self._emit("episode", {"episode_id": episode, "seed": seed, "task_name": task, "status": status,
                               "diagnostics": diagnostics, "reason": reason, "error": error, "success": success})

    def _check_videos(self, current_episode: int, final: bool = False) -> None:
        for item in self.video_expectations:
            if item["checked"] or (not final and item["episode_id"] >= current_episode):
                continue
            result = self.video_validator(item["path"], item["enabled"])
            result.update({"episode_id": item["episode_id"], "phase": "run_end" if final else "episode_terminal"})
            self._emit("video", result)
            item["checked"] = True
            if not result.get("ok"):
                self.video_errors.append(f"episode {item['episode_id']} video validation failed")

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
        deadline, latest, latest_diagnostics = time.monotonic() + self.episode_timeout, {}, {}
        rechecked_exit = False
        while True:
            try:
                response = self.client.call({"cmd": "get_episode_status"})
            except Exception as exc:
                self.supervisor.stop(scheduler, "robot_status_transport_error")
                raise EpisodeFailure("robot_status_transport_error", str(exc), latest, latest_diagnostics) from exc
            if not isinstance(response, Mapping):
                self.supervisor.stop(scheduler, "invalid_episode_status")
                raise EpisodeFailure("invalid_episode_status", str(response), latest, latest_diagnostics)
            if response.get("worker_state") == "lost":
                status = response.get("episode_status")
                if isinstance(status, Mapping):
                    latest = dict(status)
                diagnostics = response.get("diagnostics")
                if isinstance(diagnostics, Mapping):
                    latest_diagnostics = dict(diagnostics)
                self.supervisor.stop(scheduler, "robot_worker_lost")
                raise EpisodeFailure(
                    "robot_worker_lost",
                    str(response.get("message", "RMBench worker is not running")),
                    latest,
                    latest_diagnostics,
                )
            status = response.get("episode_status")
            if response.get("status") != "ok" or not isinstance(status, Mapping):
                self.supervisor.stop(scheduler, "invalid_episode_status")
                diagnostics = response.get("diagnostics")
                if isinstance(diagnostics, Mapping):
                    latest_diagnostics = dict(diagnostics)
                raise EpisodeFailure("invalid_episode_status", str(response), status if isinstance(status, Mapping) else latest, latest_diagnostics)
            latest = dict(status)
            diagnostics = response.get("diagnostics")
            if isinstance(diagnostics, Mapping):
                latest_diagnostics = dict(diagnostics)
            # A cached status proves only that the worker was alive while a
            # different serial RPC held its lock.  It cannot authoritatively
            # end this scheduler's episode; retain compatibility with
            # controllers that predate episode_status_source.
            if latest.get("terminal") and response.get("episode_status_source") != "cached":
                try:
                    code = scheduler.process.wait(timeout=max(.01, deadline - time.monotonic()))
                except subprocess.TimeoutExpired as exc:
                    self.supervisor.stop(scheduler, "terminal_scheduler_timeout")
                    raise EpisodeFailure("terminal_scheduler_timeout", "scheduler did not finish its final update", latest, latest_diagnostics) from exc
                self.supervisor.observe(scheduler, "episode_terminal")
                if code != 0:
                    raise EpisodeFailure("terminal_scheduler_error", f"scheduler exit={code}", latest, latest_diagnostics)
                try:
                    final = self.client.call({"cmd": "get_obs"})
                    if final.get("status") == "ok" and isinstance(final.get("obs"), Mapping):
                        latest = dict(final["obs"].get("episode_status") or latest)
                        final_diagnostics = final["obs"].get("diagnostics")
                        return latest, dict(final_diagnostics) if isinstance(final_diagnostics, Mapping) else latest_diagnostics
                except Exception as exc:
                    raise EpisodeFailure("terminal_observation_error", str(exc), latest, latest_diagnostics) from exc
                raise EpisodeFailure("terminal_observation_error", str(final), latest, latest_diagnostics)
            if (code := self.supervisor.observe(scheduler, "scheduler_exited_before_terminal")) is not None:
                if code == 0 and not rechecked_exit:
                    rechecked_exit = True
                    continue  # The status snapshot can precede the last update and normal exit.
                raise EpisodeFailure("scheduler_exited_before_terminal", f"scheduler exited with returncode {code}", latest, latest_diagnostics)
            if time.monotonic() >= deadline:
                self.supervisor.stop(scheduler, "episode_timeout")
                raise EpisodeFailure("episode_timeout", f"episode did not finish within {self.episode_timeout:.1f}s", latest, latest_diagnostics)
            time.sleep(self.poll_interval)

    def _accepted_episode(self, episode: int, seed: int, task: str, profile: Mapping[str, Any], checkpoint: Mapping[str, Any],
                          settings: Mapping[str, Any], video: Path, episode_file: Path, enabled: bool) -> None:
        assert self.supervisor is not None
        status, diagnostics = {}, {}
        try:
            scheduler = self.supervisor.start(
                "scheduler", self.scheduler_command,
                self._context(profile, checkpoint, settings, episode, seed, video, episode_file),
            )
            status, diagnostics = self._wait(scheduler)
            self._record(episode, seed, task, status, diagnostics)
        except EpisodeFailure as exc:
            self._record(episode, seed, task, exc.status, exc.diagnostics, exc.reason, str(exc))
        except Exception as exc:  # noqa: BLE001 - an accepted rollout must remain in artifacts
            self._record(episode, seed, task, status, diagnostics, "accepted_rollout_error", str(exc))
        self.video_expectations.append({"episode_id": episode, "path": video, "enabled": enabled, "checked": False})

    def _loop(self, run: Mapping[str, Any], profile: Mapping[str, Any], checkpoint: Mapping[str, Any], settings: Mapping[str, Any]) -> None:
        assert self.run_dir is not None and self.client is not None
        episode = self.diagnostic_episode or 0
        target_episode = episode + self._target(settings)
        task, overrides, seed = str(settings["task_name"]), run.get("task_overrides", {}), 100000 * (1 + int(settings["seed"])) + episode
        if not isinstance(overrides, Mapping):
            raise InputNotReady("task_overrides must be a mapping")
        while episode < target_episode:
            enabled = episode == 0 if self.mode == "smoke" else bool(settings.get("eval_video_log", True)) and episode < int(settings.get("eval_video_count", 0))
            video = Path(self.result_recorder.path_for("episode_video", episode_id=episode))
            request = {"cmd": "reset", "task": task, "config": {"task_config": settings["task_config"], "overrides": {**dict(overrides),
                       "test_num": settings["instruction_generation_num"],
                       "instruction_type": settings.get("instruction_type", "unseen")}},
                       "seed": seed, "episode_id": episode, "video": {"enabled": enabled, "output_path": str(video)}}
            try:
                response = self.client.call(request, timeout=self.reset_timeout, check_wait=lambda: self._check_service_children("reset"))
            except Exception as exc:
                self._emit("preflight", {"episode_id": episode, "seed": seed, "accepted": None,
                                         "acceptance": "unknown_after_reset_transport_error", "request": request, "error": str(exc)})
                raise EpisodeFailure("reset_transport_error", str(exc)) from exc
            if not isinstance(response, Mapping):
                raise EpisodeFailure("invalid_reset_response", str(response))
            status = response.get("episode_status") if isinstance(response.get("episode_status"), Mapping) else {}
            diagnostics = response.get("diagnostics") if isinstance(response.get("diagnostics"), Mapping) else {}
            accepted = response.get("accepted")
            self._emit("preflight", {"episode_id": episode, "seed": seed, "accepted": accepted,
                                     "request": request, "response": response})
            self._check_videos(episode)
            if accepted is False:
                if self.mode == "diagnostic":
                    raise EpisodeFailure("diagnostic_seed_rejected", f"diagnostic seed {seed} was rejected", status, diagnostics)
                self._note(f"expert preflight rejected seed={seed}; trying next seed")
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
                if isinstance(response.get("task_args"), Mapping):
                    self.run_context["task_args"] = response["task_args"]
                    self.run_context["task_args_episode_id"] = episode
                    self.result_recorder.update_context(self.run_context)
                episode_file = Path(self.result_recorder.save("episode_context", response, episode_id=episode))
                if self.scheduler_config and (not response.get("instruction") or not isinstance(response.get("task_args"), Mapping)):
                    self._record(episode, seed, task, status, diagnostics, "missing_episode_context",
                                 "controller reset must return instruction and resolved task_args")
                    raise EpisodeFailure("missing_episode_context", "controller reset must return instruction and resolved task_args")
                self._accepted_episode(episode, seed, task, profile, checkpoint, settings, video, episode_file, enabled)
            episode, seed = episode + 1, seed + 1
            self._check_videos(episode)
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
            self.scheduler_command = shlex.join([sys.executable, "scripts/run_scheduler.py", "--config", "{scheduler_config}",
                "--robot-url", self.robot_url, "--policy-url", self.policy_url, "--episode-file", "{episode_file}"])
        sources, manifest_hash = self._metadata_sources(run, checkpoint), sha256_file(self.manifest_path)
        self._require_sources(sources)
        smoke = self._formal_gate(checkpoint, manifest_hash) if self.mode == "formal" else None
        command, commit = shlex.join(sys.argv), _git(self.bridge_root, "rev-parse", "HEAD")
        env = {key: os.environ[key] for key in ("CUDA_VISIBLE_DEVICES", "SAPIEN_RENDER_DEVICE", "PYTHONPATH") if key in os.environ}
        if self.gpu is not None:
            env.update(CUDA_VISIBLE_DEVICES=str(self.gpu))
            env.setdefault("SAPIEN_RENDER_DEVICE", "cuda:0")
        profile_config = profile.get("config") if isinstance(profile.get("config"), str) else ""
        rmbench_root = self.roots["RMBench"]
        context: dict[str, Any] = {
            "experiment_group": self.experiment_group,
            "run_id": self.run_id,
            "mode": self.mode,
            "target_episodes": self._target(settings),
            "settings": settings,
            "runtime": {"config_path": str(self._source(profile_config) or profile_config) if profile_config else "",
                        "command": command, "cwd": str(Path.cwd()), "git_commit": commit, "bridge_commit": commit,
                        "bridge_git_status": _git(self.bridge_root, "status", "--porcelain"), "env": env,
                        "bridge_content_sha256": source_content_hash(self.bridge_root),
                        "rmbench_execution_tree": {
                            "root": str(rmbench_root),
                            "git_commit": _git(rmbench_root, "rev-parse", "HEAD"),
                        },
                        "python_executable": sys.executable, "uv_lock_path": str(self.bridge_root / "uv.lock"),
                        "uv_lock_sha256": sha256_file(self.bridge_root / "uv.lock") if (self.bridge_root / "uv.lock").is_file() else None,
                        "timestamp": datetime.now(UTC).astimezone().isoformat(timespec="seconds")},
            "task_args": {"task_name": settings["task_name"], "task_config": settings["task_config"],
                          "overrides": run.get("task_overrides", {})},
            "benchmark": {"robot_url": self.robot_url, "policy_url": self.policy_url, "gpu": self.gpu,
                          "episode_timeout_seconds": self.episode_timeout, "startup_timeout_seconds": self.startup_timeout, "reset_timeout_seconds": self.reset_timeout},
            "input_manifest": {"path": str(self.manifest_path), "sha256": manifest_hash,
                               "source_commit": _git(self.manifest_path.parent, "rev-parse", "HEAD"), "stage": manifest.get("stage")},
            "launch": {"scheduler_command": self.scheduler_command, "robot_command": self.robot_command,
                       "policy_command": self.policy_command,
                       "scheduler_config": scheduler if self.scheduler_config else None,
                       "scheduler_env": scheduler_env if self.scheduler_config else {}},
            "run": run,
            "profile": profile,
            "checkpoint": checkpoint,
            "checkpoint_path": str(self._source(str(checkpoint["path"]))),
            "metadata_sources": sources,
            "source_resolver": self._source,
        }
        if self.mode == "diagnostic":
            assert self.diagnostic_episode is not None
            context["diagnostic"] = {
                "episode_id": self.diagnostic_episode,
                "seed": 100000 * (1 + int(settings["seed"])) + self.diagnostic_episode,
                "purpose": "first_observation_timeline",
            }
        if self.result_run is not None:
            context["result_run"] = self.result_run
        if smoke:
            context["smoke_verification"] = smoke
        for label, candidates in sources:
            if label == "checkpoint_metadata":
                selected = next(path for name in candidates if (path := self._source(name)) is not None and path.exists())
                context["metadata_verification"] = verify_audited_metadata(selected, checkpoint, self.manifest_path)
        self.run_context = context
        self.result_recorder = self.recorder_module.create_result_recorder(context)
        self.run_dir = Path(self.result_recorder.run_dir).resolve()
        self.run_context["run_dir"] = str(self.run_dir)
        self.run_context["runtime"]["save_dir"] = str(self.run_dir)
        if self.scheduler_config:
            self.scheduler_config_path = Path(self.result_recorder.save("scheduler_config", scheduler))
        self.result_recorder.update_context(self.run_context)
        error: BaseException | None = None
        try:
            self._note(f"benchmark start run_id={self.run_id} mode={self.mode} target_episodes={self._target(settings)}")
            self.supervisor = _Supervisor(
                self.bridge_root, {**os.environ, **env}, lambda item: self._emit("process", item), self._note,
                lambda role, ordinal: Path(self.result_recorder.path_for("process_log", role=role, ordinal=ordinal)),
            )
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
                    self.run_context[f"{role}_metadata"] = response["metadata"]
                finally:
                    if role == "policy":
                        client.close()
            if self.scheduler_config:
                actual = self.run_context["policy_metadata"].get("policy_dir")
                expected = self._source(str(checkpoint["path"]))
                if not actual or Path(actual).resolve() != expected:
                    raise InputNotReady("actual policy checkpoint differs from selected checkpoint")
                for source in self.run_context["robot_metadata"].get("runtime", {}).get("sources", {}).values():
                    source["content_sha256"] = source_content_hash(Path(source["root"]))
                require_runtime_provenance(self.run_context["robot_metadata"], controller=True)
                require_runtime_provenance(self.run_context["policy_metadata"])
                self.run_context["checkpoint_verification"] = verify_audited_checkpoint(expected, checkpoint, self.manifest_path)
                if checkpoint.get("state_stats"):
                    audited = checkpoint["state_stats"]
                    stats = self.run_context["policy_metadata"]["provenance"].get("state_stats", {})
                    stats_path = self._source(audited["path"])
                    if not stats.get("path") or Path(stats["path"]).resolve() != stats_path or sha256_file(stats_path) != audited["sha256"] or stats.get("sha256") != audited["sha256"]:
                        raise InputNotReady("actual state_stats path/hash differs from audit")
                    self.run_context["state_stats_verification"] = stats
                    self.run_context["metadata_sources"].append(("state_stats", (audited["path"],)))
                if checkpoint.get("official_release"):
                    self.run_context["training_lineage"] = {"status": "upstream_not_provided", "official_release": checkpoint["official_release"],
                        "note": "官方发布未提供训练/转换metadata；保留实际模型/stats身份、模型配置中Qwen来源及历史eval链。"}
                if scheduler["scheduler"] == "dm05_simulation":
                    from robot_bridge.scheduler.base import SchedulerBase
                    horizon = SchedulerBase.resolve_param(
                        SimpleNamespace(_policy_meta=self.run_context["policy_metadata"], _cli_overrides=()),
                        "action_horizon", scheduler.get("params", {}).get("action_horizon"))
                    self.run_context["settings"]["action_horizon"] = horizon
                    if horizon != 30:
                        raise InputNotReady(f"DM05 benchmark requires effective action_horizon=30, got {horizon!r}")
            self.result_recorder.update_context(self.run_context)
            if smoke:
                self.recorder_module.assert_smoke_compatible(self.smoke_run_dir, self.run_context)
            self._loop(run, profile, checkpoint, settings)
            self._check_videos(self._target(settings), final=True)
            if self.runtime_errors:
                raise EpisodeFailure("accepted_infrastructure_failure", "; ".join(self.runtime_errors))
            if self.video_errors:
                raise EpisodeFailure("video_validation_failed", "; ".join(self.video_errors))
        except BaseException as exc:  # noqa: BLE001 - preserve result files and clean owned processes on all paths
            error = exc
            self._note(f"benchmark failed: {type(exc).__name__}: {exc}")
        finally:
            self.result_recorder.update_context(self.run_context)
            if self.client is not None:
                try:
                    self.client.close()
                except Exception:  # noqa: BLE001, S110 - close errors cannot skip child cleanup
                    pass
            if self.supervisor is not None:
                self.supervisor.close()
            self.result_recorder.finish(status="failed" if error else "completed", target_episodes=self._target(settings),
                                        error=None if error is None else f"{type(error).__name__}: {error}")
        if error:
            raise error
        return self.run_dir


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
    parser.add_argument("--result-run", help="Opaque result label delegated to the selected recorder")
    parser.add_argument("--drawer-model")
    parser.add_argument("--experiment-group")
    parser.add_argument("--result-recorder", help="RMBench recorder Python file")
    parser.add_argument("--mode", choices=("smoke", "formal", "diagnostic"), default="smoke")
    parser.add_argument("--robot-url", default=os.environ.get("RB_ROBOT_URL", "ws://127.0.0.1:9946"))
    parser.add_argument("--policy-url", default=os.environ.get("RB_POLICY_URL", "ws://127.0.0.1:8946"))
    parser.add_argument("--robot-command")
    parser.add_argument("--policy-command")
    parser.add_argument("--scheduler-config", help="Existing simulation scheduler YAML")
    parser.add_argument("--source-root", action="append", default=[], metavar="ALIAS=PATH")
    parser.add_argument("--gpu")
    parser.add_argument("--smoke-run-dir")
    parser.add_argument(
        "--diagnostic-episode",
        type=int,
        help="One non-formal episode id; diagnostic mode derives its original evaluation seed from this id.",
    )
    parser.add_argument("--reset-timeout", type=float, default=330, help="Simulation reset receive budget; set above controller params.rpc_timeout")
    parser.add_argument("--startup-timeout", type=float, default=600, help="Service connection warmup budget in seconds (RPC timeout stays 30s)")
    parser.add_argument("--episode-timeout", type=float, default=900)
    parser.add_argument("--poll-interval", type=float, default=.5)
    args = parser.parse_args(argv)
    try:
        manifest_path = Path(args.manifest).resolve()
        manifest = _load_manifest(manifest_path)
        if args.drawer_model:
            if any((args.run_id, args.result_run, args.experiment_group, args.result_recorder, args.scheduler_config)):
                raise InputNotReady("--drawer-model only prints the fixed replay plan")
            print(json.dumps(drawer_replay_plan(manifest, args.drawer_model, args.mode == "formal"), ensure_ascii=False, indent=2))
            return 0
        missing = [name for name in ("run_id", "experiment_group", "result_recorder", "scheduler_config") if not getattr(args, name)]
        if missing:
            raise InputNotReady("missing required simulation arguments: " + ", ".join(missing))
        if args.mode == "diagnostic" and args.diagnostic_episode is None:
            raise InputNotReady("diagnostic mode requires --diagnostic-episode")
        if args.mode != "diagnostic" and args.diagnostic_episode is not None:
            raise InputNotReady("--diagnostic-episode is only valid in diagnostic mode")
        print(BenchmarkRunner(manifest_path=manifest_path, run_id=args.run_id, experiment_group=args.experiment_group,
              result_run=args.result_run,
              result_recorder=args.result_recorder,
              robot_url=args.robot_url, policy_url=args.policy_url, scheduler_command="", mode=args.mode,
              scheduler_config=args.scheduler_config,
              robot_command=args.robot_command, policy_command=args.policy_command, source_roots=_source_roots(args.source_root),
              gpu=args.gpu, smoke_run_dir=args.smoke_run_dir, episode_timeout=args.episode_timeout,
              poll_interval=args.poll_interval, startup_timeout=args.startup_timeout, reset_timeout=args.reset_timeout,
              diagnostic_episode=args.diagnostic_episode).run())
        return 0
    except (ArtifactError, InputNotReady, EpisodeFailure, OSError, RuntimeError, ValueError) as exc:
        print(f"benchmark error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
