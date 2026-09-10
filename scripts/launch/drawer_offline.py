#!/usr/bin/env python3
"""Run a manifest-configured X2Robot offline replay after GPU allocation.

The historical drawer_offline_replay section remains supported. A generic
offline_replay section can bind Memory v1 checkpoints to their converted
sidecar, episode order, timing, and checkpoint-root alias. --dry-run validates
that binding without loading a policy or starting a robot/policy server.
"""

import argparse
from collections.abc import Mapping
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading

from robot_bridge.robot.controllers.x2robot_offline import (
    X2RobotOfflineController,
    memory_sidecar_episode_summary,
)
from robot_bridge.robot.server import create_robot_server
from robot_bridge.scheduler.openpi_offline import OpenPiOfflineScheduler
from robot_bridge.transport.websocket import WebSocketClient


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + chr(10), encoding="utf-8")


def stop(process: subprocess.Popen, record: Path) -> None:
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    save(record, {"returncode": process.returncode, "shutdown_requested": True})


def _commit(root: Path) -> str:
    return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()


def _require_clean(root: Path) -> None:
    if subprocess.check_output([
        "git", "-C", str(root), "status", "--porcelain", "--untracked-files=all", "--ignore-submodules=none"
    ]):
        raise RuntimeError(f"Commit runtime changes before formal evaluation: {root}")


def _policy_identity(python: Path, repo: Path) -> dict:
    # Resolve the actual policy module without importing JAX, torch, or a model.
    probe = """
import hashlib, importlib.util, json, pathlib, subprocess, sys
sys.path[0] = str(pathlib.Path.cwd() / 'scripts')
module = pathlib.Path(importlib.util.find_spec('openpi.policies.policy_config').origin).resolve(strict=True)
root = subprocess.check_output(['git', '-C', str(module.parent), 'rev-parse', '--show-toplevel'], text=True).strip()
commit = subprocess.check_output(['git', '-C', root, 'rev-parse', 'HEAD'], text=True).strip()
binary = pathlib.Path(sys.executable).resolve(strict=True)
print(json.dumps({'source': {'root': root, 'module_path': str(module), 'commit': commit},
    'interpreter': {'executable': sys.executable, 'prefix': sys.prefix, 'base_prefix': sys.base_prefix,
        'python_version': sys.version, 'binary': {'path': str(binary),
        'sha256': hashlib.sha256(binary.read_bytes()).hexdigest()}}}))
"""
    identity = json.loads(subprocess.check_output(
        [str(python), "-c", probe], cwd=repo, text=True,
        env={**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONDONTWRITEBYTECODE": "1"},
    ))
    _require_clean(Path(identity["source"]["root"]))
    return identity


def _validate_policy_identity(metadata: Mapping, expected: Mapping) -> None:
    provenance = metadata.get("provenance")
    if not isinstance(provenance, Mapping):
        raise ValueError("Served policy metadata is missing provenance")
    for section, fields in expected.items():
        actual = provenance.get(section)
        if not isinstance(actual, Mapping):
            raise ValueError(f"Served policy provenance is missing {section}")
        for name, value in fields.items():
            if actual.get(name) != value:
                raise ValueError(f"Served policy identity mismatch: {section}.{name}")
    root = Path(expected["source"]["root"])
    _require_clean(root)
    if _commit(root) != expected["source"]["commit"]:
        raise ValueError("Policy source commit changed after preflight")


def _checkpoint_roots(args) -> dict[str, Path]:
    roots: dict[str, Path] = {}
    if args.rmbench is not None:
        roots["RMBench"] = args.rmbench
    for item in args.checkpoint_root:
        if "=" not in item:
            raise ValueError("--checkpoint-root must use NAME=PATH")
        name, raw_path = item.split("=", 1)
        if not name or not raw_path:
            raise ValueError("--checkpoint-root must use a non-empty NAME=PATH")
        if name in roots:
            raise ValueError(f"checkpoint root {name!r} was supplied more than once")
        roots[name] = Path(raw_path).expanduser().resolve()
    return roots


def _resolve_rooted_path(value, roots: Mapping[str, Path], *, label: str) -> Path:
    if isinstance(value, str):
        return Path(value).expanduser().resolve()
    if not isinstance(value, Mapping):
        raise TypeError(f"{label} must be a path string or root/path mapping")
    root_name, relative = value.get("root"), value.get("path")
    if not isinstance(root_name, str) or not isinstance(relative, str) or not relative:
        raise ValueError(f"{label} must provide non-empty root and path")
    if root_name not in roots:
        raise ValueError(f"{label} uses checkpoint root {root_name!r}, which was not provided")
    return (roots[root_name] / relative).resolve()


def _select_replay(manifest: Mapping[str, object]) -> tuple[str, Mapping[str, object]]:
    candidates = [name for name in ("offline_replay", "drawer_offline_replay") if name in manifest]
    if len(candidates) != 1:
        raise ValueError("Manifest must contain exactly one of offline_replay or drawer_offline_replay")
    replay = manifest[candidates[0]]
    if not isinstance(replay, Mapping):
        raise TypeError(f"Manifest replay {candidates[0]!r} must be a mapping")
    return candidates[0], replay


def _episodes(replay: Mapping[str, object]) -> list[Mapping[str, object]]:
    episodes = replay.get("episodes")
    if not isinstance(episodes, list) or not episodes:
        raise ValueError("Replay must contain a non-empty episodes list")
    result = []
    for episode in episodes:
        if not isinstance(episode, Mapping):
            raise TypeError("Replay episodes must be mappings")
        name = episode.get("name")
        if not isinstance(name, str) or not name or Path(name).name != name:
            raise ValueError("Replay episode names must be one directory name")
        result.append(episode)
    return result


def _expected_metadata(replay: Mapping[str, object]) -> dict[str, object]:
    explicit = replay.get("expected_policy_metadata")
    if explicit is not None:
        if not isinstance(explicit, Mapping):
            raise TypeError("expected_policy_metadata must be a mapping")
        expected = dict(explicit)
    else:
        dataset = replay.get("dataset")
        if not isinstance(dataset, Mapping):
            raise ValueError("Replay must declare dataset timing or expected_policy_metadata")
        expected = {
            "policy_hz": dataset.get("target_fps"),
            "action_horizon": dataset.get("horizon"),
            "query_stride": dataset.get("query_stride"),
        }
    dataset = replay.get("dataset")
    if isinstance(dataset, Mapping):
        for key, source in (("policy_hz", "target_fps"), ("action_horizon", "horizon"),
                            ("query_stride", "query_stride")):
            if source in dataset and key in expected and dataset[source] != expected[key]:
                raise ValueError(f"Conflicting timing: dataset.{source} and expected_policy_metadata.{key}")
    required = ("policy_hz", "action_horizon", "query_stride")
    missing = [name for name in required if expected.get(name) is None]
    if missing:
        raise ValueError(f"Replay is missing expected policy metadata: {', '.join(missing)}")
    return expected


def _expected_execution_rows(replay: Mapping[str, object]) -> int | None:
    value = replay.get("expected_execution_rows")
    dataset = replay.get("dataset")
    if (value is not None and isinstance(dataset, Mapping) and "execution_rows" in dataset
            and value != dataset["execution_rows"]):
        raise ValueError("Conflicting timing: dataset.execution_rows and expected_execution_rows")
    if value is None:
        dataset = replay.get("dataset")
        value = dataset.get("execution_rows") if isinstance(dataset, Mapping) else None
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError("expected_execution_rows must be a positive integer")
    return value


def _checkpoint_map(manifest: Mapping[str, object]) -> dict[str, Mapping[str, object]]:
    entries = manifest.get("checkpoints")
    if not isinstance(entries, list):
        raise ValueError("Manifest has no checkpoints list")
    result = {}
    for entry in entries:
        if not isinstance(entry, Mapping):
            raise TypeError("Manifest checkpoints must be mappings")
        name = entry.get("id")
        if not isinstance(name, str) or not name or name in result:
            raise ValueError("Checkpoint IDs must be non-empty and unique")
        if not isinstance(entry.get("path"), str) or not entry["path"]:
            raise ValueError(f"Checkpoint {name!r} has no path")
        result[name] = entry
    return result


def _checkpoint_path(reference: Mapping[str, object], roots: Mapping[str, Path]) -> Path:
    if "root" in reference:
        return _resolve_rooted_path(reference, roots, label=f"checkpoint {reference['id']!r}")
    raw_path = Path(str(reference["path"]))
    if raw_path.is_absolute():
        return raw_path.resolve()
    if raw_path.parts and raw_path.parts[0] == "RMBench":
        if "RMBench" not in roots:
            raise ValueError("Legacy RMBench checkpoint requires --rmbench")
        return (roots["RMBench"] / Path(*raw_path.parts[1:])).resolve()
    raise ValueError(f"Checkpoint {reference['id']!r} must use a root alias")


def _memory_sidecar(replay: Mapping[str, object], roots: Mapping[str, Path]) -> Path | None:
    controller = replay.get("controller")
    if controller is None:
        return None
    if not isinstance(controller, Mapping):
        raise TypeError("controller must be a mapping")
    value = controller.get("memory_sidecar")
    if value is None:
        return None
    path = _resolve_rooted_path(value, roots, label="controller memory_sidecar")
    if not path.is_file():
        raise FileNotFoundError(f"Memory sidecar does not exist: {path}")
    return path


def _validate_episode_inputs(raw_root: Path, episodes: list[Mapping[str, object]]) -> list[dict[str, object]]:
    result = []
    for episode in episodes:
        name = str(episode["name"])
        directory = raw_root / name
        required = [
            directory / f"{name}.json",
            *(directory / f"{camera}Img.mp4" for camera in ("face", "left", "right")),
        ]
        missing = [str(path) for path in required if not path.is_file()]
        if missing:
            raise FileNotFoundError(f"Replay episode {name} is missing: {', '.join(missing)}")
        payload = json.loads(required[0].read_text(encoding="utf-8"))
        frames = payload.get("data") if isinstance(payload, Mapping) else None
        if not isinstance(frames, list) or len(frames) < 2:
            raise ValueError(f"Replay episode {name} has fewer than two JSON frames")
        result.append({"episode": name, "json_frames": len(frames)})
    return result


def _validate_input_hashes(manifest_path: Path, replay: Mapping[str, object], raw_root: Path) -> Path | None:
    dataset = replay.get("dataset")
    evidence = dataset.get("content_tree_hash") if isinstance(dataset, Mapping) else None
    if not isinstance(evidence, Mapping) or evidence.get("status") != "ready":
        return None
    evidence_name, expected_hash = evidence.get("evidence"), evidence.get("evidence_sha256")
    if not isinstance(evidence_name, str) or not isinstance(expected_hash, str):
        raise ValueError("Input hash evidence must name a ready evidence file and SHA-256")
    hashes = manifest_path.parent / Path(evidence_name).name
    if sha256(hashes) != expected_hash:
        raise ValueError("Input hash evidence differs from manifest")
    rows = json.loads(hashes.read_text(encoding="utf-8")).get("files")
    if not isinstance(rows, list):
        raise ValueError("Input hash evidence has no files list")
    for row in rows:
        if (
            not isinstance(row, Mapping)
            or not isinstance(row.get("path"), str)
            or not isinstance(row.get("sha256"), str)
        ):
            raise ValueError("Input hash evidence contains an invalid file row")
        if sha256(raw_root / row["path"]) != row["sha256"]:
            raise ValueError(f"Raw input hash mismatch: {row['path']}")
    return hashes


def _preflight(
    manifest: Mapping[str, object],
    manifest_path: Path,
    replay_name: str,
    replay: Mapping[str, object],
    raw_root: Path,
    roots: Mapping[str, Path],
    *,
    require_checkpoints: bool,
) -> tuple[dict[str, object], dict[str, Mapping[str, object]], Path | None]:
    episodes = _episodes(replay)
    if replay_name == "drawer_offline_replay":
        approved = [1, 22, 23, 24, 26]
        if [episode.get("episode_index") for episode in episodes] != approved:
            raise ValueError("Expected the approved five-episode drawer order")
    expected = _expected_metadata(replay)
    sidecar = _memory_sidecar(replay, roots)
    inputs = _validate_episode_inputs(raw_root, episodes)
    if sidecar is not None:
        sidecar_summary = memory_sidecar_episode_summary(sidecar, [str(episode["name"]) for episode in episodes])
        expected_hz = float(expected["policy_hz"])
        for episode, summary in zip(episodes, sidecar_summary, strict=True):
            if not math.isclose(float(summary["target_fps"]), expected_hz):
                raise ValueError(
                    f"Memory sidecar timing for {summary['episode']} does not match expected policy_hz"
                )
            query_count = episode.get("query_count")
            if query_count is not None and int(query_count) != summary["query_count"]:
                raise ValueError(
                    f"Memory sidecar query count for {summary['episode']} does not match manifest"
                )
        inputs = [dict(input_row, **summary) for input_row, summary in zip(inputs, sidecar_summary, strict=True)]

    checkpoints = _checkpoint_map(manifest)
    models = replay.get("models")
    if not isinstance(models, list) or not models or any(not isinstance(model, str) for model in models):
        raise ValueError("Replay must contain a non-empty model ID list")
    if len(set(models)) != len(models):
        raise ValueError("Replay model IDs must be unique")
    selected = {}
    checkpoint_summary = []
    for model in models:
        if model not in checkpoints:
            raise ValueError(f"Replay model {model!r} has no checkpoint entry")
        reference = checkpoints[model]
        checkpoint = _checkpoint_path(reference, roots)
        if require_checkpoints and not checkpoint.is_dir():
            raise FileNotFoundError(f"Checkpoint is not ready: {checkpoint}")
        selected[model] = reference
        checkpoint_summary.append({"id": model, "path": str(checkpoint), "ready": checkpoint.is_dir()})

    hashes = _validate_input_hashes(manifest_path, replay, raw_root)
    return (
        {
            "replay": replay_name,
            "expected_policy_metadata": expected,
            "expected_execution_rows": _expected_execution_rows(replay),
            "memory_sidecar": None if sidecar is None else str(sidecar),
            "episodes": inputs,
            "checkpoints": checkpoint_summary,
            "input_hash_evidence": None if hashes is None else str(hashes),
        },
        selected,
        sidecar,
    )


def _validate_served_metadata(
    metadata: Mapping[str, object],
    expected: Mapping[str, object],
    expected_execution_rows: int | None,
    scheduler: OpenPiOfflineScheduler,
    *,
    requires_memory_config: bool,
) -> None:
    memory_config = metadata.get("memory_config")
    if requires_memory_config and not isinstance(memory_config, Mapping):
        raise ValueError("Memory-sidecar replay requires checkpoint metadata.memory_config")
    if isinstance(memory_config, Mapping):
        execution_rows = memory_config["protocol"]["execution"]["rows"]
        if isinstance(execution_rows, bool) or not isinstance(execution_rows, int) or execution_rows <= 0:
            raise ValueError("Checkpoint memory_config execution.rows must be a positive integer")
        if scheduler._move_steps != execution_rows:
            raise ValueError("Scheduler move_steps does not match checkpoint memory_config execution.rows")
        if expected_execution_rows is not None and execution_rows != expected_execution_rows:
            raise ValueError("Checkpoint memory_config execution.rows does not match manifest execution rows")
    for name, value in expected.items():
        actual = metadata.get(name)
        # Dataset sampling stride is not execution K. Memory v1 owns K in
        # execution.rows and need not expose a top-level sampling stride.
        # If the policy does expose sampling stride, still check that value.
        if name == "query_stride" and actual is None and isinstance(memory_config, Mapping):
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            if (
                not isinstance(actual, (int, float))
                or isinstance(actual, bool)
                or not math.isclose(float(actual), float(value))
            ):
                raise ValueError(f"Served metadata {name}={actual!r} does not match manifest {value!r}")
        elif actual != value:
            raise ValueError(f"Served metadata {name}={actual!r} does not match manifest {value!r}")
    if expected_execution_rows is not None and scheduler._move_steps != expected_execution_rows:
        raise ValueError(
            "Checkpoint memory_config execution.rows does not match manifest: "
            f"{scheduler._move_steps} != {expected_execution_rows}"
        )


def _scheduler_params(replay: Mapping[str, object], policy_port: int, robot_port: int) -> dict[str, object]:
    configured = replay.get("scheduler") or {}
    if not isinstance(configured, Mapping):
        raise TypeError("scheduler must be a mapping")
    return {
        "policy_url": f"ws://127.0.0.1:{policy_port}",
        "robot_url": f"ws://127.0.0.1:{robot_port}",
        "master_source": configured.get("master_source", "last_infer"),
        "phase_source": configured.get("phase_source", "last_infer"),
        "latency_step": configured.get("latency_step", 0),
        "move_steps": configured.get("move_steps", 15),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--raw-root", type=Path, required=True)
    parser.add_argument("--rmbench", type=Path)
    parser.add_argument("--policy-python", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--checkpoint-root",
        action="append",
        default=[],
        metavar="NAME=PATH",
        help="Root alias used by checkpoint or sidecar manifest entries; repeatable",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs and mapping without servers or policy loading",
    )
    parser.add_argument("--policy-port", type=int, default=int(os.environ.get("RB_POLICY_PORT", 8946)))
    parser.add_argument("--robot-port", type=int, default=int(os.environ.get("RB_ROBOT_PORT", 9946)))
    args = parser.parse_args()

    args.manifest = args.manifest.resolve()
    args.raw_root = args.raw_root.resolve()
    if args.rmbench is not None:
        args.rmbench = args.rmbench.resolve()
    if args.output is not None:
        args.output = args.output.resolve()
    roots = _checkpoint_roots(args)
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise TypeError("Manifest root must be a mapping")
    replay_name, replay = _select_replay(manifest)
    preflight, checkpoints, sidecar = _preflight(
        manifest,
        args.manifest,
        replay_name,
        replay,
        args.raw_root,
        roots,
        require_checkpoints=not args.dry_run,
    )
    if args.dry_run:
        print(json.dumps(preflight, ensure_ascii=False, indent=2))
        return

    if args.output is None or args.policy_python is None:
        parser.error("--policy-python and --output are required unless --dry-run is used")
    args.policy_python = args.policy_python.absolute()
    if args.policy_port == args.robot_port:
        raise ValueError("Policy and robot ports must differ")
    for port in (args.policy_port, args.robot_port):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
    repo = Path(__file__).resolve().parents[2]
    for root in (repo, args.rmbench):
        if root is not None:
            _require_clean(root)
    policy_identity = _policy_identity(args.policy_python, repo)
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.manifest, args.output / "input_manifest.json")
    evidence = preflight["input_hash_evidence"]
    if evidence is not None:
        shutil.copy2(evidence, args.output / Path(evidence).name)
    source_commits = {"robot-bridge": _commit(repo), "OpenPI": policy_identity["source"]["commit"]}
    save(
        args.output / "provenance.json",
        {
            "source_commits": source_commits,
            "policy_runtime": policy_identity,
            "checkpoint_roots": {name: str(root) for name, root in roots.items()},
            "manifest_sha256": sha256(args.manifest),
            "lock_sha256": sha256(repo / "uv.lock"),
            "interpreters": {"bridge": sys.executable, "policy": str(args.policy_python)},
            "command": shlex.join([sys.executable, *sys.argv]),
            "preflight": preflight,
        },
    )

    expected = preflight["expected_policy_metadata"]
    expected_execution_rows = preflight["expected_execution_rows"]
    for model in replay["models"]:
        run = args.output / model
        run.mkdir()
        reference = checkpoints[model]
        checkpoint = _checkpoint_path(reference, roots)
        shutil.copytree(
            checkpoint / "metadata",
            run / "metadata",
            ignore=shutil.ignore_patterns("code", "code_snapshot*", "*.py", "__pycache__", ".git"),
        )
        save(run / "checkpoint.json", {**reference, "resolved_path": str(checkpoint)})
        save(
            run / "metadata_hashes.json",
            {
                str(path.relative_to(run / "metadata")): sha256(path)
                for path in sorted((run / "metadata").rglob("*"))
                if path.is_file()
            },
        )
        config = run / "policy.json"
        save(config, {"backend": "openpi", "params": {"policy_dir": str(checkpoint)}})
        command = [
            str(args.policy_python),
            str(repo / "scripts/run_policy_server.py"),
            "--config",
            str(config),
            "--host",
            "127.0.0.1",
            "--port",
            str(args.policy_port),
        ]
        save(run / "policy_command.json", command)
        with ExitStack() as stack:
            log = stack.enter_context((run / "policy.log").open("w", encoding="utf-8"))
            process = subprocess.Popen(
                command,
                cwd=repo,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
            stack.callback(stop, process, run / "policy_exit.json")
            client = WebSocketClient(f"ws://127.0.0.1:{args.policy_port}", timeout=600)
            try:
                response = client.call({"cmd": "get_metadata"})
                if response.get("status") != "ok":
                    raise RuntimeError(response)
                metadata = response["metadata"]
                if not isinstance(metadata, Mapping):
                    raise TypeError("Policy get_metadata response must contain a mapping")
                save(run / "served_metadata.json", metadata)
                _validate_policy_identity(metadata, policy_identity)
            finally:
                client.close()

            for episode in _episodes(replay):
                episode_index = episode.get("episode_index")
                output_name = str(episode_index if episode_index is not None else episode["name"])
                output = run / output_name
                view = output / "input"
                view.mkdir(parents=True)
                name = str(episode["name"])
                (view / name).symlink_to((args.raw_root / name).resolve(), target_is_directory=True)
                controller_params = {
                    "dataset_dir": str(view),
                    "output_dir": str(output),
                    "num_episodes": 1,
                }
                if sidecar is not None:
                    controller_params["memory_sidecar"] = str(sidecar)
                scheduler_params = _scheduler_params(replay, args.policy_port, args.robot_port)
                save(
                    output / "config.json",
                    {
                        "controller": controller_params,
                        "scheduler": scheduler_params,
                        "expected_policy_metadata": expected,
                        "expected_execution_rows": expected_execution_rows,
                    },
                )
                save(output / "exit.json", {"returncode": None, "status": "starting"})
                with ExitStack() as episode_stack:
                    server = create_robot_server(
                        X2RobotOfflineController(controller_params), host="127.0.0.1", port=args.robot_port
                    )
                    thread = threading.Thread(target=server.serve_forever, daemon=True)
                    thread.start()
                    episode_stack.callback(thread.join, 10)
                    episode_stack.callback(server.shutdown)
                    scheduler = OpenPiOfflineScheduler(**scheduler_params)
                    episode_stack.callback(scheduler._shutdown)
                    _validate_served_metadata(
                        metadata,
                        expected,
                        expected_execution_rows,
                        scheduler,
                        requires_memory_config=sidecar is not None,
                    )
                    try:
                        while True:
                            status = scheduler.run_iteration()
                            if status == "stop":
                                break
                            if status != "ok" or process.poll() is not None:
                                raise RuntimeError(f"Offline iteration failed: {status}")
                        save(output / "exit.json", {"returncode": 0})
                    except BaseException as exc:
                        save(output / "exit.json", {"returncode": 1, "error": repr(exc)})
                        raise


if __name__ == "__main__":
    main()
