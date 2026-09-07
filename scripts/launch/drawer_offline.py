#!/usr/bin/env python3
"""按输入 manifest 顺序评估 drawer 两模型；仅在 GPU 已分配后启动。"""

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shlex
import shutil
import signal
import socket
import subprocess
import sys
import threading

from robot_bridge.robot.controllers.x2robot_offline import X2RobotOfflineController
from robot_bridge.robot.server import create_robot_server
from robot_bridge.scheduler.openpi_offline import OpenPiOfflineScheduler
from robot_bridge.transport.websocket import WebSocketClient


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def stop(process, record):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
    save(record, {"returncode": process.returncode, "shutdown_requested": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "raw-root", "rmbench", "policy-python", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--policy-port", type=int, default=int(os.environ.get("RB_POLICY_PORT", 8946)))
    parser.add_argument("--robot-port", type=int, default=int(os.environ.get("RB_ROBOT_PORT", 9946)))
    args = parser.parse_args()
    for name in ("manifest", "raw_root", "rmbench", "output"):
        setattr(args, name, getattr(args, name).resolve())
    args.policy_python = args.policy_python.absolute()  # Preserve the venv interpreter symlink.
    if args.policy_port == args.robot_port:
        raise ValueError("Policy and robot ports must differ")
    for port in (args.policy_port, args.robot_port):
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", port))
    repo = Path(__file__).resolve().parents[2]
    def commit(root):
        return subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    manifest = json.loads(args.manifest.read_text())
    replay = manifest["drawer_offline_replay"]
    if [ep["episode_index"] for ep in replay["episodes"]] != [1, 22, 23, 24, 26]:
        raise ValueError("Expected the approved five-episode order")
    for root in (repo, args.rmbench):
        if subprocess.check_output(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"]):
            raise RuntimeError(f"Commit runtime changes before formal evaluation: {root}")
    args.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(args.manifest, args.output / "input_manifest.json")
    evidence = replay["dataset"]["content_tree_hash"]
    hashes = args.manifest.parent / Path(evidence["evidence"]).name
    if sha256(hashes) != evidence["evidence_sha256"]:
        raise ValueError("Input hash evidence differs from manifest")
    shutil.copy2(hashes, args.output / hashes.name)
    for row in json.loads(hashes.read_text())["files"]:
        if sha256(args.raw_root / row["path"]) != row["sha256"]:
            raise ValueError(f"Raw input hash mismatch: {row['path']}")
    save(args.output / "provenance.json", {
        "source_commits": {"robot-bridge": commit(repo), "RMBench": commit(args.rmbench)},
        "manifest_sha256": sha256(args.manifest), "lock_sha256": sha256(repo / "uv.lock"),
        "interpreters": {"bridge": sys.executable, "policy": str(args.policy_python)},
        "command": shlex.join([sys.executable, *sys.argv]),
    })
    checkpoints = {entry["id"]: entry for entry in manifest["checkpoints"]}
    for model in replay["models"]:
        run = args.output / model
        run.mkdir()
        reference = checkpoints[model]
        checkpoint = args.rmbench / Path(reference["path"]).relative_to("RMBench")
        shutil.copytree(checkpoint / "metadata", run / "metadata", ignore=shutil.ignore_patterns("code", "code_snapshot*", "*.py", "__pycache__", ".git"))
        save(run / "checkpoint.json", reference)
        save(run / "metadata_hashes.json", {str(p.relative_to(run / "metadata")): sha256(p)
                                           for p in sorted((run / "metadata").rglob("*")) if p.is_file()})
        config = run / "policy.json"
        save(config, {"backend": "openpi", "params": {"policy_dir": str(checkpoint)}})
        command = [str(args.policy_python), str(repo / "scripts/run_policy_server.py"),
                   "--config", str(config), "--host", "127.0.0.1", "--port", str(args.policy_port)]
        save(run / "policy_command.json", command)
        with ExitStack() as stack:
            log = stack.enter_context((run / "policy.log").open("w"))
            process = subprocess.Popen(command, cwd=repo, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
            stack.callback(stop, process, run / "policy_exit.json")
            client = WebSocketClient(f"ws://127.0.0.1:{args.policy_port}", timeout=600)
            try:
                response = client.call({"cmd": "get_metadata"})
                if response.get("status") != "ok":
                    raise RuntimeError(response)
                metadata = response["metadata"]
                save(run / "served_metadata.json", metadata)
                if (metadata["policy_hz"], metadata["action_horizon"], metadata["query_stride"]) != (15, 30, 15):
                    raise ValueError("Served metadata does not match drawer manifest timing")
            finally:
                client.close()
            for episode in replay["episodes"]:
                output = run / str(episode["episode_index"])
                view = output / "input"
                view.mkdir(parents=True)
                (view / episode["name"]).symlink_to((args.raw_root / episode["name"]).resolve(), target_is_directory=True)
                params = dict(dataset_dir=str(view), output_dir=str(output), num_episodes=1)
                scheduler_params = dict(policy_url=f"ws://127.0.0.1:{args.policy_port}",
                                        robot_url=f"ws://127.0.0.1:{args.robot_port}",
                                        master_source="last_infer", phase_source="last_infer", latency_step=0, move_steps=15)
                save(output / "config.json", {"controller": params, "scheduler": scheduler_params})
                save(output / "exit.json", {"returncode": None, "status": "starting"})
                with ExitStack() as episode_stack:
                    server = create_robot_server(X2RobotOfflineController(params), host="127.0.0.1", port=args.robot_port)
                    thread = threading.Thread(target=server.serve_forever, daemon=True)
                    thread.start()
                    episode_stack.callback(thread.join, 10)
                    episode_stack.callback(server.shutdown)
                    scheduler = OpenPiOfflineScheduler(**scheduler_params)
                    episode_stack.callback(scheduler._shutdown)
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
