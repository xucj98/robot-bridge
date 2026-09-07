"""Mem-0 M1 proxy that keeps the model in its dedicated Python profile."""

from __future__ import annotations

import base64
import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any

import numpy as np

from robot_bridge.policy.backends.base import PolicyBackend


def _wire_value(value: Any) -> Any:
    if isinstance(value, np.ndarray):
        return {
            "__ndarray__": True,
            "data": base64.b64encode(np.ascontiguousarray(value).tobytes()).decode("ascii"),
            "dtype": value.dtype.str,
            "shape": list(value.shape),
        }
    if isinstance(value, dict):
        return {str(key): _wire_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_wire_value(item) for item in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _from_wire(value: Any) -> Any:
    if isinstance(value, dict) and value.get("__ndarray__"):
        return np.frombuffer(base64.b64decode(value["data"]), dtype=np.dtype(value["dtype"])).reshape(value["shape"])
    if isinstance(value, dict):
        return {key: _from_wire(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_from_wire(item) for item in value]
    return value


class _Mem0Worker:
    """One persistent M1 process, launched with the configured policy Python."""

    def __init__(self, config: dict[str, Any]):
        root = Path(str(config["policy_root"])).expanduser().resolve()
        # Keep a venv's symlink path intact.  Resolving it here would invoke
        # the standalone base interpreter and silently drop the M1 profile.
        python = Path(os.path.abspath(str(Path(str(config["policy_python"])).expanduser())))
        if not (root / "bridge_worker.py").is_file():
            raise FileNotFoundError(f"Mem-0 bridge worker not found under {root}")
        if not python.is_file() or not os.access(python, os.X_OK):
            raise FileNotFoundError(f"Mem-0 policy_python is not an executable file: {python}")
        environment = os.environ.copy()
        environment.pop("PYTHONPATH", None)
        environment.pop("PYTHONHOME", None)
        self._process = subprocess.Popen(
            [str(python), "-m", "Mem-0.bridge_worker"],
            cwd=root.parent,
            env=environment,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            bufsize=1,
        )
        self._lock = threading.Lock()
        self._closed = False
        try:
            self.metadata = self.call({"cmd": "init", "config": config})["metadata"]
        except Exception:
            self.close()
            raise

    def call(self, request: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            process = self._process
            if self._closed or process.stdin is None or process.stdout is None:
                raise RuntimeError("Mem-0 worker is closed")
            try:
                process.stdin.write(json.dumps(_wire_value(request), separators=(",", ":")) + "\n")
                process.stdin.flush()
                line = process.stdout.readline()
            except BrokenPipeError as error:
                raise RuntimeError("Mem-0 worker pipe closed") from error
            if not line:
                raise RuntimeError(f"Mem-0 worker exited with code {process.poll()}")
            response = _from_wire(json.loads(line))
            if not response.get("ok"):
                raise RuntimeError(f"Mem-0 worker failed: {response.get('error', 'unknown error')}")
            return response["result"]

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        process = self._process
        if process.poll() is None:
            try:
                if process.stdin is not None and process.stdout is not None:
                    process.stdin.write('{"cmd":"close"}\n')
                    process.stdin.flush()
                    process.stdout.readline()
                process.wait(timeout=5)
            except (BrokenPipeError, subprocess.TimeoutExpired):
                process.terminate()
                process.wait(timeout=5)
        for stream in (process.stdin, process.stdout):
            if stream is not None:
                stream.close()


class Mem0Backend(PolicyBackend):
    """Keep MemoryBank and smoothing in a dedicated official Mem-0 worker."""

    def __init__(self, config: dict[str, Any]):
        self._config = dict(config)
        if not self._config.get("policy_python"):
            raise ValueError("Mem-0 requires policy_python from its isolated M1 profile")
        if not self._config.get("policy_root") or not self._config.get("deployment_config"):
            raise ValueError("Mem-0 requires policy_root and deployment_config")
        self._worker = _Mem0Worker(self._config)
        self._environment_action_dim = int(self._config.get("environment_action_dim", 14))

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        mode = str(obs.get("mode", ""))
        advance_steps = int(obs.get("advance_steps", 0))
        if advance_steps < 0 or mode not in {"update", "predict"}:
            raise ValueError("Mem-0 infer requires mode=update|predict and non-negative advance_steps")
        if mode == "update":
            if advance_steps:
                raise ValueError("Mem-0 update must not advance the action strip")
            state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
            image = np.asarray(obs["image"])
            if state.shape != (14,) or image.ndim != 3 or image.shape[-1] != 3:
                raise ValueError("Mem-0 update requires state float32[14] and an RGB image")
            self._worker.call({"cmd": "update", "state": state, "image": image, "prompt": str(obs.get("prompt", ""))})
            return {"updated": True}
        result = self._worker.call({"cmd": "predict", "advance_steps": advance_steps})
        actions = np.asarray(result["actions"], dtype=np.float32)
        if actions.ndim != 2 or actions.shape[1] != self._environment_action_dim:
            raise ValueError(
                f"Mem-0 postprocessed actions must be (N, {self._environment_action_dim}), got {actions.shape}"
            )
        return {"actions": actions}

    def reset(self) -> None:
        self._worker.call({"cmd": "reset"})

    def close(self) -> None:
        self._worker.close()

    def __del__(self):
        worker = getattr(self, "_worker", None)
        if worker is not None:
            worker.close()

    def get_metadata(self) -> dict[str, Any]:
        return dict(self._worker.metadata)
