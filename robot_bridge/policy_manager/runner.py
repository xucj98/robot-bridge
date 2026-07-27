"""Policy server lifecycle — spawn / probe / watch / stop the child process.

State machine::

    stopped → starting → running → stopping → stopped
              starting|running → error        (crash, probe timeout)

Switching models = switching processes (never in-process reload): the
old server is stopped first, then the new one spawned and probed with
``get_metadata`` until ready.  A crash (exit while not stopping) goes
to ``error`` and is NOT auto-restarted — a dead inference server means
something is wrong; restarting would hide it.
"""

import json
import logging
import os
import signal
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

from robot_bridge.policy_manager.backends import BackendSpec, launch_overrides

logger = logging.getLogger(__name__)


def _default_python() -> str:
    return os.environ.get(
        "RB_PY", os.path.expanduser("~/Projects/openpi/.venv/bin/python")
    )


class PolicyServerRunner:
    """Owns the single policy server child process on this machine."""

    def __init__(
        self,
        repo_root: Path,
        python_exe: Optional[str] = None,
        port: Optional[int] = None,
        gpu: Optional[str] = None,
        probe_timeout_s: float = 180.0,
        probe_interval_s: float = 2.0,
        sigint_grace_s: float = 5.0,
        sigterm_grace_s: float = 5.0,
        log_file: Optional[Path] = None,
    ):
        self._repo_root = Path(repo_root)
        self._python = python_exe or _default_python()
        self._port = port if port is not None else int(os.environ.get("RB_POLICY_PORT", 8000))
        self._gpu = gpu if gpu is not None else os.environ.get("RB_POLICY_GPU", "0")
        self._probe_timeout = probe_timeout_s
        self._probe_interval = probe_interval_s
        self._sigint_grace = sigint_grace_s
        self._sigterm_grace = sigterm_grace_s
        self._log_file = log_file or self._repo_root / "logs" / "policy_server.log"

        self._lock = threading.RLock()
        self._state = "stopped"
        self._generation = 0            # bumped on every stop/deploy; stale monitors exit
        self._proc: Optional[subprocess.Popen] = None
        self._current: Optional[Dict[str, Any]] = None   # backend/host/path/policy_config
        self._metadata: Optional[Dict[str, Any]] = None
        self._error: Optional[str] = None
        self._started_at: Optional[float] = None
        self._log: deque = deque(maxlen=2000)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def deploy(self, spec: BackendSpec, host: str, path: str, step_dir: Path,
               policy_config: Optional[str] = None):
        """Start ``step_dir`` (stopping any running server first).

        Returns immediately after the transition is claimed; progress is
        visible via ``get_status`` (starting → running | error).
        """
        with self._lock:
            if self._state in ("starting", "stopping"):
                raise RuntimeError(f"busy: server is {self._state}")
            self._generation += 1
            gen = self._generation
            old_proc = self._proc
            self._state = "stopping" if old_proc and old_proc.poll() is None else "starting"
            self._error = None
        target = {"backend": spec.name, "host": host, "path": path,
                  "policy_config": policy_config}
        threading.Thread(
            target=self._deploy_worker, args=(gen, spec, target, step_dir),
            name="policy-deploy", daemon=True,
        ).start()

    def stop(self):
        """Stop the server (keeps ``current`` so the UI can restart it)."""
        with self._lock:
            if self._state == "stopping":
                raise RuntimeError("busy: server is stopping")
            self._generation += 1
            proc = self._proc
            if proc is None or proc.poll() is not None:
                self._proc, self._state = None, "stopped"
                return
            self._state = "stopping"
        threading.Thread(
            target=self._stop_worker, args=(proc,), name="policy-stop", daemon=True,
        ).start()

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            cur = dict(self._current) if self._current else None
            return {
                "state": self._state,
                "current": cur,
                "model": f"{cur['host']}/{cur['path']}" if cur else None,
                "port": self._port,
                "gpu": self._gpu,
                "pid": self._proc.pid if self._proc and self._proc.poll() is None else None,
                "since": self._started_at,
                "metadata": self._metadata,
                "error": self._error,
            }

    def get_log(self, lines: int = 200) -> List[str]:
        buf = list(self._log)
        return buf[max(0, len(buf) - lines):]

    def is_busy(self) -> bool:
        with self._lock:
            return self._state in ("starting", "stopping")

    def is_active(self, backend: str, host: str, path: str) -> bool:
        """True if this model is the one being started/run/stopped."""
        with self._lock:
            if self._state not in ("starting", "running", "stopping"):
                return False
            cur = self._current or {}
            return (cur.get("backend"), cur.get("host"), cur.get("path")) == \
                (backend, host, path)

    def shutdown(self):
        """Synchronous stop for manager exit (children die with the manager)."""
        with self._lock:
            self._generation += 1
            proc, self._proc, self._state = self._proc, None, "stopped"
        if proc is not None and proc.poll() is None:
            self._terminate(proc)

    # ------------------------------------------------------------------
    # Workers
    # ------------------------------------------------------------------
    def _deploy_worker(self, gen: int, spec: BackendSpec, target: Dict[str, Any],
                       step_dir: Path):
        with self._lock:
            old_proc = self._proc
        if old_proc is not None and old_proc.poll() is None:
            self._terminate(old_proc)
        with self._lock:
            if gen != self._generation:
                return  # superseded by a newer stop/deploy
            self._proc = None
            self._current = target
            self._metadata = None
            self._started_at = time.time()
            self._state = "starting"
        argv = [
            self._python, "scripts/run_policy_server.py",
            "--config", spec.config, "--port", str(self._port),
            "--overrides", *launch_overrides(step_dir, target["policy_config"]),
        ]
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(self._gpu)}
        logger.info("Starting policy server: %s", " ".join(argv))
        try:
            self._log_file.parent.mkdir(parents=True, exist_ok=True)
            proc = subprocess.Popen(
                argv, cwd=self._repo_root, env=env, text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
        except OSError as e:
            with self._lock:
                if gen == self._generation:
                    self._state, self._error = "error", f"spawn failed: {e}"
            return
        with self._lock:
            if gen != self._generation:  # raced with stop(): kill the orphan
                self._terminate(proc)
                return
            self._proc = proc
        threading.Thread(target=self._log_reader, args=(proc,),
                         name="policy-log", daemon=True).start()
        self._monitor(gen, proc)

    def _stop_worker(self, proc: subprocess.Popen):
        self._terminate(proc)
        with self._lock:
            if self._proc is proc:
                self._proc = None
            if self._state == "stopping":
                self._state = "stopped"

    def _monitor(self, gen: int, proc: subprocess.Popen):
        """Probe until ready, then watch for unexpected exit."""
        deadline = time.monotonic() + self._probe_timeout
        while True:
            with self._lock:
                if gen != self._generation:
                    return
                state = self._state
            rc = proc.poll()
            if rc is not None:
                with self._lock:
                    if gen == self._generation and state != "stopping":
                        self._state = "error"
                        self._error = f"policy server exited (rc={rc})"
                        logger.error("%s", self._error)
                return
            if state == "starting":
                if time.monotonic() > deadline:
                    self._terminate(proc)
                    with self._lock:
                        if gen == self._generation:
                            self._state = "error"
                            self._error = f"not ready after {self._probe_timeout:.0f}s, killed"
                            logger.error("%s", self._error)
                    return
                meta = self._probe()
                if meta is not None:
                    with self._lock:
                        if gen != self._generation:
                            return
                        self._metadata = meta
                        self._state = "running"
                    logger.info("Policy server ready on port %d", self._port)
            time.sleep(self._probe_interval if state == "starting" else 1.0)

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------
    def _probe(self) -> Optional[Dict[str, Any]]:
        """One get_metadata attempt; None = not ready yet."""
        import websockets.sync.client
        from robot_bridge.transport.codec import packb, unpackb
        try:
            ws = websockets.sync.client.connect(
                f"ws://127.0.0.1:{self._port}", open_timeout=2.0,
                compression=None, max_size=None,
            )
        except Exception:
            return None
        try:
            ws.send(packb({"cmd": "get_metadata"}))
            resp = unpackb(ws.recv(timeout=10.0))
            if resp.get("status") != "ok":
                return None
            # JSON round-trip: the control plane speaks plain JSON
            return json.loads(json.dumps(resp.get("metadata") or {}, default=str))
        except Exception:
            return None
        finally:
            try:
                ws.close()
            except Exception:
                pass

    def _terminate(self, proc: subprocess.Popen):
        """SIGINT (graceful shutdown path), escalate to SIGTERM/SIGKILL."""
        for sig, grace in ((signal.SIGINT, self._sigint_grace),
                           (signal.SIGTERM, self._sigterm_grace),
                           (signal.SIGKILL, 5.0)):
            if proc.poll() is not None:
                return
            try:
                proc.send_signal(sig)
            except ProcessLookupError:
                return
            try:
                proc.wait(timeout=grace)
                return
            except subprocess.TimeoutExpired:
                logger.warning("policy server ignored %s, escalating", sig.name)

    def _log_reader(self, proc: subprocess.Popen):
        try:
            with open(self._log_file, "a", encoding="utf-8") as f:
                for line in proc.stdout:
                    line = line.rstrip("\n")
                    self._log.append(line)
                    f.write(line + "\n")
                    f.flush()
        except Exception:
            logger.exception("policy server log reader died")
