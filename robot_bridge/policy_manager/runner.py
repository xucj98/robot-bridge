"""Policy server instances — one child process per model, keyed by port.

``PolicyInstance`` owns one child process::

    (new) → starting → running → stopping → (entry removed)
            starting|running → error → (closed → entry removed)
                               ↑ crash, probe timeout, spawn failure, startup OOM

There is no ``stopped`` state: a stopped instance is no longer an object.
``error`` is the one non-live state that lingers, because it carries the
reason the user still needs to read.

``InstanceRegistry`` owns ``{port: PolicyInstance}``: port allocation
(lowest free ≥ base, no upper bound), bind prechecks, and the GPU memory
env var injection.  Switching a model = switching processes; nothing is
ever reloaded in place.
"""

import json
import logging
import os
import signal
import socket
import subprocess
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional

from robot_bridge.policy_manager import gpus as gpus_mod
from robot_bridge.policy_manager.backends import BackendSpec, launch_overrides

logger = logging.getLogger(__name__)

LIVE_STATES = ("starting", "running", "stopping")


def _default_python() -> str:
    return os.environ.get(
        "RB_PY", os.path.expanduser("~/Projects/openpi/.venv/bin/python")
    )


class PortInUse(Exception):
    """Port unavailable; carries what holds it so the UI can offer a fix."""

    def __init__(self, port: int, by_instance: bool, message: str,
                 instance: Optional[Dict[str, Any]] = None):
        super().__init__(message)
        self.port = port
        self.by_instance = by_instance
        self.instance = instance

    @property
    def reason(self) -> str:
        return "port_in_use_by_instance" if self.by_instance else "port_in_use_external"


def port_is_free(port: int) -> bool:
    """True if the policy server could bind ``port`` right now.

    SO_REUSEADDR mirrors what the real server does (``websockets`` binds
    through ``socket.create_server``, which sets it on POSIX): it allows
    rebinding a port left in TIME_WAIT by a just-stopped instance, so a
    restart gets its port back instead of drifting upward.  It does NOT
    allow two listeners — a live server still fails with EADDRINUSE, so
    conflicts stay loud.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind(("0.0.0.0", port))
            return True
        except OSError:
            return False


class PolicyInstance:
    """One policy server child process, identified by its port."""

    def __init__(
        self,
        port: int,
        gpu: Optional[str],
        spec: BackendSpec,
        host: str,
        path: str,
        step_dir: Path,
        python_exe: str,
        repo_root: Path,
        log_file: Path,
        policy_config: Optional[str] = None,
        memory_gb: Optional[float] = None,
        memory_fraction: Optional[float] = None,
        probe_timeout_s: float = 180.0,
        probe_interval_s: float = 2.0,
        sigint_grace_s: float = 5.0,
        sigterm_grace_s: float = 5.0,
    ):
        self.port = port
        self.gpu = gpu
        self.backend = spec.name
        self.host = host
        self.path = path
        self.policy_config = policy_config
        self.memory_gb = memory_gb

        self._spec = spec
        self._step_dir = step_dir
        self._python = python_exe
        self._repo_root = Path(repo_root)
        self._log_file = log_file
        self._memory_fraction = memory_fraction
        self._probe_timeout = probe_timeout_s
        self._probe_interval = probe_interval_s
        self._sigint_grace = sigint_grace_s
        self._sigterm_grace = sigterm_grace_s

        self._lock = threading.RLock()
        self._state = "starting"
        self._generation = 0
        self._proc: Optional[subprocess.Popen] = None
        self._metadata: Optional[Dict[str, Any]] = None
        self._error: Optional[str] = None
        self._started_at = time.time()
        self._log: deque = deque(maxlen=2000)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def start(self):
        """Spawn the child and watch it (returns immediately)."""
        with self._lock:
            self._generation += 1
            gen = self._generation
            self._state = "starting"
            self._error = None
            self._metadata = None
            self._started_at = time.time()
        threading.Thread(target=self._start_worker, args=(gen,),
                         name=f"policy-start-{self.port}", daemon=True).start()

    def stop(self, wait: bool = False):
        """Terminate the child.  Also the "close" action for error entries
        (the process is already gone, so only bookkeeping is left)."""
        with self._lock:
            if self._state == "stopping":
                raise RuntimeError(f"instance :{self.port} is already stopping")
            self._generation += 1
            proc = self._proc
            if proc is None or proc.poll() is not None:
                self._proc, self._state = None, "stopped"
                return
            self._state = "stopping"
        if wait:
            self._stop_worker(proc)
        else:
            threading.Thread(target=self._stop_worker, args=(proc,),
                             name=f"policy-stop-{self.port}", daemon=True).start()

    @property
    def state(self) -> str:
        with self._lock:
            return self._state

    def is_live(self) -> bool:
        return self.state in LIVE_STATES

    def get_status(self) -> Dict[str, Any]:
        with self._lock:
            proc = self._proc
            return {
                "port": self.port,
                "gpu": self.gpu,
                "state": self._state,
                "backend": self.backend,
                "host": self.host,
                "path": self.path,
                "model": f"{self.host}/{self.path}",
                "policy_config": self.policy_config,
                "memory_gb": self.memory_gb,
                "memory_fraction": self._memory_fraction,
                "pid": proc.pid if proc and proc.poll() is None else None,
                "since": self._started_at,
                "metadata": self._metadata,
                "error": self._error,
            }

    def get_log(self, lines: int = 200) -> List[str]:
        buf = list(self._log)
        return buf[max(0, len(buf) - lines):]

    def matches(self, backend: str, host: str, path: str) -> bool:
        return (self.backend, self.host, self.path) == (backend, host, path)

    # ------------------------------------------------------------------
    # Workers
    # ------------------------------------------------------------------
    def _argv(self) -> List[str]:
        return [
            self._python, "scripts/run_policy_server.py",
            "--config", self._spec.config, "--port", str(self.port),
            "--overrides", *launch_overrides(self._step_dir, self.policy_config),
        ]

    def _env(self) -> Dict[str, str]:
        env = {**os.environ}
        if self.gpu is not None:
            env["CUDA_VISIBLE_DEVICES"] = str(self.gpu)
        # Memory limiting only when the backend declares a mechanism and
        # the operator gave a value; torch-style backends allocate on demand.
        if self._spec.gpu_memory_env and self._memory_fraction is not None:
            env[self._spec.gpu_memory_env] = str(self._memory_fraction)
        return env

    def _start_worker(self, gen: int):
        argv = self._argv()
        logger.info("Starting policy server :%d (gpu=%s, mem=%s): %s",
                    self.port, self.gpu, self.memory_gb, " ".join(argv))
        try:
            self._log_file.parent.mkdir(parents=True, exist_ok=True)
            proc = subprocess.Popen(
                argv, cwd=self._repo_root, env=self._env(), text=True,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            )
        except OSError as e:
            with self._lock:
                if gen == self._generation:
                    self._state, self._error = "error", f"spawn failed: {e}"
            return
        with self._lock:
            if gen != self._generation:   # raced with stop(): kill the orphan
                self._terminate(proc)
                return
            self._proc = proc
        threading.Thread(target=self._log_reader, args=(proc,),
                         name=f"policy-log-{self.port}", daemon=True).start()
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
                        logger.error("Instance :%d %s", self.port, self._error)
                return
            if state == "starting":
                if time.monotonic() > deadline:
                    self._terminate(proc)
                    with self._lock:
                        if gen == self._generation:
                            self._state = "error"
                            self._error = f"not ready after {self._probe_timeout:.0f}s, killed"
                            logger.error("Instance :%d %s", self.port, self._error)
                    return
                meta = self._probe()
                if meta is not None:
                    with self._lock:
                        if gen != self._generation:
                            return
                        self._metadata = meta
                        self._state = "running"
                    logger.info("Policy server ready on port %d", self.port)
            time.sleep(self._probe_interval if state == "starting" else 1.0)

    def _probe(self) -> Optional[Dict[str, Any]]:
        """One get_metadata attempt; None = not ready yet."""
        import websockets.sync.client
        from robot_bridge.transport.codec import packb, unpackb
        try:
            ws = websockets.sync.client.connect(
                f"ws://127.0.0.1:{self.port}", open_timeout=2.0,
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
                logger.warning("policy server :%d ignored %s, escalating",
                               self.port, sig.name)

    def _log_reader(self, proc: subprocess.Popen):
        try:
            with open(self._log_file, "a", encoding="utf-8") as f:
                for line in proc.stdout:
                    line = line.rstrip("\n")
                    self._log.append(line)
                    f.write(line + "\n")
                    f.flush()
        except Exception:
            logger.exception("policy server :%d log reader died", self.port)


class InstanceRegistry:
    """All policy server instances on this machine, keyed by port."""

    def __init__(
        self,
        repo_root: Path,
        python_exe: Optional[str] = None,
        port_base: Optional[int] = None,
        default_gpu: Optional[str] = None,
        inventory: Optional[gpus_mod.GpuInventory] = None,
        probe_timeout_s: float = 180.0,
        probe_interval_s: float = 2.0,
        sigint_grace_s: float = 5.0,
        sigterm_grace_s: float = 5.0,
        log_dir: Optional[Path] = None,
    ):
        self._repo_root = Path(repo_root)
        self._python = python_exe or _default_python()
        self._port_base = port_base if port_base is not None \
            else int(os.environ.get("RB_POLICY_PORT", 8000))
        self._default_gpu = default_gpu if default_gpu is not None \
            else os.environ.get("RB_POLICY_GPU")
        self._inventory = inventory or gpus_mod.GpuInventory()
        self._log_dir = Path(log_dir) if log_dir else self._repo_root / "logs"
        self._instance_kwargs = dict(
            probe_timeout_s=probe_timeout_s, probe_interval_s=probe_interval_s,
            sigint_grace_s=sigint_grace_s, sigterm_grace_s=sigterm_grace_s,
        )
        self._lock = threading.RLock()
        self._instances: Dict[int, PolicyInstance] = {}

    @property
    def port_base(self) -> int:
        return self._port_base

    @property
    def inventory(self) -> gpus_mod.GpuInventory:
        return self._inventory

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------
    def statuses(self) -> List[Dict[str, Any]]:
        with self._lock:
            instances = sorted(self._instances.values(), key=lambda i: i.port)
        return [i.get_status() for i in instances]

    def get(self, port: int) -> PolicyInstance:
        with self._lock:
            if port not in self._instances:
                raise KeyError(f"no instance on port {port}")
            return self._instances[port]

    def ports_of(self, backend: str, host: str, path: str) -> List[int]:
        """Ports serving this model (live instances only)."""
        with self._lock:
            return sorted(i.port for i in self._instances.values()
                          if i.matches(backend, host, path) and i.is_live())

    def suggested_port(self) -> int:
        with self._lock:
            return self._find_free_port()

    def suggested_gpu(self) -> Optional[str]:
        return self._inventory.suggest_gpu() or self._default_gpu

    # ------------------------------------------------------------------
    # Mutations
    # ------------------------------------------------------------------
    def deploy(
        self,
        spec: BackendSpec,
        host: str,
        path: str,
        step_dir: Path,
        port: Optional[int] = None,
        gpu: Optional[str] = None,
        memory_gb: Optional[float] = None,
        policy_config: Optional[str] = None,
        replace: bool = False,
    ) -> PolicyInstance:
        """Start ``step_dir`` on ``port`` (allocated if not given).

        Raises PortInUse when the port is held by an external process, or
        by a live instance without ``replace``.
        """
        gpu = str(gpu) if gpu is not None else self.suggested_gpu()
        fraction = self._resolve_fraction(spec, gpu, memory_gb)

        with self._lock:
            if port is None:
                port = self._find_free_port()
            else:
                port = int(port)
                self._check_port(port, replace=replace)
            old = self._instances.get(port)
            instance = PolicyInstance(
                port=port, gpu=gpu, spec=spec, host=host, path=path,
                step_dir=step_dir, python_exe=self._python,
                repo_root=self._repo_root,
                log_file=self._log_dir / f"policy_server_{port}.log",
                policy_config=policy_config, memory_gb=memory_gb,
                memory_fraction=fraction, **self._instance_kwargs,
            )
            self._instances[port] = instance

        if old is not None and old.is_live():
            old.stop(wait=True)     # port must be free before the new bind
        instance.start()
        return instance

    def stop(self, port: int):
        """Stop and forget the instance on ``port`` (frees the port)."""
        instance = self.get(int(port))
        instance.stop(wait=True)
        with self._lock:
            if self._instances.get(int(port)) is instance:
                del self._instances[int(port)]

    def shutdown(self):
        """Synchronous stop of every instance (manager exit)."""
        with self._lock:
            instances = list(self._instances.values())
            self._instances.clear()
        for instance in instances:
            try:
                instance.stop(wait=True)
            except Exception:
                logger.exception("Failed to stop instance :%d", instance.port)

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------
    def _resolve_fraction(self, spec: BackendSpec, gpu: Optional[str],
                          memory_gb: Optional[float]) -> Optional[float]:
        """GB → fraction of the target card's total memory."""
        if memory_gb is None or not spec.gpu_memory_env:
            return None
        gpu_info = self._inventory.find(gpu) if gpu is not None else None
        if gpu_info is None:
            logger.warning("GPU %s not in inventory; ignoring memory_gb=%s",
                           gpu, memory_gb)
            return None
        return gpus_mod.memory_fraction(float(memory_gb), gpu_info)

    def _check_port(self, port: int, replace: bool):
        existing = self._instances.get(port)
        if existing is not None and existing.is_live() and not replace:
            raise PortInUse(
                port, by_instance=True,
                message=(f"端口 {port} 正在运行 {existing.host}/{existing.path}"),
                instance=existing.get_status(),
            )
        if existing is None and not port_is_free(port):
            raise PortInUse(
                port, by_instance=False,
                message=(f"端口 {port} 被本机其他进程占用"),
            )

    def _find_free_port(self) -> int:
        """Lowest free port ≥ base.  Free = no registry entry (error
        entries keep their port so their failure stays readable) and
        nothing else listening."""
        port = self._port_base
        while port in self._instances or not port_is_free(port):
            port += 1
            if port > 65535:
                raise RuntimeError("no free port available")
        return port
