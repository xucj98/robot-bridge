"""Sync jobs — rsync pulls from a train server into the local mirror.

Job state machine: ``queued → running → done | failed | cancelled``.
Concurrency is a semaphore (default 2; the source caps each connection
at ~10MB/s so two in flight saturate what the train server allows).

Only the ``<step>/`` directory is pulled — the deployment unit and
nothing else.  Files sitting next to it on the train server (wandb_id.txt,
*.log, and 12G ``<run>.tar`` leftovers) are not mirrored: nothing here
reads them, and pulling them once doubled a transfer.

The sidecar is written only after rsync fully succeeded — any
interruption leaves no sidecar, so a partially transferred step can
never masquerade as complete.  Retrying a job resumes via
``rsync --partial``.
"""

import logging
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

from robot_bridge.policy_manager.backends import BackendSpec
from robot_bridge.policy_manager.sources import TrainSource
from robot_bridge.policy_manager.store import LocalStore

logger = logging.getLogger(__name__)

# rsync --info=progress2 lines: "  123,456,789  45%   10.23MB/s    0:01:23 ..."
_PROGRESS_RE = re.compile(
    r"([\d,]+)\s+(\d+)%\s+([\d.]+)([kKMG])B/s\s+(\d+):(\d{2})(?::(\d{2}))?"
)
_RATE_UNIT = {"k": 1e3, "K": 1e3, "M": 1e6, "G": 1e9}


@dataclass
class SyncJob:
    id: int
    backend: str
    host: str
    path: str                       # <group>/<run>/<step>
    size: Optional[int]             # from the submission-time du
    kind: str = "checkpoint"       # checkpoint | metadata
    state: str = "queued"
    progress: float = 0.0
    rate_bps: float = 0.0
    eta_s: Optional[float] = None
    error: Optional[str] = None
    created_at: float = field(default_factory=time.time)
    finished_at: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "id": self.id, "backend": self.backend, "host": self.host,
            "path": self.path, "size": self.size, "state": self.state,
            "kind": self.kind,
            "progress": self.progress, "rate_bps": self.rate_bps,
            "eta_s": self.eta_s, "error": self.error,
            "created_at": self.created_at, "finished_at": self.finished_at,
        }


class SyncManager:
    """Owns the job list, the semaphore, and one worker thread per job."""

    def __init__(self, max_concurrent: int = 2, bwlimit_kbps: Optional[int] = None):
        self._sem = threading.Semaphore(max_concurrent)
        self._lock = threading.Lock()
        self._jobs: List[SyncJob] = []
        self._next_id = 1
        self._bwlimit_kbps = bwlimit_kbps
        self._procs: Dict[int, subprocess.Popen] = {}
        self._cancelled: set = set()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------
    def submit(self, spec: BackendSpec, source: TrainSource, path: str,
               size: Optional[int]) -> SyncJob:
        store = LocalStore(spec)
        dst = store.step_dir(source.alias, path)  # validates the path shape
        with self._lock:
            if self._active_on(spec.name, source.alias, path):
                raise ValueError(f"already syncing: {source.alias}/{path}")
            job = SyncJob(id=self._next_id, backend=spec.name,
                          host=source.alias, path=path, size=size)
            self._next_id += 1
            self._jobs.append(job)
        threading.Thread(
            target=self._worker, args=(job, spec, source, store, dst),
            name=f"sync-{job.id}", daemon=True,
        ).start()
        return job

    def submit_metadata(self, spec: BackendSpec, source: TrainSource, path: str) -> SyncJob:
        """Refresh only ``metadata/`` for an already complete local model."""
        store = LocalStore(spec)
        dst = store.step_dir(source.alias, path)
        with self._lock:
            if self._active_on(spec.name, source.alias, path):
                raise ValueError(f"already syncing: {source.alias}/{path}")
            job = SyncJob(
                id=self._next_id,
                backend=spec.name,
                host=source.alias,
                path=path,
                size=None,
                kind="metadata",
            )
            self._next_id += 1
            self._jobs.append(job)
        threading.Thread(
            target=self._worker,
            args=(job, spec, source, store, dst),
            name=f"metadata-sync-{job.id}",
            daemon=True,
        ).start()
        return job

    def cancel(self, job_id: int):
        with self._lock:
            job = self._get(job_id)
            if job.state == "queued":
                # finalize immediately — the worker is parked on the
                # semaphore and would otherwise only notice much later
                self._cancelled.add(job_id)
                job.state, job.finished_at = "cancelled", time.time()
                return
            if job.state != "running":
                raise ValueError(f"job {job_id} is {job.state}, cannot cancel")
            self._cancelled.add(job_id)
            proc = self._procs.get(job_id)
        if proc is not None:
            proc.terminate()

    def jobs(self) -> List[Dict[str, Any]]:
        with self._lock:
            return [j.to_dict() for j in self._jobs]

    def is_syncing(self, backend: str, host: str, path: str) -> bool:
        with self._lock:
            return self._active_on(backend, host, path) is not None

    def active_job(self, backend: str, host: str, path: str) -> Optional[Dict[str, Any]]:
        with self._lock:
            job = self._active_on(backend, host, path)
            return job.to_dict() if job else None

    # ------------------------------------------------------------------
    # Worker
    # ------------------------------------------------------------------
    def _get(self, job_id: int) -> SyncJob:
        for j in self._jobs:
            if j.id == job_id:
                return j
        raise KeyError(f"no such job: {job_id}")

    def _active_on(self, backend: str, host: str, path: str) -> Optional[SyncJob]:
        for j in self._jobs:
            if (j.backend, j.host, j.path) == (backend, host, path) \
                    and j.state in ("queued", "running"):
                return j
        return None

    def _src(self, source: TrainSource, rel: str) -> str:
        base = f"{source.root}/{rel}"
        return base if source.ssh_host is None else f"{source.ssh_host}:{base}"

    def _rsync(self, job: SyncJob, argv: List[str], parse_progress: bool) -> int:
        proc = subprocess.Popen(
            argv, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
        )
        with self._lock:
            self._procs[job.id] = proc
        tail: List[str] = []
        buf = ""
        try:
            while True:
                chunk = proc.stdout.read(256)
                if not chunk:
                    break
                buf += chunk
                # progress2 rewrites the line with \r; treat both as breaks
                *lines, buf = re.split(r"[\r\n]", buf)
                for line in lines:
                    if not line.strip():
                        continue
                    tail.append(line.strip())
                    del tail[:-5]
                    if parse_progress:
                        self._update_progress(job, line)
            return_code = proc.wait()
        finally:
            with self._lock:
                self._procs.pop(job.id, None)
        job.error = None if return_code == 0 else "; ".join(tail[-3:])
        return return_code

    def _update_progress(self, job: SyncJob, line: str):
        m = _PROGRESS_RE.search(line)
        if not m:
            return
        transferred = int(m.group(1).replace(",", ""))
        percent = int(m.group(2))
        if job.size:
            job.progress = min(transferred / job.size, 1.0)
        else:
            job.progress = percent / 100.0
        # Every time a file finishes, rsync repeats the line with an
        # "(xfr#N, to-chk=…)" suffix — and on *that* line the time column
        # holds the elapsed time, not an ETA (and the rate is the running
        # average).  Reading it as an ETA is what made a finished sync
        # claim "ETA 20m34s".  Only in-flight lines carry a real ETA.
        if "xfr#" in line:
            return
        job.rate_bps = float(m.group(3)) * _RATE_UNIT[m.group(4)]
        h, mm, ss = m.group(5), m.group(6), m.group(7)
        parts = [int(h), int(mm)] + ([int(ss)] if ss else [])
        job.eta_s = float(sum(v * 60 ** (len(parts) - 1 - i) for i, v in enumerate(parts)))

    def _worker(self, job: SyncJob, spec: BackendSpec, source: TrainSource,
                store: LocalStore, dst):
        with self._sem:
            with self._lock:
                if job.state == "cancelled" or job.id in self._cancelled:
                    if job.state != "cancelled":
                        job.state, job.finished_at = "cancelled", time.time()
                    return
                job.state = "running"
            logger.info("Sync #%d started: %s/%s", job.id, job.host, job.path)
            try:
                dst.mkdir(parents=True, exist_ok=True)
                argv = ["rsync", "-a", "--partial", "--info=progress2",
                        "--no-inc-recursive"]
                if self._bwlimit_kbps:
                    argv += [f"--bwlimit={self._bwlimit_kbps}"]
                if job.kind == "metadata":
                    (dst / "metadata").mkdir(parents=True, exist_ok=True)
                    src = self._src(source, job.path + "/metadata") + "/"
                    target = str(dst / "metadata") + "/"
                    rc = self._rsync(job, argv + [src, target], parse_progress=False)
                else:
                    rc = self._rsync(
                        job,
                        argv + [self._src(source, job.path) + "/", str(dst) + "/"],
                        parse_progress=True,
                    )
                if job.id in self._cancelled:
                    job.state = "cancelled"
                elif rc == 0:
                    if job.kind == "checkpoint":
                        store.write_sidecar(
                            dst,
                            source=f"{source.alias}:{source.root}",
                            nbytes=job.size,
                        )
                    job.progress, job.eta_s, job.state = 1.0, 0.0, "done"
                else:
                    job.state = "failed"
            except Exception as e:
                logger.exception("Sync #%d crashed", job.id)
                job.state, job.error = "failed", str(e)
            finally:
                job.finished_at = time.time()
                logger.info("Sync #%d finished: %s (%s)", job.id, job.state, job.error or "ok")
