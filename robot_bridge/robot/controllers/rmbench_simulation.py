"""Bridge-side proxy for the RMBench Python 3.10 simulation worker."""

import logging
import os
import signal
import subprocess
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from robot_bridge.robot.controllers.base import RobotControllerBase
from robot_bridge.robot.controllers.rmbench_rpc import read_frame_fd, write_frame

logger = logging.getLogger(__name__)


# ``get_episode_status`` is a health probe, not a rendering operation.  Once
# the worker is idle it should answer promptly; keeping this bounded prevents
# an idle-but-stuck worker from consuming the benchmark client's 30s budget.
_STATUS_POLL_TIMEOUT = 5.0


class RMBenchWorkerError(RuntimeError):
    """Worker error retaining the episode context needed to end a rollout."""

    def __init__(self, method: str, details: Any):
        details = details if isinstance(details, dict) else {"message": str(details)}
        self.episode_status = details.get("episode_status")
        self.diagnostics = details.get("diagnostics")
        super().__init__(f"RMBench worker {method!r} failed: {details.get('message', details)}")


class RMBenchSimulationController(RobotControllerBase):
    """Run RMBench in its native Python process behind Robot Server.

    ``shutdown`` is intentionally in-process only; this controller never adds
    a remote shutdown/close command to the generic Robot Server surface.
    """

    def __init__(self, config: dict[str, Any] | None = None):
        super().__init__(config)
        config = config or {}
        self._rmbench_root = Path(config["rmbench_root"]).expanduser().resolve()
        self._worker_python = str(config["worker_python"])
        self._worker_script = Path(config.get("worker_script", Path(__file__).with_name("rmbench_sim_worker.py"))).resolve()
        self._startup_timeout = float(config.get("startup_timeout", 30.0))
        self._rpc_timeout = float(config.get("rpc_timeout", 300.0))
        self._shutdown_timeout = float(config.get("shutdown_timeout", 5.0))
        if min(self._startup_timeout, self._rpc_timeout, self._shutdown_timeout) <= 0:
            raise ValueError("startup_timeout, rpc_timeout and shutdown_timeout must be positive")
        if not self._rmbench_root.is_dir() or not self._worker_script.is_file():
            raise ValueError("rmbench_root or worker_script does not exist")

        log_path = Path(config.get("worker_log_path", "logs/rmbench_sim_worker.log")).expanduser().resolve()
        log_path.parent.mkdir(parents=True, exist_ok=True)
        self._stderr = log_path.open("ab", buffering=0)
        self._log_path = str(log_path)
        self._proc: subprocess.Popen | None = None
        self._lock = threading.Lock()
        self._next_request_id = 1
        self._metadata: dict[str, Any] = {}
        self._last_episode_status: dict[str, Any] | None = None
        self._last_diagnostics: dict[str, Any] | None = None
        try:
            self._start_worker()
            self._metadata = self._request("get_metadata", timeout=self._startup_timeout)
        except Exception:
            self._stop_worker(graceful=False)
            self._stderr.close()
            raise

    def _start_worker(self) -> None:
        bridge_root = Path(__file__).resolve().parents[3]
        env = os.environ.copy()
        env.pop("PYTHONHOME", None)
        env["PYTHONPATH"] = os.pathsep.join((str(bridge_root), str(self._rmbench_root)))
        env["RB_RMBENCH_ROOT"] = str(self._rmbench_root)
        self._proc = subprocess.Popen(
            [self._worker_python, "-u", str(self._worker_script)],
            cwd=self._rmbench_root,
            env=env,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=self._stderr,
            bufsize=0,
            start_new_session=True,
        )

    def _error(self, method: str, message: str) -> RMBenchWorkerError:
        return RMBenchWorkerError(method, {
            "message": f"{message}; stderr: {self._log_path}",
            "episode_status": self._last_episode_status,
            "diagnostics": self._last_diagnostics,
        })

    def _remember(self, payload: Any) -> None:
        if not isinstance(payload, dict):
            return
        if isinstance(payload.get("episode_status"), dict):
            self._last_episode_status = dict(payload["episode_status"])
        if isinstance(payload.get("diagnostics"), dict):
            self._last_diagnostics = payload["diagnostics"]

    def _request(
        self, method: str, params: dict[str, Any] | None = None, timeout: float | None = None
    ) -> dict[str, Any]:
        proc = self._proc
        if proc is None or proc.poll() is not None or proc.stdin is None or proc.stdout is None:
            if proc is not None:
                self._stop_worker(graceful=False)
            raise self._error(method, f"worker is not running (returncode={None if proc is None else proc.returncode})")
        request_id = self._next_request_id
        self._next_request_id += 1
        try:
            write_frame(proc.stdin, {"id": request_id, "method": method, "params": params or {}})
            response = read_frame_fd(proc.stdout.fileno(), timeout or self._rpc_timeout)
        except Exception as exc:
            self._stop_worker(graceful=False)
            raise self._error(method, f"RPC failed ({type(exc).__name__}: {exc})") from exc
        if response.get("id") != request_id:
            self._stop_worker(graceful=False)
            raise self._error(method, f"response id {response.get('id')!r} did not match {request_id}")
        if not response.get("ok", False):
            details = response.get("error") or {}
            self._remember(details)
            raise RMBenchWorkerError(method, details)
        result = response.get("result", {})
        if not isinstance(result, dict):
            self._stop_worker(graceful=False)
            raise self._error(method, "worker returned a non-dict result")
        self._remember(result)
        return result

    def _call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        with self._lock:
            return self._request(method, params)

    @staticmethod
    def _kill_group(proc: subprocess.Popen, signum: int) -> None:
        try:
            os.killpg(proc.pid, signum)
        except ProcessLookupError:
            pass

    def _stop_worker(self, graceful: bool = True) -> None:
        proc, self._proc = self._proc, None
        if proc is None:
            return
        if not graceful:
            self._kill_group(proc, signal.SIGTERM)
        elif proc.poll() is None and proc.stdin is not None and proc.stdout is not None:
            try:
                request_id = self._next_request_id
                self._next_request_id += 1
                write_frame(proc.stdin, {"id": request_id, "method": "shutdown", "params": {}})
                response = read_frame_fd(proc.stdout.fileno(), self._shutdown_timeout)
                if response.get("id") != request_id:
                    logger.warning("RMBench worker shutdown response id mismatch")
            except Exception:
                logger.warning("RMBench worker did not complete graceful shutdown", exc_info=True)
        try:
            if proc.poll() is None:
                proc.wait(timeout=self._shutdown_timeout)
        except subprocess.TimeoutExpired:
            self._kill_group(proc, signal.SIGTERM)
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._kill_group(proc, signal.SIGKILL)
                proc.wait(timeout=2.0)
        finally:
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    stream.close()

    def get_metadata(self) -> dict[str, Any]:
        return self._metadata.copy()

    def reset(self, **request) -> dict[str, Any]:
        return self._call("reset", request)

    def _worker_is_running(self) -> bool:
        proc = self._proc
        return bool(
            proc is not None
            and proc.poll() is None
            and proc.stdin is not None
            and proc.stdout is not None
        )

    def _poll_episode_status(self) -> tuple[dict[str, Any], str]:
        """Return a fresh status when idle or a cached one during worker RPC.

        The worker protocol is deliberately serial.  A status request queued
        behind a slow image-bearing ``get_obs`` cannot reveal anything new and
        used to make the benchmark mistake an in-flight observation for a lost
        robot.  The cached reset/observation status is sufficient while the
        worker process remains alive; an absent process is still reported as
        an error immediately.
        """
        if not self._lock.acquire(blocking=False):
            if not self._worker_is_running():
                proc = self._proc
                raise self._error(
                    "get_episode_status",
                    f"worker is not running (returncode={None if proc is None else proc.returncode})",
                )
            if self._last_episode_status is None:
                raise self._error("get_episode_status", "worker is busy before an episode status is available")
            return dict(self._last_episode_status), "cached"
        try:
            status = self._request(
                "get_episode_status",
                timeout=min(self._rpc_timeout, _STATUS_POLL_TIMEOUT),
            )
        finally:
            self._lock.release()
        self._last_episode_status = dict(status)
        return status, "worker"

    def get_episode_status(self) -> dict[str, Any]:
        return self._poll_episode_status()[0]

    def get_obs(self, slave_state_ts=None, master_state_ts=None, image_ts=None, image_format=None, wait_condition=None):
        return self._call("get_obs", {
            "slave_state_ts": slave_state_ts,
            "master_state_ts": master_state_ts,
            "image_ts": image_ts,
            "image_format": image_format,
            "wait_condition": wait_condition,
        })

    def execute(self, actions: dict[str, Any], blocking: bool = False) -> dict[str, Any]:
        return self._call("execute", {"actions": actions, "blocking": bool(blocking)})

    def _handle(self, call: Callable[[], dict[str, Any]], result_key: str | None = None) -> dict[str, Any]:
        try:
            result = call()
        except RMBenchWorkerError as exc:
            return {
                "status": "error",
                "message": str(exc),
                "episode_status": exc.episode_status or self._last_episode_status,
                "diagnostics": exc.diagnostics or self._last_diagnostics,
            }
        return {"status": "ok", **({result_key: result} if result_key else result)}

    def handle_execute(self, request: dict[str, Any]) -> dict[str, Any]:
        actions = request.get("actions")
        if not isinstance(actions, dict):
            return {"status": "error", "message": "actions must be a dict"}
        return self._handle(lambda: self.execute(actions, bool(request.get("blocking", False))))

    def handle_get_obs(self, request: dict[str, Any]) -> dict[str, Any]:
        params = {name: value for name, value in request.items() if name != "cmd"}
        return self._handle(lambda: self.get_obs(**params), "obs")

    def handle_reset(self, request: dict[str, Any]) -> dict[str, Any]:
        return self._handle(lambda: self.reset(**{name: value for name, value in request.items() if name != "cmd"}))

    def handle_get_episode_status(self, request: dict[str, Any]) -> dict[str, Any]:
        try:
            status, source = self._poll_episode_status()
        except RMBenchWorkerError as exc:
            return {
                "status": "error",
                "message": str(exc),
                "worker_state": "lost" if not self._worker_is_running() else "running",
                "episode_status": exc.episode_status or self._last_episode_status,
                "diagnostics": exc.diagnostics or self._last_diagnostics,
            }
        return {
            "status": "ok",
            "worker_state": "running",
            "episode_status_source": source,
            "episode_status": status,
        }

    def is_idle(self) -> bool:
        return bool(self._call("is_idle").get("idle", False))

    def clear_actions(self) -> int:
        return int(self._call("clear_actions").get("dropped", 0))

    def shutdown(self) -> None:
        if self._lock.acquire(blocking=False):
            try:
                self._stop_worker()
            finally:
                self._lock.release()
        else:
            # A controller RPC is reading the worker pipe.  Killing the child
            # makes that read fail and lets its owner reap the streams instead
            # of making Robot Server shutdown wait for the long RPC budget.
            self._stop_worker(graceful=False)
        if not self._stderr.closed:
            self._stderr.close()
