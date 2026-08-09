import logging
import logging.handlers
import multiprocessing
import os
import sys
import time
from collections import deque
from pathlib import Path
from typing import List, Optional, Union


DEFAULT_LOG_FORMAT = "%(asctime)s [%(name)s] %(levelname)s: %(message)s"
PROJECT_LOGGERS = ("robot_bridge", "__main__")

# Where logs land, and how much of them survives — fixed behaviour, not
# config (conventions §1): every machine has the repo, and nobody needs
# a different answer per deployment.  ``logs/`` is gitignored.
DEFAULT_LOG_DIR = Path(__file__).resolve().parents[2] / "logs"
LOG_RETENTION_DAYS = 14
# Per-run cap: a long-lived server rotates within its own run's file set.
LOG_MAX_BYTES = 32 * 1024 * 1024
LOG_BACKUP_COUNT = 3


class RingBufferHandler(logging.Handler):
    """Keeps the last ``capacity`` formatted log lines in memory.

    Attached to the root logger by :func:`configure_logging` so any
    server can expose its recent log via a ``get_log`` command without
    touching files.  Sees the same records as the stdout handler.
    """

    def __init__(self, capacity: int = 2000):
        super().__init__()
        self._buffer: deque = deque(maxlen=capacity)
        self.setFormatter(logging.Formatter(DEFAULT_LOG_FORMAT))

    def emit(self, record: logging.LogRecord) -> None:
        try:
            self._buffer.append(self.format(record))
        except Exception:
            self.handleError(record)

    def tail(self, lines: Optional[int] = None) -> List[str]:
        buf = list(self._buffer)
        if lines is not None and lines >= 0:
            return buf[len(buf) - min(lines, len(buf)):]
        return buf


_ring_buffer: Optional[RingBufferHandler] = None
_file_handler: Optional[logging.Handler] = None


def _default_role() -> str:
    """Name of the log directory for this process.

    Derived from the entry script (``run_scheduler.py`` → ``scheduler``)
    so every server gets its own directory without passing a name.
    Worker processes (``mp.Process``) inherit the parent's ``argv`` —
    the process name disambiguates them (``robot_server-stream_worker``).
    """
    stem = Path(sys.argv[0] or "python").stem
    # str.removeprefix needs 3.9+; the x1 container venv is 3.8.
    role = (stem[len("run_"):] if stem.startswith("run_") else stem) or "python"
    proc_name = multiprocessing.current_process().name
    if proc_name != "MainProcess":
        role = f"{role}-{proc_name}"
    return role


def _default_log_dir() -> Optional[Path]:
    """Base log directory when the caller doesn't name one.

    None under pytest: a test run must not litter the repo's ``logs/``,
    and patching the constant from a fixture would not reach the
    servers tests spawn as *subprocesses* — those inherit
    ``PYTEST_VERSION``, so the check works from either side.
    """
    if os.environ.get("PYTEST_VERSION"):
        return None
    return DEFAULT_LOG_DIR


def _prune_old_logs(role_dir: Path, keep: Path) -> None:
    """Delete log files older than the retention window (best effort)."""
    cutoff = time.time() - LOG_RETENTION_DAYS * 86400
    for path in role_dir.glob("*.log*"):
        if path == keep or path.is_symlink():
            continue
        try:
            if path.stat().st_mtime < cutoff:
                path.unlink()
        except OSError:
            pass


def _link_latest(role_dir: Path, target: Path) -> None:
    """Point ``latest.log`` at this run's file (best effort)."""
    link = role_dir / "latest.log"
    tmp = role_dir / "latest.log.tmp"
    try:
        tmp.unlink(missing_ok=True)
        tmp.symlink_to(target.name)
        os.replace(tmp, link)
    except OSError:
        pass


def _create_file_handler(log_dir: Path, role: str) -> Optional[logging.Handler]:
    """One rotating file per process run: ``<log_dir>/<role>/<ts>-<pid>.log``.

    Per-run files rather than one shared file per role: several
    processes write concurrently on the same machine (policy server
    instances, the robot server's worker processes), and concurrent
    rotation of a shared file loses lines.  A run maps to exactly one
    file, which is what post-mortem debugging needs.
    """
    role_dir = log_dir / role
    try:
        role_dir.mkdir(parents=True, exist_ok=True)
        path = role_dir / f"{time.strftime('%Y%m%d-%H%M%S')}-{os.getpid()}.log"
        handler = logging.handlers.RotatingFileHandler(
            path,
            maxBytes=LOG_MAX_BYTES,
            backupCount=LOG_BACKUP_COUNT,
            encoding="utf-8",
        )
    except OSError as e:
        # A read-only or missing path must not stop a server from running.
        print(f"File logging disabled ({role_dir}): {e}", file=sys.stderr)
        return None
    handler.setFormatter(logging.Formatter(DEFAULT_LOG_FORMAT))
    _prune_old_logs(role_dir, keep=path)
    _link_latest(role_dir, path)
    return handler


def get_log_file() -> Optional[str]:
    """Path of this process's log file (None when file logging is off)."""
    if isinstance(_file_handler, logging.FileHandler):
        return _file_handler.baseFilename
    return None


def get_recent_logs(lines: Optional[int] = 200) -> List[str]:
    """Return the most recent formatted log lines (empty before
    :func:`configure_logging` has run)."""
    if _ring_buffer is None:
        return []
    return _ring_buffer.tail(lines)


def get_log_level(env_var: str = "RB_LOG_LEVEL", default: str = "INFO") -> int:
    value = os.environ.get(env_var, default).strip().upper()
    if value.isdigit():
        return int(value)

    level = logging.getLevelName(value)
    if isinstance(level, int):
        return level

    print(
        f"Invalid {env_var}={value!r}; using {default}",
        file=sys.stderr,
    )
    return logging.getLevelName(default)


def configure_logging(
    *,
    force: bool = True,
    stream=None,
    log_dir: Union[str, os.PathLike, None] = None,
    role: Optional[str] = None,
) -> None:
    """Configure stdout, in-memory, and on-disk logging.

    Every entry point (schedulers, servers, workers) calls this, so all
    of them log to ``<repo>/logs/<role>/`` as a side effect — stdout
    alone only survives as long as the tmux pane, which is not enough
    to diagnose a crash after the fact.

    Args:
        force: Reset existing root handlers (``logging.basicConfig``).
        stream: Console stream (default stdout).
        log_dir: Base log directory (tests point it at a tmp dir).
        role: Subdirectory name.  Defaults to the entry script's name.
    """
    root_level = get_log_level(env_var="RB_ROOT_LOG_LEVEL", default="INFO")
    project_level = get_log_level(env_var="RB_LOG_LEVEL", default=logging.getLevelName(root_level))

    logging.basicConfig(
        level=root_level,
        force=force,
        stream=stream,
        format=DEFAULT_LOG_FORMAT,
    )

    for logger_name in PROJECT_LOGGERS:
        logging.getLogger(logger_name).setLevel(project_level)

    global _ring_buffer, _file_handler
    if _ring_buffer is None:
        _ring_buffer = RingBufferHandler()
    root = logging.getLogger()
    if _ring_buffer not in root.handlers:
        root.addHandler(_ring_buffer)

    # basicConfig(force=True) drops previous handlers, so re-attach the
    # existing file handler instead of opening a second file per call.
    if _file_handler is None:
        base_dir = Path(log_dir) if log_dir is not None else _default_log_dir()
        if base_dir is not None:
            _file_handler = _create_file_handler(base_dir, role or _default_role())
            if _file_handler is not None:
                root.addHandler(_file_handler)
                # First line of every run: where to look afterwards.
                logging.getLogger(__name__).info("Logging to %s", get_log_file())
    if _file_handler is not None and _file_handler not in root.handlers:
        root.addHandler(_file_handler)
