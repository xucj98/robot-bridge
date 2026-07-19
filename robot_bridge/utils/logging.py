import logging
import os
import sys
from collections import deque
from typing import List, Optional


DEFAULT_LOG_FORMAT = "%(asctime)s [%(name)s] %(levelname)s: %(message)s"
PROJECT_LOGGERS = ("robot_bridge", "__main__")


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


def configure_logging(*, force: bool = True, stream=None) -> None:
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

    global _ring_buffer
    if _ring_buffer is None:
        _ring_buffer = RingBufferHandler()
    root = logging.getLogger()
    if _ring_buffer not in root.handlers:
        root.addHandler(_ring_buffer)
