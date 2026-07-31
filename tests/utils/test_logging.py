"""File logging: every entry point leaves a readable log on disk."""

import logging
import os
import time

import pytest

from robot_bridge.utils import logging as rb_logging
from robot_bridge.utils.logging import configure_logging, get_log_file


@pytest.fixture(autouse=True)
def _fresh_logging():
    """Each test starts from an unconfigured logging module."""
    original = rb_logging._file_handler
    rb_logging._file_handler = None
    yield
    handler = rb_logging._file_handler
    if handler is not None:
        logging.getLogger().removeHandler(handler)
        handler.close()
    rb_logging._file_handler = original


def test_writes_log_file(tmp_path):
    configure_logging(log_dir=tmp_path, role="scheduler")
    logging.getLogger("robot_bridge.test").info("hello disk")

    path = get_log_file()
    assert path is not None
    assert os.path.dirname(path) == str(tmp_path / "scheduler")
    assert "hello disk" in open(path, encoding="utf-8").read()


def test_latest_symlink_points_at_current_run(tmp_path):
    configure_logging(log_dir=tmp_path, role="robot_server")
    latest = tmp_path / "robot_server" / "latest.log"
    assert latest.is_symlink()
    assert os.path.realpath(latest) == get_log_file()


def test_second_call_reuses_the_same_file(tmp_path):
    configure_logging(log_dir=tmp_path, role="scheduler")
    first = get_log_file()
    # basicConfig(force=True) drops handlers; the file must survive.
    configure_logging(log_dir=tmp_path, role="scheduler")
    assert get_log_file() == first
    files = [p for p in (tmp_path / "scheduler").glob("*.log") if not p.is_symlink()]
    assert len(files) == 1

    logging.getLogger("robot_bridge.test").info("after reconfigure")
    assert "after reconfigure" in open(first, encoding="utf-8").read()


def test_default_dir_is_repo_logs(monkeypatch):
    monkeypatch.delenv("PYTEST_VERSION", raising=False)
    assert rb_logging._default_log_dir() == rb_logging.DEFAULT_LOG_DIR
    assert rb_logging.DEFAULT_LOG_DIR.name == "logs"
    assert (rb_logging.DEFAULT_LOG_DIR.parent / "robot_bridge").is_dir()


def test_tests_never_write_to_the_repo():
    """Under pytest the default location is off — including for the
    servers tests spawn as subprocesses, which inherit PYTEST_VERSION."""
    configure_logging()
    assert get_log_file() is None


def test_old_logs_are_pruned(tmp_path):
    role_dir = tmp_path / "scheduler"
    role_dir.mkdir(parents=True)
    stale = role_dir / "20260101-000000-1234.log"
    fresh = role_dir / "20260729-000000-1234.log"
    for path in (stale, fresh):
        path.write_text("x")
    old = time.time() - (rb_logging.LOG_RETENTION_DAYS + 1) * 86400
    os.utime(stale, (old, old))

    configure_logging(log_dir=tmp_path, role="scheduler")

    assert not stale.exists()
    assert fresh.exists()


def test_unwritable_dir_does_not_raise(tmp_path):
    blocker = tmp_path / "logs"
    blocker.write_text("not a directory")
    configure_logging(log_dir=blocker, role="scheduler")
    assert get_log_file() is None
    logging.getLogger("robot_bridge.test").info("still logging to stdout")


def test_worker_processes_get_their_own_role(monkeypatch):
    import multiprocessing

    monkeypatch.setattr(rb_logging.sys, "argv", ["scripts/run_robot_server.py"])
    assert rb_logging._default_role() == "robot_server"

    class _Proc:
        name = "stream_worker"

    monkeypatch.setattr(multiprocessing, "current_process", lambda: _Proc())
    assert rb_logging._default_role() == "robot_server-stream_worker"
