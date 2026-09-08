"""Bounded model warmup reuses transport retries and preserves RPC timeouts."""
import os
import shlex
import sys
from types import SimpleNamespace

import pytest
import websockets.sync.client

from robot_bridge.benchmark.runner import BenchmarkRunner, EpisodeFailure, _Supervisor
from robot_bridge.transport import WebSocketClient
from robot_bridge.transport.codec import packb


def test_slow_ready_has_separate_budget_and_checks_each_retry(monkeypatch):
    now, checks, receives = [0.0], [], []
    monkeypatch.setattr("robot_bridge.transport.websocket.time.monotonic", lambda: now[0])
    monkeypatch.setattr("robot_bridge.transport.websocket.time.sleep", lambda seconds: now.__setitem__(0, now[0] + seconds))
    def connect(*args, **kwargs):
        if now[0] < 40:
            raise ConnectionRefusedError("model loading")
        return SimpleNamespace(send=lambda _: None, recv=lambda timeout: receives.append(timeout) or packb({"status": "ok"}))
    monkeypatch.setattr(websockets.sync.client, "connect", connect)
    client = WebSocketClient(timeout=30, connect_timeout=60, check_connect=lambda: checks.append(now[0]))
    assert client.call({"cmd": "get_metadata"}) == {"status": "ok"}
    assert now[0] == 40 and len(checks) == 41 and receives == [30]
    now[0] = 0
    with pytest.raises(ConnectionRefusedError):
        WebSocketClient(timeout=30, connect_timeout=5)
    assert now[0] <= 5


def test_owned_service_exit_aborts_before_connection(tmp_path, monkeypatch):
    events = []
    supervisor = _Supervisor(
        tmp_path, os.environ, events.append, lambda _: None,
        lambda role, ordinal: tmp_path / f"{ordinal}-{role}.log",
    )
    child = supervisor.start("policy", shlex.join([sys.executable, "-c", "raise SystemExit(7)"]), {})
    child.process.wait(timeout=3)
    monkeypatch.setattr(websockets.sync.client, "connect", lambda *a, **k: pytest.fail("must detect child exit first"))
    runner = object.__new__(BenchmarkRunner)
    runner.supervisor, runner.startup_timeout, runner.robot_client_factory = supervisor, 600, WebSocketClient
    try:
        with pytest.raises(EpisodeFailure, match="policy exited during startup: returncode=7"):
            runner._connect_service("policy", "ws://127.0.0.1:1")
        assert events[-1]["returncode"] == 7
    finally:
        supervisor.close()
