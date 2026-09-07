"""Reset gets one bounded receive window; unknown acceptance is never retried."""
import json
import threading
from types import SimpleNamespace

import pytest
from test_runner import _git_root, _prepared_manifest, _Robot, _runner

from robot_bridge.benchmark.runner import EpisodeFailure
from robot_bridge.transport import WebSocketClient
from robot_bridge.transport.codec import packb


@pytest.mark.parametrize("budget,child_failure", [(60, False), (5, False), (60, True)])
def test_slow_reset_sends_once_with_bounded_child_checks(monkeypatch, budget, child_failure):
    now, sent = [0.0], []
    monkeypatch.setattr("robot_bridge.transport.websocket.time.monotonic", lambda: now[0])
    def receive(timeout):
        now[0] += timeout
        if now[0] < 40:
            raise TimeoutError()
        return packb({"status": "ok", "accepted": True})
    def check():
        if child_failure and now[0] >= 2:
            raise EpisodeFailure("service_reset_exit", "robot exited during reset")
    client = object.__new__(WebSocketClient)
    client._lock, client._timeout = threading.Lock(), 30
    client._ws = SimpleNamespace(send=sent.append, recv=receive)
    if child_failure:
        with pytest.raises(EpisodeFailure, match="robot exited"):
            client.call({"cmd": "reset"}, timeout=budget, check_wait=check)
        assert now[0] == 2
    elif budget < 40:
        with pytest.raises(TimeoutError, match="RPC timed out"):
            client.call({"cmd": "reset"}, timeout=budget, check_wait=check)
        assert now[0] == budget
    else:
        assert client.call({"cmd": "reset"}, timeout=budget, check_wait=check)["accepted"]
    assert len(sent) == 1 and client._timeout == 30


def test_reset_timeout_retains_unknown_acceptance_and_stops(tmp_path):
    class Robot(_Robot):
        attempts = 0
        def call(self, request, **kwargs):
            if request["cmd"] == "reset":
                self.attempts += 1
                assert kwargs["timeout"] == 660
                raise TimeoutError("sim init exceeded budget")
            return super().call(request, **kwargs)
    manifest, root, _ = _prepared_manifest(tmp_path)
    robot = Robot()
    with pytest.raises(EpisodeFailure, match="sim init exceeded"):
        _runner(tmp_path, manifest, root, robot, mode="smoke", reset_timeout=660, bridge_root=_git_root(tmp_path / "bridge")).run()
    run = tmp_path / "eval_result/run/fake-run"
    preflight = json.loads((run / "seed_preflight.jsonl").read_text())
    assert robot.attempts == 1 and preflight["accepted"] is None
    assert json.loads((run / "diagnostics_summary.json").read_text())["benchmark"]["status"] == "failed"
