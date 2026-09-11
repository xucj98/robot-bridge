"""Regression coverage for the one-time cold-start inference budget."""

from unittest.mock import Mock, call

import pytest

from robot_bridge.scheduler.base import SchedulerBase


def _scheduler(timeout: float) -> SchedulerBase:
    scheduler = object.__new__(SchedulerBase)
    scheduler._policy_first_infer_timeout = timeout
    scheduler._first_policy_infer_pending = True
    scheduler._policy_client = Mock(
        call=Mock(side_effect=[{"status": "ok", "actions": [1]}, {"status": "ok", "actions": [2]}])
    )
    return scheduler


def test_first_infer_uses_configured_budget_then_restores_client_default() -> None:
    scheduler = _scheduler(90.0)

    assert scheduler._call_policy_infer({"state": "first"})["actions"] == [1]
    assert scheduler._call_policy_infer({"state": "next"})["actions"] == [2]

    assert scheduler._policy_client.call.call_args_list == [
        call({"cmd": "infer", "state": "first"}, timeout=90.0),
        call({"cmd": "infer", "state": "next"}),
    ]
    assert not scheduler._first_policy_infer_pending


@pytest.mark.parametrize("value", [0, -1, float("inf"), float("nan"), "not-a-number"])
def test_first_infer_timeout_must_be_positive_and_finite(monkeypatch, value) -> None:
    client = Mock()
    client.call.return_value = {"status": "ok", "metadata": {}}
    monkeypatch.setattr("robot_bridge.scheduler.base.WebSocketClient", lambda **_: client)

    with pytest.raises(ValueError, match="positive finite"):
        SchedulerBase("ws://policy", "ws://robot", policy_first_infer_timeout=value)
