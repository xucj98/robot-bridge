import threading

import pytest

from robot_bridge.scheduler.base import SchedulerBase
from robot_bridge.scheduler.openpi_takeover import OpenPiTakeoverScheduler

GAIN_STATUS = {
    "controller": "dual_arm_cartesian_controller",
    "percent": {"kp": 95, "kd": 100},
    "current": {"kp": [1.0] * 12, "kd": [1.0] * 12},
    "custom": {"kp": False, "kd": False},
    "range_percent": [50, 120],
    "steps_percent": [1, 5, 10],
    "controller_state": "active",
    "fault": None,
}


class FakeRobotClient:
    def __init__(self, idle=True, gain_fault=None):
        self.idle = idle
        self.gain_fault = gain_fault
        self.calls = []

    def call(self, request):
        self.calls.append(request)
        if request["cmd"] == "clear_actions":
            return {"status": "ok", "dropped": 0}
        if request["cmd"] == "is_idle":
            return {"status": "ok", "idle": self.idle}
        if request["cmd"] in {
            "get_controller_gains", "adjust_controller_gains", "reset_controller_gains"
        }:
            if self.gain_fault:
                gains = {**GAIN_STATUS, "controller_state": "fault", "fault": self.gain_fault}
                return {"status": "error", "message": self.gain_fault, "gains": gains}
            return {"status": "ok", "gains": dict(GAIN_STATUS)}
        raise AssertionError(request)


def make_scheduler(status, *, idle=True):
    scheduler = object.__new__(SchedulerBase)
    scheduler._robot_capabilities = {"controller_gains": True}
    scheduler._robot_client = FakeRobotClient(idle=idle)
    scheduler._controller_gain_lock = threading.Lock()
    scheduler._controller_gain_busy = False
    scheduler._controller_gain_last = None
    scheduler.get_status = lambda: dict(status)
    return scheduler


def test_gain_change_requires_stable_idle_and_empty_queue():
    scheduler = make_scheduler({"modes": ["idle", "autonomous"],
                                "mode": "idle", "pending_mode": None})
    response = scheduler._adjust_controller_gains({"gain": "kp", "delta_percent": 5})
    assert response["gains"]["percent"]["kp"] == 95
    assert [call["cmd"] for call in scheduler._robot_client.calls] == [
        "clear_actions", "is_idle", "adjust_controller_gains",
    ]

    for status in (
        {"modes": ["idle", "autonomous"], "mode": "autonomous", "pending_mode": None},
        {"modes": ["idle", "autonomous"], "mode": "idle", "pending_mode": "autonomous"},
        {"single_step": True},
    ):
        scheduler = make_scheduler(status)
        with pytest.raises(RuntimeError):
            scheduler._reset_controller_gains()
        assert scheduler._robot_client.calls == []

    scheduler = make_scheduler({"modes": ["idle"], "mode": "idle", "pending_mode": None},
                               idle=False)
    with pytest.raises(RuntimeError, match="队列"):
        scheduler._reset_controller_gains()


def test_gain_actions_are_advertised_from_capability():
    scheduler = make_scheduler({"modes": ["idle"], "mode": "idle", "pending_mode": None})
    actions = scheduler.control_actions()
    assert {
        "get_controller_gains", "adjust_controller_gains", "reset_controller_gains"
    }.issubset(actions)


def test_mode_switch_is_ignored_while_reload_is_busy():
    scheduler = object.__new__(OpenPiTakeoverScheduler)
    scheduler._back_state = {"phase": "idle", "operation_id": None}
    scheduler._controller_gain_busy = True
    scheduler._mode = "idle"
    scheduler._pending_mode = None
    scheduler._step_event = threading.Event()

    scheduler._set_pending("teleop")
    assert scheduler._pending_mode is None
    scheduler._set_pending("idle")
    assert scheduler._pending_mode is None


def test_rollback_fault_is_cached_for_ui_and_mode_lock():
    scheduler = make_scheduler({"modes": ["idle"], "mode": "idle", "pending_mode": None})
    scheduler._robot_client.gain_fault = "rollback failed"

    with pytest.raises(RuntimeError, match="rollback failed"):
        scheduler._reset_controller_gains()

    assert scheduler._controller_gain_fault == "rollback failed"
    assert scheduler._controller_gain_last["controller_state"] == "fault"
