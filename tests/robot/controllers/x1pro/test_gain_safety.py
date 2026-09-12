import queue
import threading
import time

import numpy as np
import pytest

from robot_bridge.robot.controllers.x1pro.buffers import TimestampedBuffer
from robot_bridge.robot.controllers.x1pro.controller import X1ProController
from robot_bridge.robot.controllers.x1pro.gains import ControllerGainFault


class FakeSource:
    def __init__(self, source="idle"):
        self.source = source

    def current(self):
        return self.source


class FakeManager:
    def __init__(self):
        self.fault = None
        self._last_status = None
        self.calls = []

    def status(self):
        return {"controller_state": "active", "fault": self.fault}

    def adjust(self, gain, delta):
        self.calls.append((gain, delta))
        return {"controller_state": "active", "fault": None}

    def reset(self):
        self.calls.append(("reset",))
        return {"controller_state": "active", "fault": None}


def bare_controller(source="idle"):
    controller = object.__new__(X1ProController)
    controller._controller_gain_lock = threading.Lock()
    controller._back_lock = threading.RLock()
    controller._back_state = {"phase": "idle", "operation_id": None}
    controller._back_results = {}
    controller._back_status_queue = queue.Queue()
    controller._exec_proc = type("Worker", (), {"is_alive": lambda self: True})()
    controller._controller_gain_busy = False
    controller._controller_gain_fail_closed = False
    controller._controller_gain_udp_drop_logged = False
    controller._controller_gain_manager = FakeManager()
    controller._source_pub = FakeSource(source)
    controller._action_queue = TimestampedBuffer(20)
    controller._action_exec_queue = queue.Queue()
    controller._delay_estimator = type("Delay", (), {"convert": lambda self, a, b: b})()
    controller._dt = 0.01
    controller._stop_event = threading.Event()
    return controller


def test_robot_gain_change_requires_idle_source_and_empty_queue():
    controller = bare_controller()
    result = controller.adjust_controller_gains("kp", 1)
    assert result["controller_state"] == "active"
    assert controller._controller_gain_manager.calls == [("kp", 1)]

    controller = bare_controller("teleop")
    with pytest.raises(RuntimeError, match="action source is idle"):
        controller.adjust_controller_gains("kp", 1)

    controller = bare_controller()
    controller._action_queue.insert(time.time() + 2, np.zeros(14))
    with pytest.raises(RuntimeError, match="queue is empty"):
        controller.reset_controller_gains()


def test_tcp_and_udp_actions_are_blocked_during_reload():
    controller = bare_controller()
    assert controller._controller_gain_lock.acquire(blocking=False)
    try:
        with pytest.raises(RuntimeError, match="reconfiguration"):
            controller.execute({"arms": np.zeros((1, 14), dtype=np.float32)})
        with pytest.raises(RuntimeError, match="reconfiguration"):
            controller.set_robot_pose(0.5, 0.0, 0.0)
        assert controller.push_action(time.time(), np.zeros(14)) is False
        assert controller._action_queue.latest() is None
    finally:
        controller._controller_gain_lock.release()


def test_rollback_fault_keeps_all_future_actions_locked():
    controller = bare_controller()

    def fail(gain, delta):
        controller._controller_gain_manager.fault = "rollback failed"
        raise ControllerGainFault("rollback failed")

    controller._controller_gain_manager.adjust = fail
    with pytest.raises(ControllerGainFault):
        controller.adjust_controller_gains("kp", 1)

    assert controller._controller_gain_fail_closed is True
    with pytest.raises(RuntimeError, match="actions are locked"):
        controller.execute({"arms": np.zeros((1, 14), dtype=np.float32)})
    with pytest.raises(RuntimeError, match="actions are locked"):
        controller.set_robot_pose(0.5, 0.0, 0.0)
    assert controller.push_action(time.time(), np.zeros(14)) is False
