"""Exercise the production queue/tick loop with a fake clock and SDK only."""

import queue
import sys
import threading
from types import SimpleNamespace

import numpy as np
import pytest

from robot_bridge.robot.controllers.x1pro import exec_worker


@pytest.mark.parametrize("cancel", [False, True])
def test_worker_streams_long_back_and_honors_fifo_cut(monkeypatch, cancel):
    commands, states, stop = queue.Queue(), queue.Queue(), threading.Event()
    clock = SimpleNamespace(now=100.0, began=None, cut=False)
    sent = []
    sdk = SimpleNamespace(
        RobotModeParam=SimpleNamespace, RobotWorkMode=SimpleNamespace(SDK="sdk"),
        ManipulatorControlModeParam=SimpleNamespace,
        ManipulatorControlMode=SimpleNamespace(MANIPULATOR_END_POSE="end_pose"))
    robot = SimpleNamespace(
        get_robot_model=lambda: "mock", system=SimpleNamespace(set_work_mode=lambda value: None),
        robot_control=SimpleNamespace(set_manipulator_control_mode=lambda value: None))
    monkeypatch.setitem(sys.modules, "x2robot", SimpleNamespace(connect=lambda url: robot))
    monkeypatch.setitem(sys.modules, "x2robot.sdk", sdk)
    monkeypatch.setattr(exec_worker, "_setup_logging", lambda: None)
    monkeypatch.setattr(exec_worker, "_do_execute", lambda robot, action: sent.append((clock.now, action.copy())))
    for i in range(200):
        ts = i / 100
        x = ts / 2 if ts <= 1.2 else .6 if ts <= 1.4 else .6 + (ts - 1.4) / 2
        grip = min(4.5, max(0, (ts - .6) * 22.5)) if ts <= 1.2 else max(2, 4.5 - (ts - 1.2) * 12.5)
        a = np.zeros(14, dtype=np.float32)
        a[[0, 1, 7]] = [x, x * x, -x]
        a[[6, 13]] = [grip, 1.25]
        commands.put((100 + i / 100, a))

    def sleep(delay):
        clock.now += max(delay, .001)
        if clock.now >= 102.1 and clock.began is None:
            commands.put((clock.now, None))
            commands.put({"cmd": "back", "operation_id": "one", "policy_hz": 20})
            clock.began = clock.now
        if cancel and clock.now >= 109 and not clock.cut:
            commands.put((clock.now, None))
            clock.cut = True
        if clock.now >= 125:
            stop.set()

    monkeypatch.setattr(exec_worker, "time", SimpleNamespace(time=lambda: clock.now, sleep=sleep))
    exec_worker.exec_worker_main("mock", commands, stop, threading.Event(), 100, states,
                                 {"speed": .1})
    reports = []
    while not states.empty():
        reports.append(states.get_nowait())
    forward = [(ts, a) for ts, a in sent if ts < clock.began]
    reverse = [(ts, a) for ts, a in sent if ts >= clock.began]
    assert reports[0]["phase"] == "running" and reports[0]["duration_s"] > 3
    assert len(reverse) > 10 and np.all(np.diff([a[0] for _, a in reverse]) <= 1e-6)
    assert reports[0]["gripper_policy"] == "replay_history"
    assert reports[0]["step_hz"] == 20 and reports[0]["pre_event_steps"] == 10
    target_ts = reports[0]["target_ts"]
    assert target_ts == pytest.approx(100.1, abs=.011)
    np.testing.assert_allclose(reverse[0][1][[6, 13]], [2, 1.25])
    # Every reverse tick must follow the successfully dispatched forward
    # targets, with arm/gripper synchronization intact even during release.
    forward_ts, forward_actions = np.array([t for t, _ in forward]), np.stack([a for _, a in forward])
    for ts, action in reverse:
        original_ts = max(target_ts, forward_ts[-1] - (ts - clock.began) * .1)
        expected = [np.interp(original_ts, forward_ts, forward_actions[:, col]) for col in range(14)]
        np.testing.assert_allclose(action, expected, atol=2e-6)
    if cancel:
        assert reports[-1]["phase"] == "cancelled"
        assert reverse[-1][0] < 109.02
        assert 2 < reverse[-1][1][6] < 4.5  # Interrupted during release.
    else:
        assert reports[-1]["phase"] == "completed"
        assert reverse[-1][1][0] == pytest.approx(.05, abs=.006)
        np.testing.assert_allclose(reverse[-1][1][[6, 13]], [0, 1.25])
        assert max(a[6] for _, a in reverse) == 4.5
