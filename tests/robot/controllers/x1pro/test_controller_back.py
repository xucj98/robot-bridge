import time

import numpy as np
import pytest
from test_gain_safety import bare_controller


def test_back_rpc_forwards_policy_frequency_to_execution_worker():
    controller = bare_controller()
    result = controller.handle_back({"cmd": "back", "operation_id": "policy-step", "policy_hz": 30})
    assert result["back"]["phase"] == "queued"
    assert controller._action_exec_queue.get_nowait()[1] is None
    assert controller._action_exec_queue.get_nowait() == {
        "cmd": "back", "operation_id": "policy-step", "policy_hz": 30}


def test_back_is_async_locks_normal_actions_and_replaces_policy_context():
    controller = bare_controller()
    controller._action_queue.insert(time.time() + 5, np.ones(14))
    assert controller.back("one")["phase"] == "queued"
    assert controller._action_exec_queue.get_nowait()[1] is None
    assert controller._action_exec_queue.get_nowait() == {"cmd": "back", "operation_id": "one"}
    assert not controller.is_idle()
    assert not controller.push_action(time.time(), np.zeros(14))
    with pytest.raises(RuntimeError, match="back"):
        controller.execute({"arms": np.zeros((2, 14))})
    with pytest.raises(RuntimeError, match="back"):
        controller.homing()
    assert controller.back("one")["phase"] == "queued"
    assert controller._action_exec_queue.empty()
    target = np.arange(14, dtype=np.float32)
    controller._back_status_queue.put({"phase": "completed", "operation_id": "one", "target": target.tolist()})
    assert controller.is_idle()
    np.testing.assert_equal(controller._action_queue.latest()[1], target)
    controller.execute({"arms": np.zeros((2, 14))})
    assert controller._action_exec_queue.qsize() == 2


def test_clear_during_back_is_delivered_even_while_controller_is_busy():
    controller = bare_controller()
    controller.back("one")
    controller._back_status_queue.put({"phase": "running", "operation_id": "one"})
    assert controller._controller_gain_lock.acquire(blocking=False)
    try:
        controller.clear_actions()
        assert controller.back_status()["phase"] == "running"
        commands = [controller._action_exec_queue.get_nowait() for _ in range(3)]
        assert commands[-1][1] is None
    finally:
        controller._controller_gain_lock.release()
    controller._back_status_queue.put({"phase": "cancelled", "operation_id": "one"})
    assert controller.back_status()["phase"] == "cancelled"


def test_dead_worker_and_stale_feedback_never_report_success():
    controller = bare_controller()
    controller.back("one")
    controller._back_status_queue.put({"phase": "completed", "operation_id": "old", "target": [0] * 14})
    assert controller.back_status()["phase"] == "queued"
    controller._exec_proc.is_alive = lambda: False
    assert controller.back_status()["phase"] == "failed"


def test_repeating_old_operation_during_new_back_cannot_enqueue_motion():
    controller = bare_controller()
    controller.back("one")
    controller._back_status_queue.put({"phase": "failed", "operation_id": "one", "error": "no history"})
    controller.back("two")
    before = controller._action_exec_queue.qsize()
    assert controller.back("one")["phase"] == "failed"
    assert controller._action_exec_queue.qsize() == before
    assert controller.back_status()["operation_id"] == "two"
