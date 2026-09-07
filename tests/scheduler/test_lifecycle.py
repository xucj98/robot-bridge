"""Episode ordering, including reset failure before infer/execute."""

from unittest.mock import Mock

import pytest

from robot_bridge.scheduler.base import SchedulerBase


@pytest.mark.parametrize("status", [None, "ep_init", "dataset_done"])
@pytest.mark.parametrize("reset_fails", [False, True])
def test_episode_lifecycle(status, reset_fails):
    events = []
    observation = {"offline_dataset_status": status}

    def robot_call(request):
        events.append(request["cmd"])
        return {"status": "ok", "obs": observation}

    def policy_call(request):
        events.append(request["cmd"])
        failed = reset_fails and request["cmd"] == "reset"
        return {"status": "error" if failed else "ok"}

    scheduler = object.__new__(SchedulerBase)
    scheduler._iteration = 0
    scheduler._policy_reset_pending = status != "ep_init"
    scheduler._robot_client = Mock(call=robot_call)
    scheduler._policy_client = Mock(call=policy_call)
    scheduler.init_state = Mock(side_effect=lambda: events.append("init"))
    scheduler.build_policy_obs = Mock(return_value={})
    scheduler.build_act_request = Mock(return_value={"cmd": "execute"})
    scheduler.after_execute = Mock()

    expected = ["get_obs"]
    if status == "dataset_done":
        outcome = "stop"
    else:
        if status == "ep_init":
            expected.append("init")
        expected.append("reset")
        outcome = "retry" if reset_fails else "ok"
        if not reset_fails:
            expected.extend(["infer", "execute"])
    assert scheduler.run_iteration() == outcome
    assert events == expected
    assert scheduler.build_policy_obs.call_count == int(outcome == "ok")
    assert scheduler.after_execute.call_count == int(outcome == "ok")
    if outcome == "ok":
        scheduler.build_policy_obs.assert_called_once_with(observation)
    if outcome == "retry":
        assert scheduler._policy_reset_pending
        reset_fails = False
        observation = {}  # ordinary observation on the retry
        assert scheduler.run_iteration() == "ok"
        assert events[len(expected):] == ["get_obs", "reset", "infer", "execute"]
        assert not scheduler._policy_reset_pending
