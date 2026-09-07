"""Live/offline feedback waits for execute acceptance, including retries."""

from unittest.mock import Mock

import numpy as np
import pytest

from robot_bridge.scheduler.openpi import OpenPiScheduler
from robot_bridge.scheduler.openpi_offline import OpenPiOfflineScheduler
from tests.scheduler.test_openpi import FakeFullStateMemoryBackend, FakeSerialMemoryBackend


@pytest.mark.parametrize("scheduler_class", [OpenPiScheduler, OpenPiOfflineScheduler])
@pytest.mark.parametrize("dense", [True, False])
def test_feedback_execute_boundary(monkeypatch, scheduler_class, dense):
    backend = FakeFullStateMemoryBackend() if dense else FakeSerialMemoryBackend()
    metadata = backend.get_metadata()
    # Include phase with dense memory to check both feedback branches together.
    if dense:
        metadata["key_state"] = {"phase_dim_index": 31, "base_sm2sm_dim": 28}
    client = Mock()
    client.call.return_value = {"status": "ok", "metadata": metadata}
    monkeypatch.setattr("robot_bridge.scheduler.base.WebSocketClient", lambda **kwargs: client)
    scheduler = scheduler_class(
        policy_url="ws://policy", robot_url="ws://robot", latency_step=1,
        move_steps=2, debug_iterations=1,
    )
    scheduler._policy_reset_pending = False
    scheduler.build_obs_request()  # initialise live iteration timing
    scheduler._iter_context_epoch = getattr(scheduler, "_context_epoch", 0)
    field = "_dense_memory" if dense else "_memory_ids"
    previous = getattr(scheduler, field).copy()
    actions = np.zeros((4, 32), dtype=np.float32)
    actions[:, 14:28] = np.arange(4, dtype=np.float32)[:, None]
    actions[0, 28:31] = [0.25, 0.5, 0.75]
    actions[:, 31] = 7.0
    result = {"actions": actions, "key_state_prediction": np.asarray([2], dtype=np.int32)}
    observation = {"slave_state": np.zeros((1, 14), dtype=np.float32)}
    scheduler.build_obs_request = Mock(return_value={"cmd": "get_obs"})
    scheduler.build_policy_obs = Mock(return_value={})
    if scheduler_class is OpenPiScheduler:
        scheduler._wire_action_dim = 32
    accepted = False
    requests = []

    def robot_call(request):
        if request["cmd"] == "get_obs":
            return {"status": "ok", "obs": observation}
        requests.append(request)
        np.testing.assert_array_equal(getattr(scheduler, field), previous)
        assert scheduler._auto_starting  # build must not consume the boundary
        if scheduler_class is OpenPiScheduler and dense:
            assert scheduler._phase == 0.0
        return {"status": "ok" if accepted else "error"}

    scheduler._robot_client = Mock(call=robot_call)
    scheduler._policy_client = Mock(call=lambda request: {"status": "ok", **result})
    assert scheduler.run_iteration() == "retry"
    np.testing.assert_array_equal(getattr(scheduler, field), previous)
    assert scheduler._auto_starting
    accepted = True
    assert scheduler.run_iteration() == "ok"
    expected = actions[0, 28:31] if dense else result["key_state_prediction"]
    np.testing.assert_array_equal(getattr(scheduler, field), expected)
    assert not scheduler._auto_starting
    if scheduler_class is OpenPiScheduler and dense:
        assert scheduler._phase == 7.0
    for request in requests:
        assert request["blocking"] is False
        if scheduler_class is OpenPiOfflineScheduler:
            np.testing.assert_array_equal(request["actions"]["arms"], actions[1:3, 14:28])
        else:
            np.testing.assert_array_equal(request["actions"]["arms"][-1], actions[1, 14:28])
