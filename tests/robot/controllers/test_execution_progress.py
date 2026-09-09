"""Execution evidence used by memory-feedback schedulers."""

import numpy as np

from robot_bridge.robot.controllers.execution_progress import ExecutionProgressTracker
from robot_bridge.robot.controllers.mock import MockRobotController


def test_tracker_counts_only_commands_reaching_the_observation_time_base():
    tracker = ExecutionProgressTracker()
    tracker.enqueue([1.0, 2.0, 3.0])

    assert tracker.observe(0.5) == {"completed": 0, "queued": 3}
    assert tracker.observe(2.0) == {"completed": 2, "queued": 1}

    tracker.enqueue([4.0, 5.0])
    assert tracker.drop_after(4.5) == 1
    assert tracker.observe(4.0) == {"completed": 4, "queued": 0}


def test_tracker_clear_pending_preserves_completed_evidence():
    tracker = ExecutionProgressTracker()
    tracker.enqueue([1.0, 2.0])
    assert tracker.observe(1.0) == {"completed": 1, "queued": 1}
    assert tracker.clear_pending() == 1
    assert tracker.observe(10.0) == {"completed": 1, "queued": 0}


def test_mock_exposes_completed_policy_rows():
    controller = MockRobotController({
        "action": {"arms": {"__type__": "np.ndarray", "shape": [None, 14], "dtype": "float32"}},
    })

    assert controller.get_metadata()["capabilities"]["execution_progress"]["unit"] == "policy_rows"
    assert controller.get_obs()["execution_progress"] == {"completed": 0, "queued": 0}

    controller.execute({"arms": np.zeros((3, 14), dtype=np.float32)})

    assert controller.get_obs()["execution_progress"] == {"completed": 3, "queued": 0}
