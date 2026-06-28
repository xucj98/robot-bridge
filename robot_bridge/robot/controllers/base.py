"""Base class for robot controllers.

A controller encapsulates the robot-specific logic for collecting
observations and executing actions.  Different robots (x2robot, mock,
dataset replay) implement this interface.

The server (``robot_bridge.robot.server``) is generic and works with
any controller that implements ``RobotControllerBase``.

The observation and action formats are not fixed by this interface —
they are a contract between the scheduler and the controller.

Observation (timestamped query)::

    controller.get_obs(
        slave_state_ts=[-0.1, -0.08, -0.06, -0.04, -0.02, 0.0],
        master_state_ts=[0.0, 0.05, 0.1, 0.15, 0.2],
        image_ts=[0.0],
        wait_condition={"action_queue_remaining": 0},
    )

    Returns::

        {
            "slave_state": np.ndarray,       # only if slave_state_ts was given
            "master_state": np.ndarray,      # only if master_state_ts was given
            "images": {                       # only if image_ts was given
                "face_view": np.ndarray,       # (len(image_ts), H, W, 3) uint8
                "left_wrist_view": np.ndarray,
                "right_wrist_view": np.ndarray,
            },
        }

    Each ``*_ts`` parameter is optional.  If omitted, the corresponding
    field is not included in the response.  This avoids unnecessary
    data transfer (e.g. omitting ``image_ts`` saves ~0.2s/iter of
    network overhead).

    If *wait_condition* is given, the call blocks until the condition
    is satisfied before querying and returning observations.  Currently
    supported conditions:

        ``{"action_queue_remaining": N}`` — wait until the number of
        actions remaining in the execution queue (with ts > now) is ≤ N.

    This lets the scheduler issue a single atomic request that both
    waits for the right execution moment and returns the observation,
    avoiding the timing jitter of separate polling + get_obs calls.

Action (sequence with timestamps)::

    controller.execute({
        "arms": np.ndarray,  # (N, 14) float32 — [left(7), right(7)]
    })

    The controller assigns timestamps to each action step (starting
    from the current time, spaced by 1/control_hz) and pushes them
    into an internal queue.  A background execution thread consumes
    the queue, executing each action at its scheduled time.
"""


from typing import Any, Dict, List, Optional

import numpy as np


class RobotControllerBase:
    """Interface that all robot controllers must implement.

    Args:
        config: controller-specific params dict.  ``control_hz`` is
            read from it if present, otherwise the class attribute
            default is used.

    Attributes:
        control_hz: Execution frequency of the action execution thread.
            Real robots use the physical control rate (e.g. 200 Hz).
            Offline controllers may set a very high value to
            avoid artificial delays.
    """

    control_hz: float = 100.0

    def __init__(self, config: Dict[str, Any] = None):
        config = config or {}
        if "control_hz" in config:
            self.control_hz = config["control_hz"]

    def get_obs(
        self,
        slave_state_ts: Optional[List[float]] = None,
        master_state_ts: Optional[List[float]] = None,
        image_ts: Optional[List[float]] = None,
        wait_condition: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Query observations by timestamp.

        Args:
            slave_state_ts: offsets relative to latest state timestamp.
                If None, slave_state is not included in the response.
            master_state_ts: offsets relative to latest state timestamp.
                Can include positive offsets (future actions).
                If None, master_state is not included in the response.
            image_ts: offsets relative to latest state timestamp.
                If None, images are not included in the response.
            wait_condition: if given, block until the condition is
                satisfied before querying.  See module docstring for
                supported conditions.  If None, returns immediately.

        Returns:
            Observation dict — only contains fields for which the
            corresponding ``*_ts`` parameter was provided.
        """
        raise NotImplementedError

    def execute(self, actions: Dict[str, np.ndarray]):
        """Push an action sequence into the internal execution queue.

        The controller assigns timestamps to each step (starting from
        now, spaced by 1/control_hz) and appends them to a deque.
        A background thread executes actions at their scheduled times.

        Args:
            actions: dict of named arrays, each with shape (N, ...).
                e.g. {"arms": (N, 14)}.
        """
        raise NotImplementedError

    def is_idle(self) -> bool:
        """Return True if all queued actions have been executed."""
        raise NotImplementedError

    def homing(self):
        raise NotImplementedError
