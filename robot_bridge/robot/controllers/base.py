"""Base class for robot controllers.

A controller encapsulates the robot-specific logic for collecting
observations and executing actions.  Different robots (x2robot, mock,
dataset replay) implement this interface.

The server (``robot_bridge.robot.server``) is generic and works with
any controller that implements ``RobotControllerBase``.

The observation and action formats are not fixed by this interface —
they are a contract between the scheduler and the controller.  See the
mock config for an example.

Example (X1 Pro)::

    Observation::

        {
            "images": {
                "face_view":        np.ndarray,  # (H, W, 3) uint8, RGB
                "left_wrist_view":  np.ndarray,  # (H, W, 3) uint8, RGB
                "right_wrist_view": np.ndarray,  # (H, W, 3) uint8, RGB
            },
            "slave_state": np.ndarray,  # (14,) float32
        }

    Action (single step)::

        {
            "arms": np.ndarray,  # (14,) float32 — [left(7), right(7)]
            # "head": np.ndarray,  # (2,) float32 — [yaw, pitch]  (future)
        }
"""


from typing import Any, Dict

import numpy as np


class RobotControllerBase:
    """Interface that all robot controllers must implement."""

    def get_obs(self) -> Dict[str, Any]:
        raise NotImplementedError

    def execute_one_step(self, action: Dict[str, np.ndarray]):
        """Execute a single action step.

        Args:
            action: dict of named arrays, e.g. {"arms": (14,), "head": (2,)}.
        """
        raise NotImplementedError

    def homing(self):
        raise NotImplementedError
