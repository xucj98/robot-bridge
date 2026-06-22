"""Base class for robot controllers.

A controller encapsulates the robot-specific logic for collecting
observations and executing actions.  Different robots (x2robot, mock,
dataset replay) implement this interface.

The server (``robot_bridge.robot.server``) is generic and works with
any controller that implements ``RobotControllerBase``.
"""


from typing import Any, Dict

import numpy as np


class RobotControllerBase:
    """Interface that all robot controllers must implement.

    Observation format (returned by ``get_obs``)::

        {
            "images": {
                "face_view":        np.ndarray,  # (H, W, 3) uint8, RGB
                "left_wrist_view":  np.ndarray,  # (H, W, 3) uint8, RGB
                "right_wrist_view": np.ndarray,  # (H, W, 3) uint8, RGB
            },
            "slave_state": np.ndarray,  # (14,) float32
            "grippers":    np.ndarray,  # (2,) float32
        }

    ``slave_state`` 14-dim layout::

        [0:7]   left arm  [x, y, z, roll, pitch, yaw, gripper]
        [7:14]  right arm [x, y, z, roll, pitch, yaw, gripper]

    Action format (argument to ``execute_one_step``)::

        left_action:  np.ndarray (7,) — [x, y, z, roll, pitch, yaw, gripper]
        right_action: np.ndarray (7,) — same layout

    These are absolute end-effector poses.  Gripper range depends on
    the robot (e.g. 0.0 ~ 4.5 for X1 Pro).
    """

    def get_obs(self) -> Dict[str, Any]:
        raise NotImplementedError

    def execute_one_step(self, left_action: np.ndarray, right_action: np.ndarray):
        raise NotImplementedError

    def homing(self):
        raise NotImplementedError
