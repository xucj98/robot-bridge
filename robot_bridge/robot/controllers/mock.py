"""Mock robot controller for local testing without a physical robot."""


import logging
import threading
from typing import Any, Dict

import numpy as np

from robot_bridge.robot.controllers.base import RobotControllerBase

logger = logging.getLogger(__name__)


class MockRobotController(RobotControllerBase):
    """Simulates the robot interface for local development.

    Maintains an in-memory state that gets updated by ``execute_one_step``
    and returned by ``get_obs``.  Images are all zeros.

    Config params: none.
    """

    def __init__(self, config: Dict[str, Any] = None):
        self._state = np.zeros(14, dtype=np.float32)
        self._lock = threading.Lock()
        self._step_count = 0
        logger.info("MockRobotController initialised (no physical robot)")

    def get_obs(self) -> Dict[str, Any]:
        with self._lock:
            state = self._state.copy()

        h, w = 224, 224
        return {
            "images": {
                "face_view": np.zeros((h, w, 3), dtype=np.uint8),
                "left_wrist_view": np.zeros((h, w, 3), dtype=np.uint8),
                "right_wrist_view": np.zeros((h, w, 3), dtype=np.uint8),
            },
            "slave_state": state,
            "grippers": np.array([state[6], state[13]], dtype=np.float32),
        }

    def execute_one_step(self, left_action: np.ndarray, right_action: np.ndarray):
        with self._lock:
            self._state[:7] = left_action
            self._state[7:14] = right_action
            self._step_count += 1

    def homing(self):
        pass
