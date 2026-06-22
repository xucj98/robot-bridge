"""Mock robot controller for local testing without a physical robot.

Validates received actions against a schema and generates observations
matching a schema, both defined in config.

The action schema is a dict of named array schemas.  Each value in the
action dict is validated against the corresponding entry.

Config example::

    controller: mock
    params:
      obs:
        images:
          face_view:
            __type__: np.ndarray
            shape: [224, 224, 3]
            dtype: uint8
        slave_state:
          __type__: np.ndarray
          shape: [14]
          dtype: float32
      action:
        arms:
          __type__: np.ndarray
          shape: [14]
          dtype: float32
"""

import logging
from typing import Any, Dict

import numpy as np

from robot_bridge.robot.controllers.base import RobotControllerBase
from robot_bridge.schema import check_dict, generate_dict

logger = logging.getLogger(__name__)


class MockRobotController(RobotControllerBase):
    """Validates actions and generates observations based on config schema.

    Config params:
        obs: schema dict defining output observation format.
        action: schema dict defining expected action format for execute_one_step.
                Each key is a named action group (e.g. "arms", "head").
    """

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(config)
        config = config or {}
        self._obs_schema = config.get("obs", {})
        self._action_schema = config.get("action", {
            "arms": {"__type__": "np.ndarray", "shape": [14], "dtype": "float32"},
        })
        logger.info("MockRobotController initialised (obs_keys=%s)", list(self._obs_schema.keys()))

    def get_obs(self) -> Dict[str, Any]:
        return generate_dict(self._obs_schema)

    def execute_one_step(self, action: Dict[str, np.ndarray]):
        check_dict(action, self._action_schema, "action")

    def homing(self):
        pass
