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
          shape: [75, 14]
          dtype: float32
"""

import logging
from typing import Any, Dict, List, Optional

import numpy as np

from robot_bridge.robot.controllers.base import RobotControllerBase
from robot_bridge.schema import check_dict, generate_from_schema

logger = logging.getLogger(__name__)


class MockRobotController(RobotControllerBase):
    """Validates actions and generates observations based on config schema.

    Config params:
        obs: schema dict defining output observation format.
        action: schema dict defining expected action format for execute.
                Each key is a named action group (e.g. "arms", "head").
                Shape ``[null, D]`` allows variable-length sequences.
    """

    def __init__(self, config: Dict[str, Any] = None):
        super().__init__(config)
        config = config or {}
        self._obs_schema = config.get("obs", {})
        self._action_schema = config.get("action", {
            "arms": {"__type__": "np.ndarray", "shape": [75, 14], "dtype": "float32"},
        })
        self._executed_actions: List[Dict[str, np.ndarray]] = []
        self._execution_completed = 0
        logger.info("MockRobotController initialised (obs_keys=%s)", list(self._obs_schema.keys()))

    def get_obs(
        self,
        slave_state_ts: Optional[List[float]] = None,
        master_state_ts: Optional[List[float]] = None,
        image_ts: Optional[List[float]] = None,
        image_format: Optional[Dict[str, Any]] = None,
        wait_condition: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Generate zero-valued observations matching the configured schema.

        Each ``*_ts`` parameter controls the batch dimension N of the
        corresponding output field.  If a parameter is None, that field
        is omitted from the response.

        Args:
            slave_state_ts: if given, returns ``slave_state`` with shape
                ``(len(slave_state_ts), ...)``.
            master_state_ts: if given, returns ``master_state`` with shape
                ``(len(master_state_ts), ...)``.
            image_ts: if given, returns ``images`` dict where each image
                has shape ``(len(image_ts), H, W, 3)``.
            image_format: if given, controls image encoding and resize.
                See RobotControllerBase docstring for supported options.
            wait_condition: ignored (mock has no execution delay).

        Returns:
            Observation dict — only contains fields for which the
            corresponding ``*_ts`` parameter was provided.  Empty dict
            if all are None.
        """
        result: Dict[str, Any] = {
            "execution_progress": {
                "completed": self._execution_completed,
                "queued": 0,
            },
        }

        if slave_state_ts is not None:
            n = len(slave_state_ts)
            schema = self._obs_schema.get("slave_state")
            if schema is not None:
                single = generate_from_schema(schema)
                result["slave_state"] = np.stack([single.copy() for _ in range(n)])

        if master_state_ts is not None:
            n = len(master_state_ts)
            schema = self._obs_schema.get("master_state")
            if schema is not None:
                single = generate_from_schema(schema)
                result["master_state"] = np.stack([single.copy() for _ in range(n)])

        if image_ts is not None:
            n = len(image_ts)
            image_schema = self._obs_schema.get("images", {})
            images: Dict[str, List[np.ndarray]] = {}
            for name, schema in image_schema.items():
                if isinstance(schema, dict) and "__type__" in schema:
                    single = generate_from_schema(schema)
                    images[name] = [single.copy() for _ in range(n)]

            from robot_bridge.utils.image import process_images
            result["images"] = process_images(images, image_format)

        return result

    def execute(self, actions: Dict[str, np.ndarray], blocking: bool = False):
        """Validate and store actions.

        Args:
            actions: dict of named arrays, each with shape (N, ...).
            blocking: ignored (mock executes instantly).
        """
        check_dict(actions, self._action_schema, "action")
        self._executed_actions.append(
            {k: v.copy() for k, v in actions.items()}
        )
        self._execution_completed += len(actions["arms"])

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "capabilities": {
                "execution_progress": {
                    "observation": "execution_progress",
                    "completed": "completed",
                    "queued": "queued",
                    "unit": "policy_rows",
                },
            },
        }

    def is_idle(self) -> bool:
        """Always True — mock executes instantly."""
        return True

    def homing(self):
        pass
