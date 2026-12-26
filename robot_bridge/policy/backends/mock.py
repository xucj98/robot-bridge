"""Mock policy backend for testing without a real model.

Validates input obs against a schema and generates output actions matching
a schema, both defined in config.

Config example::

    backend: mock
    params:
      obs:
        images:
          face_view:
            __type__: np.ndarray
            shape: [224, 224, 3]
            dtype: uint8
        state:
          __type__: np.ndarray
          shape: [null, 32]
          dtype: float32
        prompt:
          __type__: str
      act:
        actions:
          __type__: np.ndarray
          shape: [30, 28]
          dtype: float32
"""

import logging
from typing import Any

from robot_bridge.policy.backends.base import PolicyBackend
from robot_bridge.schema import check_dict, generate_dict

logger = logging.getLogger(__name__)


class MockPolicyBackend(PolicyBackend):
    """Validates obs and generates actions based on config schema.

    Config params:
        obs: schema dict defining expected input format.
        act: schema dict defining output format.
    """

    def __init__(self, config: dict[str, Any]):
        self._obs_schema = config.get("obs", {})
        self._act_schema = config.get("act", {})
        self._metadata = config.get("metadata", {})
        logger.info(
            "MockPolicyBackend initialised (obs_keys=%s, act_keys=%s)",
            list(self._obs_schema.keys()), list(self._act_schema.keys()),
        )

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        check_dict(obs, self._obs_schema, "obs")
        return generate_dict(self._act_schema)

    def get_metadata(self):
        return self._metadata

    def infer_batch(self, observations):
        return [self.infer(obs)["actions"] for obs in observations]
