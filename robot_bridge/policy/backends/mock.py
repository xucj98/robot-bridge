"""Mock policy backend for testing without a real model.

Returns random actions of the correct shape.
"""


import logging
from typing import Any, Dict

import numpy as np

from robot_bridge.policy.backends.base import PolicyBackend

logger = logging.getLogger(__name__)


class MockPolicyBackend(PolicyBackend):
    """Returns random actions for testing.

    Config params:
        action_horizon: Number of action steps to predict (default: 30).
        action_dim: Dimension of each action step (default: 28).
    """

    def __init__(self, config: Dict[str, Any]):
        self._action_horizon = config.get("action_horizon", 30)
        self._action_dim = config.get("action_dim", 28)
        logger.info(
            "MockPolicyBackend initialised (action_horizon=%d, action_dim=%d)",
            self._action_horizon, self._action_dim,
        )

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        actions = np.random.randn(self._action_horizon, self._action_dim).astype(np.float32) * 0.01
        return {"actions": actions}
