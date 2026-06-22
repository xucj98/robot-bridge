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

    Args:
        action_horizon: Number of action steps to predict.
        action_dim: Dimension of each action step.
    """

    def __init__(self, action_horizon: int = 30, action_dim: int = 28):
        self._action_horizon = action_horizon
        self._action_dim = action_dim
        logger.info(
            "MockPolicyBackend initialised (action_horizon=%d, action_dim=%d)",
            action_horizon, action_dim,
        )

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        actions = np.random.randn(self._action_horizon, self._action_dim).astype(np.float32) * 0.01
        return {"actions": actions}
