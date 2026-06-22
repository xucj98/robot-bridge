"""OpenPI backend — loads an openpi policy checkpoint directly in-process.

Requires the ``openpi`` package (installed in the openpi Python
environment with JAX + CUDA).  All openpi imports are lazy so this
module can be imported without openpi installed.
"""


import logging
from typing import Any, Dict, Optional

import numpy as np

from robot_bridge.policy.backends.base import PolicyBackend

logger = logging.getLogger(__name__)


class OpenPiBackend(PolicyBackend):
    """Loads an openpi policy checkpoint and calls ``policy.infer()`` directly.

    This avoids the need for openpi's ``serve_policy.py`` — the model
    is loaded once at startup and inference is an in-process call.

    Args:
        policy_config: Training config name (e.g. ``"pick_sm2sm"``).
        policy_dir: Checkpoint directory path.
        default_prompt: Optional default prompt string.
    """

    def __init__(
        self,
        policy_config: str,
        policy_dir: str,
        default_prompt: Optional[str] = None,
    ):
        from openpi.policies import policy_config as _policy_config
        from openpi.training import config as _config

        logger.info("Loading policy: config=%s, dir=%s", policy_config, policy_dir)
        cfg = _config.get_config(policy_config)
        self._policy = _policy_config.create_trained_policy(
            cfg, policy_dir, default_prompt=default_prompt
        )
        logger.info("Policy loaded. metadata=%s", self._policy.metadata)

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        result = self._policy.infer(obs)
        return {
            "actions": np.asarray(result["actions"], dtype=np.float32),
            "policy_timing": result.get("policy_timing", {}),
        }
