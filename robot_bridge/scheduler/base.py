"""Scheduler base class.

The scheduler orchestrates communication between a policy server and a
robot server.  It runs a synchronous loop:

  1. get_obs  → robot_server
  2. build policy obs from robot obs
  3. infer    → policy_server
  4. process policy output into executable actions
  5. execute  → robot_server
  6. wait for robot to finish executing
  7. repeat

The base class handles the transport connections, the main loop, and
logging.  Subclasses implement the policy-specific logic: how to build
the policy input from the robot observation, and how to extract
executable actions from the policy output.

Subclass interface::

    def init_state(self)
        Called after transport connections are established.  Initialise
        any internal state (queues, history, norm_stats, etc.).

    def build_obs_request(self) -> dict
        Build the ``get_obs`` request dict specifying which timestamped
        fields to query.  Default: ``{"slave_state_ts": [0.0],
        "image_ts": [0.0]}``.

    def build_policy_obs(self, robot_obs: dict) -> dict
        Convert a robot observation into the policy input dict.

    def process_actions(self, policy_result: dict, robot_obs: dict) -> dict
        Extract a dict of named action arrays from the policy output
        for the robot to execute.
"""

import logging
import time
from typing import Any, Dict

import numpy as np

from robot_bridge.transport.websocket import WebSocketClient

logger = logging.getLogger(__name__)


class SchedulerBase:
    """Abstract synchronous scheduler.

    Args:
        policy_url: WebSocket URL of the policy server.
        robot_url: WebSocket URL of the robot server.
        debug_iterations: Number of iterations before stopping (0 = run forever).
    """

    def __init__(
        self,
        policy_url: str,
        robot_url: str,
        debug_iterations: int = 0,
    ):
        self._debug_iterations = debug_iterations

        self._policy_client = WebSocketClient(url=policy_url)
        self._robot_client = WebSocketClient(url=robot_url)

        logger.info(
            "Connected to policy_server (%s) and robot_server (%s)",
            policy_url, robot_url,
        )

        self.init_state()

    # ------------------------------------------------------------------
    # Subclass interface
    # ------------------------------------------------------------------
    def init_state(self):
        """Initialise policy-specific state.  Override in subclass."""
        pass

    def build_obs_request(self) -> Dict[str, Any]:
        """Build the ``get_obs`` request dict.

        Specifies which timestamped fields to query and optional
        ``wait_condition``.  Override to customise.  Default returns
        the latest frame of slave_state and images.
        """
        return {
            "cmd": "get_obs",
            "slave_state_ts": [0.0],
            "image_ts": [0.0],
        }

    def build_policy_obs(self, robot_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Convert robot observation into policy input dict."""
        raise NotImplementedError

    def process_actions(self, policy_result: Dict[str, Any], robot_obs: Dict[str, Any]) -> Dict[str, np.ndarray]:
        """Extract executable actions from policy output.

        Returns:
            dict of named arrays, each with shape (N, ...), e.g.
            ``{"arms": (N, 14), "head": (N, 2)}``.
        """
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self):
        iteration = 0

        logger.info("Starting scheduler loop")

        try:
            while True:
                t0 = time.time()

                # 1. Get observation from robot
                obs_req = self.build_obs_request()
                resp = self._robot_client.call(obs_req)
                if resp.get("status") != "ok":
                    logger.error("get_obs failed: %s", resp)
                    time.sleep(0.1)
                    continue

                robot_obs = resp["obs"]

                # Handle offline dataset controller status (optional)
                ds_status = robot_obs.get("offline_dataset_status")
                if ds_status is not None:
                    if ds_status == "dataset_done":
                        logger.info("Dataset exhausted, stopping.")
                        break
                    if ds_status == "ep_init":
                        logger.info("Episode boundary detected, reinitializing scheduler state.")
                        self.init_state()

                # 2. Build policy input
                policy_obs = self.build_policy_obs(robot_obs)

                # 3. Infer
                t_infer = time.time()
                policy_result = self._policy_client.call(policy_obs)
                t_infer_end = time.time()

                if policy_result.get("status") != "ok":
                    logger.error("Policy inference failed: %s", policy_result.get("error"))
                    time.sleep(0.1)
                    continue

                # 4. Process actions
                exec_actions = self.process_actions(policy_result, robot_obs)

                # 5. Execute (blocking — waits for robot to finish)
                self._robot_client.call({"cmd": "execute", "actions": exec_actions, "blocking": True})

                iteration += 1
                elapsed = time.time() - t0
                logger.info(
                    "iter=%d  infer=%.3fs  total=%.3fs  exec=%s",
                    iteration,
                    t_infer_end - t_infer,
                    elapsed,
                    {k: v.shape for k, v in exec_actions.items()},
                )

                if self._debug_iterations > 0 and iteration >= self._debug_iterations:
                    logger.info("Reached %d iterations, stopping.", self._debug_iterations)
                    break

        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
        finally:
            self._robot_client.close()
            self._policy_client.close()
            logger.info("Scheduler stopped.")
