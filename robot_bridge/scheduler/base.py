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

    def build_policy_obs(self, robot_obs: dict) -> dict
        Convert a robot observation into the policy input dict.

    def process_actions(self, policy_result: dict, robot_obs: dict) -> np.ndarray
        Extract an (N, 14) action array from the policy output for the
        robot to execute.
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
        num_iterations: Number of iterations (0 = infinite).
    """

    def __init__(
        self,
        policy_url: str,
        robot_url: str,
        num_iterations: int = 0,
    ):
        self._num_iterations = num_iterations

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

    def build_policy_obs(self, robot_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Convert robot observation into policy input dict."""
        raise NotImplementedError

    def process_actions(self, policy_result: Dict[str, Any], robot_obs: Dict[str, Any]) -> np.ndarray:
        """Extract executable actions (N, 14) from policy output."""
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
                resp = self._robot_client.call({"cmd": "get_obs"})
                if resp.get("status") != "ok":
                    logger.error("get_obs failed: %s", resp)
                    time.sleep(0.1)
                    continue

                robot_obs = resp["obs"]

                # 2. Build policy input
                policy_obs = self.build_policy_obs(robot_obs)

                # 3. Infer
                t_infer = time.time()
                policy_result = self._policy_client.call(policy_obs)
                t_infer_end = time.time()

                if "error" in policy_result:
                    logger.error("Policy inference failed: %s", policy_result["error"])
                    time.sleep(0.1)
                    continue

                # 4. Process actions
                exec_actions = self.process_actions(policy_result, robot_obs)

                # 5. Execute
                self._robot_client.call({"cmd": "execute", "actions": exec_actions})

                # 6. Wait for robot to finish executing
                while True:
                    idle_resp = self._robot_client.call({"cmd": "is_idle"})
                    if idle_resp.get("status") == "ok" and idle_resp.get("idle"):
                        break
                    time.sleep(0.001)

                iteration += 1
                elapsed = time.time() - t0
                logger.info(
                    "iter=%d  infer=%.3fs  total=%.3fs  exec=%s",
                    iteration,
                    t_infer_end - t_infer,
                    elapsed,
                    exec_actions.shape,
                )

                if self._num_iterations > 0 and iteration >= self._num_iterations:
                    logger.info("Reached %d iterations, stopping.", self._num_iterations)
                    break

        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
        finally:
            self._robot_client.close()
            self._policy_client.close()
            logger.info("Scheduler stopped.")
