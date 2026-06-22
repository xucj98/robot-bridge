"""Robot server — generic request-response server wrapping a controller.

Exposes the following commands over the transport layer:

* ``{"cmd": "get_obs"}`` → returns the latest observation.
* ``{"cmd": "execute", "actions": np.ndarray}`` → execute action sequence.
* ``{"cmd": "is_idle"}`` → query execution progress.

The server is generic: it works with any ``RobotControllerBase``.
Robot-specific logic lives in the controller, not in the server.
"""


import dataclasses
import logging
import threading
import time
from typing import Any, Dict, Optional

import numpy as np

from robot_bridge.robot.controllers.base import RobotControllerBase
from robot_bridge.transport.base import TransportServer
from robot_bridge.transport.websocket import WebSocketServer

logger = logging.getLogger(__name__)


class ActionExecutor(threading.Thread):
    """Background thread that executes an action sequence at a fixed rate.

    Actions are (N, 14) arrays where columns 0-6 are the left arm
    [x,y,z,r,p,y,gripper] and columns 7-13 are the right arm.
    """

    def __init__(self, controller: RobotControllerBase, control_hz: float = 200.0):
        super().__init__(daemon=True)
        self._controller = controller
        self._dt = 1.0 / control_hz
        self._lock = threading.Lock()
        self._current_actions: Optional[np.ndarray] = None
        self._step_idx = 0
        self._running = True
        self._idle = True

    def submit(self, actions: np.ndarray):
        """Replace the current action queue with a new sequence."""
        with self._lock:
            self._current_actions = actions
            self._step_idx = 0
            self._idle = False

    def is_idle(self) -> bool:
        return self._idle

    def get_progress(self):
        """Return (current_step, total_steps) or (0, 0) if idle."""
        with self._lock:
            if self._current_actions is None:
                return 0, 0
            return self._step_idx, len(self._current_actions)

    def stop(self):
        self._running = False

    def run(self):
        while self._running:
            with self._lock:
                actions = self._current_actions
                idx = self._step_idx

            if actions is None or idx >= len(actions):
                self._idle = True
                time.sleep(0.001)
                continue

            row = actions[idx]
            left = row[:7]
            right = row[7:14]

            try:
                self._controller.execute_one_step(left, right)
            except Exception as e:
                logger.warning("Execute step %d failed: %s", idx, e)

            with self._lock:
                self._step_idx += 1

            time.sleep(self._dt)


@dataclasses.dataclass
class RobotServerArgs:
    host: str = "0.0.0.0"
    port: int = 9000
    control_hz: float = 200.0
    blocking_execute: bool = False


def create_robot_server(
    controller: RobotControllerBase,
    args: RobotServerArgs,
) -> TransportServer:
    """Create a robot server with the given controller.

    Args:
        controller: Any implementation of ``RobotControllerBase``.
        args: Server configuration (host, port, control rate, etc.).
    """
    executor = ActionExecutor(controller, control_hz=args.control_hz)
    executor.start()

    def handler(request: Dict[str, Any]) -> Dict[str, Any]:
        try:
            cmd = request.get("cmd")

            if cmd == "get_obs":
                obs = controller.get_obs()
                return {"status": "ok", "obs": obs}

            if cmd == "execute":
                actions = np.asarray(request["actions"], dtype=np.float32)
                executor.submit(actions)

                if args.blocking_execute:
                    total = len(actions)
                    while not executor.is_idle():
                        time.sleep(0.001)
                    return {"status": "ok", "executed": total}
                else:
                    return {"status": "ok", "queued": len(actions)}

            if cmd == "is_idle":
                cur, tot = executor.get_progress()
                return {"status": "ok", "idle": executor.is_idle(), "step": cur, "total": tot}

            return {"status": "error", "message": f"Unknown cmd: {cmd}"}

        except Exception as e:
            logger.exception("Handler error")
            return {"status": "error", "message": str(e)}

    return WebSocketServer(handler, host=args.host, port=args.port)
