"""Robot server — generic request-response server wrapping a controller.

Exposes the following commands over the transport layer:

* ``{"cmd": "get_obs"}`` → returns the latest observation.
* ``{"cmd": "execute", "actions": dict}`` → execute action sequence.
* ``{"cmd": "is_idle"}`` → query execution progress.

Actions is a dict of named array sequences, e.g.::

    {
        "arms": np.ndarray,  # (N, 14)
        "head": np.ndarray,  # (N, 2)
    }

The server iterates frame-by-frame and calls ``execute_one_step`` with
a single-frame dict, e.g. ``{"arms": (14,), "head": (2,)}``.

The server is generic: it works with any ``RobotControllerBase``.
Robot-specific logic lives in the controller, not in the server.
"""


import logging
import threading
import time
from typing import Any, Dict, Optional

import numpy as np

from robot_bridge.robot.controllers.base import RobotControllerBase
from robot_bridge.transport.base import TransportServer
from robot_bridge.transport.websocket import WebSocketServer

logger = logging.getLogger(__name__)


_CONTROLLERS = {
    "x2robot": "robot_bridge.robot.controllers.x2robot:X2RobotController",
    "x2robot_offline": "robot_bridge.robot.controllers.x2robot_offline:X2RobotOfflineController",
    "mock": "robot_bridge.robot.controllers.mock:MockRobotController",
}


def create_controller(config: Dict[str, Any]) -> RobotControllerBase:
    """Instantiate a robot controller from a config dict.

    Args:
        config: Config dict with ``controller`` (name) and ``params`` (dict).

    Returns:
        A ``RobotControllerBase`` instance.
    """
    name = config["controller"]
    params = config.get("params", {})

    if name not in _CONTROLLERS:
        raise ValueError(f"Unknown controller: {name}")

    module_path, cls_name = _CONTROLLERS[name].split(":")
    import importlib
    module = importlib.import_module(module_path)
    cls = getattr(module, cls_name)
    return cls(params)


class ActionExecutor(threading.Thread):
    """Background thread that executes an action sequence at a fixed rate.

    Actions is a dict of named arrays, each with shape (N, ...).  The
    executor iterates row-by-row and calls ``execute_one_step`` with a
    single-frame dict where each value is the i-th row.
    """

    def __init__(self, controller: RobotControllerBase):
        super().__init__(daemon=True)
        self._controller = controller
        self._dt = 1.0 / controller.control_hz
        self._lock = threading.Lock()
        self._current_actions: Optional[Dict[str, np.ndarray]] = None
        self._step_idx = 0
        self._total_steps = 0
        self._running = True
        self._idle = True

    def submit(self, actions: Dict[str, np.ndarray]):
        """Replace the current action queue with a new sequence."""
        with self._lock:
            self._current_actions = actions
            self._step_idx = 0
            self._total_steps = len(next(iter(actions.values())))
            self._idle = False

    def is_idle(self) -> bool:
        return self._idle

    def get_progress(self):
        """Return (current_step, total_steps) or (0, 0) if idle."""
        with self._lock:
            if self._current_actions is None:
                return 0, 0
            return self._step_idx, self._total_steps

    def stop(self):
        self._running = False

    def run(self):
        while self._running:
            with self._lock:
                actions = self._current_actions
                idx = self._step_idx

            if actions is None or idx >= self._total_steps:
                self._idle = True
                time.sleep(0.001)
                continue

            frame = {key: arr[idx] for key, arr in actions.items()}

            try:
                self._controller.execute_one_step(frame)
            except Exception as e:
                logger.warning("Execute step %d failed: %s", idx, e)

            with self._lock:
                self._step_idx += 1

            time.sleep(self._dt)


def create_robot_server(
    controller: RobotControllerBase,
    host: str = "0.0.0.0",
    port: int = 9000,
) -> TransportServer:
    """Create a robot server with the given controller.

    Args:
        controller: Any implementation of ``RobotControllerBase``.
            The controller's ``control_hz`` attribute determines the
            ActionExecutor execution rate.
        host: Listen address.
        port: Listen port.
    """
    executor = ActionExecutor(controller)
    executor.start()

    def handler(request: Dict[str, Any]) -> Dict[str, Any]:
        try:
            cmd = request.get("cmd")

            if cmd == "get_obs":
                try:
                    obs = controller.get_obs()
                except StopIteration:
                    return {"status": "done"}
                return {"status": "ok", "obs": obs}

            if cmd == "execute":
                actions = request["actions"]
                if not isinstance(actions, dict):
                    return {"status": "error", "message": "actions must be a dict"}
                actions = {k: np.asarray(v, dtype=np.float32) for k, v in actions.items()}
                blocking = request.get("blocking", True)
                executor.submit(actions)

                if blocking:
                    while not executor.is_idle():
                        time.sleep(0.001)
                    return {"status": "ok", "executed": executor._total_steps}
                else:
                    return {"status": "ok", "queued": executor._total_steps}

            if cmd == "is_idle":
                cur, tot = executor.get_progress()
                return {"status": "ok", "idle": executor.is_idle(), "step": cur, "total": tot}

            return {"status": "error", "message": f"Unknown cmd: {cmd}"}

        except Exception as e:
            logger.exception("Handler error")
            return {"status": "error", "message": str(e)}

    return WebSocketServer(handler, host=host, port=port)


def create_robot_server_from_config(
    config: Dict[str, Any],
    host: str = "0.0.0.0",
    port: int = 9000,
) -> TransportServer:
    """Create a robot server from a config dict.

    Args:
        config: Config dict with ``controller`` (name) and ``params`` (dict).
        host: Listen address.
        port: Listen port.
    """
    controller = create_controller(config)
    return create_robot_server(controller, host=host, port=port)
