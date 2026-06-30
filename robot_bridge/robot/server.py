"""Robot server — generic request-response server wrapping a controller.

Exposes the following commands over the transport layer:

* ``{"cmd": "get_obs", "slave_state_ts": [...], "master_state_ts": [...],
  "image_ts": [...], "wait_condition": {...}}`` -> query observations by
  timestamp offsets.  All ``*_ts`` parameters are optional; omitted
  fields are not included in the response.
* ``{"cmd": "execute", "actions": dict, "blocking": bool}`` -> push
  action sequence to the controller's execution queue.  If
  ``blocking`` is True, waits until all queued actions have been
  executed before returning.  Default False.
* ``{"cmd": "is_idle"}`` -> query whether the controller has finished
  executing all queued actions.
* ``{"cmd": "start_recording", "episode_name": str?}`` -> start
  recording a new episode.  Returns the episode directory path.
* ``{"cmd": "stop_recording"}`` -> stop recording and finalize files.
  Returns episode path, frame count, and duration.
* ``{"cmd": "is_recording"}`` -> query whether recording is in progress.

Actions is a dict of named array sequences, e.g.::

    {
        "arms": np.ndarray,  # (N, 14)
        "head": np.ndarray,  # (N, 2)
    }

The controller owns the execution thread, action queue, and recorder.
The server is generic: it works with any ``RobotControllerBase``.
Robot-specific logic lives in the controller, not in the server.

Recording commands are delegated to the controller's ``start_recording``
/ ``stop_recording`` / ``is_recording`` methods.  If the controller
does not support recording (e.g. MockRobotController), those commands
return an error.
"""


import logging
from typing import Any, Dict

import numpy as np

from robot_bridge.robot.controllers.base import RobotControllerBase
from robot_bridge.transport.base import TransportServer
from robot_bridge.transport.websocket import WebSocketServer

logger = logging.getLogger(__name__)


_CONTROLLERS = {
    "x1pro": "robot_bridge.robot.controllers.x1pro:X1ProController",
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


def create_robot_server(
    controller: RobotControllerBase,
    host: str = "0.0.0.0",
    port: int = 9000,
) -> TransportServer:
    """Create a robot server with the given controller.

    Args:
        controller: Any implementation of ``RobotControllerBase``.
        host: Listen address.
        port: Listen port.
    """

    def handler(request: Dict[str, Any]) -> Dict[str, Any]:
        try:
            cmd = request.get("cmd")

            if cmd == "get_obs":
                slave_state_ts = request.get("slave_state_ts")
                master_state_ts = request.get("master_state_ts")
                image_ts = request.get("image_ts")
                image_format = request.get("image_format")
                wait_condition = request.get("wait_condition")
                obs = controller.get_obs(
                    slave_state_ts=slave_state_ts,
                    master_state_ts=master_state_ts,
                    image_ts=image_ts,
                    image_format=image_format,
                    wait_condition=wait_condition,
                )
                return {"status": "ok", "obs": obs}

            if cmd == "execute":
                actions = request["actions"]
                if not isinstance(actions, dict):
                    return {"status": "error", "message": "actions must be a dict"}
                actions = {k: np.asarray(v, dtype=np.float32) for k, v in actions.items()}
                blocking = bool(request.get("blocking", False))
                controller.execute(actions, blocking=blocking)
                return {"status": "ok", "queued": len(next(iter(actions.values())))}

            if cmd == "is_idle":
                return {"status": "ok", "idle": controller.is_idle()}

            if cmd == "start_recording":
                episode_name = request.get("episode_name")
                record_dir = request.get("record_dir")
                episode_dir = controller.start_recording(
                    episode_name=episode_name, record_dir=record_dir,
                )
                return {"status": "ok", "episode_dir": episode_dir}

            if cmd == "stop_recording":
                result = controller.stop_recording()
                return {"status": "ok", **result}

            if cmd == "is_recording":
                return {"status": "ok", "recording": controller.is_recording()}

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
