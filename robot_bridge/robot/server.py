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
from typing import Any, Dict, Optional

import numpy as np

from robot_bridge.robot.controllers.base import RobotControllerBase
from robot_bridge.transport import WebSocketServer

logger = logging.getLogger(__name__)


class DualServer:
    """Runs a WebSocket server and an optional UDP server together."""

    def __init__(self, ws_server: WebSocketServer, udp_server=None, controller=None):
        self._ws = ws_server
        self._udp = udp_server
        self._controller = controller
        if self._udp is not None:
            self._udp.start()

    def serve_forever(self):
        self._ws.serve_forever()

    def shutdown(self):
        if self._controller is not None:
            try:
                self._controller.shutdown()
            except Exception:
                pass
        if self._udp is not None:
            self._udp.shutdown()
        self._ws.shutdown()


_CONTROLLERS = {
    "x1pro": "robot_bridge.robot.controllers.x1pro:X1ProController",
    "x1pro_master": "robot_bridge.robot.controllers.x1pro_master:X1ProMasterController",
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
    udp_port: Optional[int] = None,
) -> "DualServer":
    """Create a robot server with the given controller.

    The server dispatches ``cmd`` to the controller via ``handle_{cmd}``
    if available, otherwise falls back to calling the method directly.
    This avoids hardcoding a command list in the server — each
    controller defines its own supported commands.

    Args:
        controller: Any implementation of ``RobotControllerBase``.
        host: Listen address.
        port: WebSocket (TCP) listen port.
        udp_port: Optional UDP listen port.  If given, the server opens
            a UDP listener and forwards decoded messages to
            ``controller.handle_udp(msg, addr)``.
    """

    def handler(request: Dict[str, Any]) -> Dict[str, Any]:
        try:
            cmd = request.get("cmd")

            # Built-in commands that need special handling
            if cmd == "get_obs":
                kwargs = {
                    "slave_state_ts": request.get("slave_state_ts"),
                    "master_state_ts": request.get("master_state_ts"),
                    "image_ts": request.get("image_ts"),
                    "image_format": request.get("image_format"),
                    "wait_condition": request.get("wait_condition"),
                }
                # Optional extension — only controllers that support it
                # (e.g. x2robot_offline) accept phase_ts.
                if "phase_ts" in request:
                    kwargs["phase_ts"] = request.get("phase_ts")
                obs = controller.get_obs(**kwargs)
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

            if cmd == "is_recording":
                return {"status": "ok", "recording": controller.is_recording()}

            if cmd == "get_log":
                from robot_bridge.utils.logging import get_recent_logs
                return {"status": "ok", "lines": get_recent_logs(request.get("lines", 200))}

            # Dispatch to handle_{cmd} method on the controller
            handler_method = getattr(controller, f"handle_{cmd}", None)
            if handler_method is not None:
                result = handler_method(request)
                if isinstance(result, dict) and "status" in result:
                    return result
                return {"status": "ok", **(result or {})}

            # Fallback: call method directly (backward compat)
            method = getattr(controller, cmd, None)
            if method is not None and callable(method):
                params = {k: v for k, v in request.items() if k != "cmd"}
                result = method(**params)
                if isinstance(result, dict) and "status" in result:
                    return result
                if result is None:
                    return {"status": "ok"}
                if isinstance(result, dict):
                    return {"status": "ok", **result}
                return {"status": "ok", "result": result}

            return {"status": "error", "message": f"Unknown cmd: {cmd}"}

        except NotImplementedError as e:
            return {"status": "error", "message": str(e)}
        except Exception as e:
            logger.exception("Handler error")
            return {"status": "error", "message": str(e)}

    ws_server = WebSocketServer(handler, host=host, port=port)

    # The base class defines handle_udp (raising NotImplementedError), so
    # hasattr is always true — open the UDP listener only for controllers
    # that actually override it.  E.g. the master server must NOT bind
    # TCP+1: on a shared machine that's the scheduler's relay listen port.
    overrides_udp = type(controller).handle_udp is not RobotControllerBase.handle_udp
    if udp_port is not None and overrides_udp:
        from robot_bridge.transport import UDPServer
        udp_server = UDPServer(
            handler=lambda packet, addr: controller.handle_udp(packet, addr),
            host=host, port=udp_port,
        )
        return DualServer(ws_server, udp_server, controller=controller)

    return DualServer(ws_server, controller=controller)


def create_robot_server_from_config(
    config: Dict[str, Any],
    host: str = "0.0.0.0",
    port: int = 9000,
    udp_port: Optional[int] = None,
) -> "DualServer":
    """Create a robot server from a config dict.

    Args:
        config: Config dict with ``controller`` (name) and ``params`` (dict).
        host: Listen address.
        port: WebSocket (TCP) listen port.
        udp_port: Optional UDP listen port.
    """
    controller = create_controller(config)
    return create_robot_server(controller, host=host, port=port, udp_port=udp_port)
