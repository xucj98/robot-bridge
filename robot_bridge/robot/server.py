"""Robot server — generic request-response server wrapping a controller.

Command dispatch: ``{"cmd": "xxx", ...}`` is served by the controller
method ``handle_xxx(request) -> dict``; the ``handle_`` prefix is the
whole wire surface.  ``RobotControllerBase`` provides the wrappers for
every command (get_obs, execute, is_idle, configure, recording, teleop
commands, ...) including the request/response marshalling, so this
server carries no controller knowledge at all.  The only server-level
command is ``get_log`` (recent server-process log lines).

Commands whose underlying capability a controller does not implement
(e.g. recording on the mock controller) raise ``NotImplementedError``,
which is returned as an error response.

The controller owns the execution thread, action queue, and recorder.
"""


import logging
from typing import Any, Dict, Optional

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
        if self._controller is None:
            self._ws.serve_forever()
        else:
            self._controller.serve(self._ws.serve_forever, self._ws.shutdown)

    def shutdown(self):
        if self._controller is not None:
            self._controller.shutdown()
        if self._udp is not None:
            self._udp.shutdown()
        self._ws.shutdown()


_CONTROLLERS = {
    "x1": "robot_bridge.robot.controllers.x1:X1Controller",
    "x1pro": "robot_bridge.robot.controllers.x1pro:X1ProController",
    "x1pro_master": "robot_bridge.robot.controllers.x1pro_master:X1ProMasterController",
    "x2robot_offline": "robot_bridge.robot.controllers.x2robot_offline:X2RobotOfflineController",
    "mock": "robot_bridge.robot.controllers.mock:MockRobotController",
    "table1000": "robot_bridge.robot.controllers.table1000.controller:Table1000Controller",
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
    — the prefix is the whole wire surface, so there is no command list
    to keep in sync here, and plain controller methods are never
    remotely callable.

    Args:
        controller: Any implementation of ``RobotControllerBase``.
        host: Listen address.
        port: WebSocket (TCP) listen port.
        udp_port: Optional UDP listen port.  If given, the server opens
            a UDP listener and forwards decoded messages to
            ``controller.on_udp(msg, addr)``.
    """

    def handler(request: Dict[str, Any]) -> Dict[str, Any]:
        try:
            cmd = request.get("cmd")

            # Server-level command (server-process log, not controller state)
            if cmd == "get_log":
                from robot_bridge.utils.logging import get_recent_logs
                return {"status": "ok", "lines": get_recent_logs(request.get("lines", 200))}

            if not isinstance(cmd, str):
                return {"status": "error", "message": f"Unknown cmd: {cmd}"}

            handler_method = getattr(controller, f"handle_{cmd}", None)
            if handler_method is None:
                return {"status": "error", "message": f"Unknown cmd: {cmd}"}
            result = handler_method(request)
            if isinstance(result, dict) and "status" in result:
                return result
            return {"status": "ok", **(result or {})}

        except NotImplementedError as e:
            return {"status": "error", "message": str(e)}
        except Exception as e:
            logger.exception("Handler error")
            return {"status": "error", "message": str(e)}

    ws_server = WebSocketServer(
        lambda request: controller.dispatch_request(handler, request), host=host, port=port
    )

    # The base class defines on_udp (raising NotImplementedError), so
    # hasattr is always true — open the UDP listener only for controllers
    # that actually override it.  A listener that can't handle packets
    # (e.g. on the master server) would just occupy the port and raise.
    if udp_port is not None and controller.supports("on_udp"):
        from robot_bridge.transport import UDPServer
        udp_server = UDPServer(
            handler=lambda packet, addr: controller.on_udp(packet, addr),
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
