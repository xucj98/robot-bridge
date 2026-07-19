"""The robot server opens its UDP listener only for controllers that
actually override ``on_udp`` — the base class defines it (raising
NotImplementedError), so a ``hasattr`` check would match every
controller; a listener that can't handle packets would just occupy
the port and raise on every datagram."""

from robot_bridge.robot.controllers.mock import MockRobotController
from robot_bridge.robot.server import create_robot_server

PORT = 18930


def test_no_udp_listener_without_override():
    server = create_robot_server(
        MockRobotController({}), host="127.0.0.1", port=PORT, udp_port=PORT + 1
    )
    try:
        assert server._udp is None
    finally:
        server.shutdown()


def test_udp_listener_with_override():
    class TeleopMock(MockRobotController):
        def on_udp(self, msg: dict, addr: tuple):
            pass

    server = create_robot_server(
        TeleopMock({}), host="127.0.0.1", port=PORT + 2, udp_port=PORT + 3
    )
    try:
        assert server._udp is not None
    finally:
        server.shutdown()
