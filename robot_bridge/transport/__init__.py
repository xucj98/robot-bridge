"""Transport layer — public API.

Import from the package, not the submodules::

    from robot_bridge.transport import WebSocketServer, WebSocketClient
    from robot_bridge.transport import UDPServer, UDPClient
    from robot_bridge.transport import packb, unpackb

Organized by communication pattern (see ``codec.py`` for the message
contract and the layering rationale):

  - request-response (RPC): ``WebSocketServer`` / ``WebSocketClient``
  - fire-and-forget push:   ``UDPServer`` / ``UDPClient``
  - shared message codec:   ``packb`` / ``unpackb``
"""

from typing import TYPE_CHECKING

from robot_bridge.transport.codec import packb, unpackb

if TYPE_CHECKING:
    from robot_bridge.transport.udp import UDPClient, UDPServer
    from robot_bridge.transport.websocket import WebSocketClient, WebSocketServer

__all__ = [
    "UDPClient",
    "UDPServer",
    "WebSocketClient",
    "WebSocketServer",
    "packb",
    "unpackb",
]


def __getattr__(name):
    """Load network transports only when a caller asks for them.

    The RMBench worker runs under its own Python 3.10 environment and
    imports only ``robot_bridge.transport.codec``.  Keeping the package
    initializer free of WebSocket imports lets that worker share the
    ndarray/msgpack codec without requiring the bridge's WebSocket stack.
    """
    if name in {"WebSocketServer", "WebSocketClient"}:
        from robot_bridge.transport import websocket

        return getattr(websocket, name)
    if name in {"UDPServer", "UDPClient"}:
        from robot_bridge.transport import udp

        return getattr(udp, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
