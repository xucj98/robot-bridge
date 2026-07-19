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

from robot_bridge.transport.codec import packb, unpackb
from robot_bridge.transport.udp import UDPClient, UDPServer
from robot_bridge.transport.websocket import WebSocketClient, WebSocketServer

__all__ = [
    "WebSocketServer",
    "WebSocketClient",
    "UDPServer",
    "UDPClient",
    "packb",
    "unpackb",
]
