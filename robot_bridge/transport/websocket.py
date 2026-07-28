"""WebSocket transport implementation.

Uses the ``websockets`` library with msgpack serialization (custom
ndarray packing from ``robot_bridge.transport.base``).
"""


import logging
import socket
import struct
import threading
import time
from typing import Any, Callable, Dict

from robot_bridge.transport.base import (
    TransportServer,
    TransportClient,
    packb,
    unpackb,
)

logger = logging.getLogger(__name__)


class WebSocketServer(TransportServer):
    """WebSocket server backed by the ``websockets`` library.

    Args:
        handler: Callable that receives a request dict and returns a response dict.
        host: Bind address (``0.0.0.0`` listens on all interfaces).
        port: Listen port.
    """

    def __init__(
        self,
        handler: Callable[[Dict[str, Any]], Dict[str, Any]],
        host: str = "0.0.0.0",
        port: int = 9000,
    ):
        super().__init__(handler)
        self._host = host
        self._port = port
        self._server = None

    def serve_forever(self) -> None:
        import websockets.sync.server

        def ws_handler(conn):
            logger.info("Client connected: %s", conn.remote_address)
            try:
                while True:
                    raw = conn.recv()
                    if isinstance(raw, str):
                        logger.warning("Received string message, ignoring: %s", raw[:100])
                        continue
                    request = unpackb(raw)
                    response = self._handler(request)
                    conn.send(packb(response))
            except Exception as e:
                logger.info("Client disconnected: %s", e)

        self._server = websockets.sync.server.serve(
            ws_handler, self._host, self._port, compression=None, max_size=None
        )
        logger.info("WebSocket server listening on %s:%d", self._host, self._port)
        try:
            self._server.serve_forever()
        except KeyboardInterrupt:
            self.shutdown()

    def shutdown(self) -> None:
        if self._server is not None:
            # Set SO_LINGER (l_onoff=1, l_linger=0) so close() sends RST
            # instead of FIN, avoiding TIME_WAIT and releasing the port
            # immediately — critical when the server needs to restart.
            try:
                sock = getattr(self._server, "socket", None)
                if sock is not None:
                    sock.setsockopt(
                        socket.SOL_SOCKET, socket.SO_LINGER,
                        struct.pack("ii", 1, 0),
                    )
            except Exception:
                pass
            self._server.shutdown()
            self._server = None


class WebSocketClient(TransportClient):
    """WebSocket client with synchronous ``call`` method.

    Args:
        url: WebSocket URL, e.g. ``ws://localhost:9000``.
        timeout: Receive timeout in seconds. Also used as the total
            time budget for connection retries on startup.
    """

    def __init__(self, url: str = "ws://localhost:9000", timeout: float = 30.0):
        self._url = url
        self._timeout = timeout
        self._ws = None
        self._lock = threading.Lock()
        self._connect()

    def _connect(self):
        import websockets.sync.client

        deadline = time.monotonic() + self._timeout
        attempt = 0
        while True:
            attempt += 1
            try:
                logger.info("Connecting to %s ...", self._url)
                self._ws = websockets.sync.client.connect(
                    self._url, compression=None, max_size=None, open_timeout=10.0
                )
                logger.info("Connected to %s", self._url)
                return
            except Exception as e:
                remaining = deadline - time.monotonic()
                if remaining > 2.0:
                    logger.warning("Connect attempt %d failed: %s, retrying in 2.0s", attempt, e)
                    time.sleep(2.0)
                else:
                    raise

    def call(self, request: Dict[str, Any]) -> Dict[str, Any]:
        data = packb(request)
        with self._lock:
            self._ws.send(data)
            raw = self._ws.recv(timeout=self._timeout)
        if isinstance(raw, str):
            raise RuntimeError(f"Server error: {raw}")
        return unpackb(raw)

    def close(self):
        if self._ws is not None:
            with self._lock:
                self._ws.close()
                self._ws = None
