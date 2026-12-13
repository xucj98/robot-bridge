"""WebSocket transport — the request-response (RPC) pair.

Uses the ``websockets`` library with the shared msgpack codec from
``robot_bridge.transport.codec``.

An RPC transport (this one, or any future replacement that swaps in by
duck typing) must satisfy:

  - ``call`` is fully synchronous: send request, block until the
    response arrives, return it.  No async, no callbacks.
  - ``serve_forever`` blocks until ``shutdown`` is called; multiple
    clients may connect simultaneously; a client disconnecting must
    not crash the server.
  - ``shutdown`` also closes live client connections, so a process
    hosting the server exits promptly even with clients attached.
  - all value types in the codec's data contract survive the wire.
  - ``close`` may be called multiple times safely.
"""


import logging
from inspect import signature
import threading
import time
from typing import Any, Callable, Dict

from robot_bridge.transport.codec import packb, unpackb

logger = logging.getLogger(__name__)


class WebSocketServer:
    """WebSocket server backed by the ``websockets`` library.

    Args:
        handler: Callable that receives a request dict and returns a response dict.
        host: Bind address (``0.0.0.0`` listens on all interfaces).
        port: Listen port.
        ping_timeout: Keepalive response deadline on versions that send pings.
    """

    def __init__(
        self,
        handler: Callable[[Dict[str, Any]], Dict[str, Any]],
        host: str = "0.0.0.0",
        port: int = 9000,
        ping_timeout: float = 20.,
    ):
        self._handler = handler
        self._host = host
        self._port = port
        self._ping_timeout = ping_timeout
        self._server = None
        self._conns: set = set()
        self._conns_lock = threading.Lock()

    def serve_forever(self) -> None:
        import websockets.sync.server

        def ws_handler(conn):
            logger.info("Client connected: %s", conn.remote_address)
            with self._conns_lock:
                self._conns.add(conn)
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
            finally:
                with self._conns_lock:
                    self._conns.discard(conn)

        serve = websockets.sync.server.serve
        options = {"compression": None, "max_size": None}
        if "ping_timeout" in signature(serve).parameters:
            options["ping_timeout"] = self._ping_timeout
        self._server = serve(ws_handler, self._host, self._port, **options)
        logger.info("WebSocket server listening on %s:%d", self._host, self._port)
        try:
            self._server.serve_forever()
        except KeyboardInterrupt:
            self.shutdown()

    def shutdown(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server = None
        # The library's handler threads are non-daemon and shutdown()
        # above only closes the listener — an attached client would
        # keep the process alive in recv() long after shutdown (SIGINT
        # then hangs until someone escalates).  Close live connections
        # so handler threads unblock and the process can exit.
        with self._conns_lock:
            conns = list(self._conns)
        for conn in conns:
            try:
                conn.close()
            except Exception:
                pass


class WebSocketClient:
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
