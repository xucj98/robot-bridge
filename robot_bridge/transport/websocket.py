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
import threading
import time
from typing import Any, Callable, Dict, Optional

from robot_bridge.transport.codec import packb, unpackb

logger = logging.getLogger(__name__)


class WebSocketServer:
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
        self._handler = handler
        self._host = host
        self._port = port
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
            time budget for connection retries on startup unless connect_timeout is set.
        connect_timeout: Optional separate startup budget; does not change receive timeout.
        check_connect: Optional fail-fast check before each connection attempt.
    """

    def __init__(self, url: str = "ws://localhost:9000", timeout: float = 30.0, *,
                 connect_timeout: Optional[float] = None, check_connect: Optional[Callable[[], None]] = None):  # noqa: UP045 - transport also serves Python 3.8 ROS profiles
        self._url = url
        self._timeout = timeout
        self._connect_timeout = timeout if connect_timeout is None else connect_timeout
        self._check_connect = check_connect
        self._ws = None
        self._lock = threading.Lock()
        self._connect()

    def _connect(self):
        import websockets.sync.client

        deadline = time.monotonic() + self._connect_timeout
        attempt = 0
        while True:
            if self._check_connect is not None:
                self._check_connect()
            attempt += 1
            try:
                logger.info("Connecting to %s ...", self._url)
                self._ws = websockets.sync.client.connect(
                    self._url, compression=None, max_size=None, open_timeout=max(.001, min(10.0, deadline - time.monotonic()))
                )
                logger.info("Connected to %s", self._url)
                return
            except Exception as e:
                if self._check_connect is not None:
                    self._check_connect()
                remaining = deadline - time.monotonic()
                if remaining > 2.0:
                    logger.warning("Connect attempt %d failed: %s, retrying in 2.0s", attempt, e)
                    time.sleep(2.0)
                else:
                    raise

    def call(self, request: Dict[str, Any], *, timeout: Optional[float] = None,  # noqa: UP045 - Python 3.8 ROS profiles
             check_wait: Optional[Callable[[], None]] = None) -> Dict[str, Any]:  # noqa: UP045 - Python 3.8 ROS profiles
        data = packb(request)
        with self._lock:
            self._ws.send(data)
            budget = self._timeout if timeout is None else timeout
            deadline = time.monotonic() + budget
            while True:
                if check_wait is not None:
                    check_wait()
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError(f"RPC timed out in {budget}s")
                try:
                    raw = self._ws.recv(timeout=min(1.0, remaining) if check_wait else remaining)
                    break
                except TimeoutError:
                    if check_wait is None:
                        raise
        if isinstance(raw, str):
            raise RuntimeError(f"Server error: {raw}")
        return unpackb(raw)

    def close(self):
        if self._ws is not None:
            with self._lock:
                self._ws.close()
                self._ws = None
