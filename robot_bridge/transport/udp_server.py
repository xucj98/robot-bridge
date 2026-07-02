"""UDP server — fire-and-forget packet receiver.

Listens on a UDP port and calls a handler for each received packet.
No response, no acknowledgment, no ordering guarantees.

Usage:
    server = UDPServer(handler_fn, host="0.0.0.0", port=9947)
    server.serve_forever()  # blocking, runs in a thread

    # handler_fn(packet: bytes, addr: tuple) -> None
"""

import logging
import socket
import threading

logger = logging.getLogger(__name__)

_RECV_BUF = 65536


class UDPServer:
    """Simple UDP packet receiver.

    Args:
        handler: callable ``(packet: bytes, addr: tuple) -> None``.
        host: listen address.
        port: listen port.
    """

    def __init__(self, handler, host: str = "0.0.0.0", port: int = 0):
        self._handler = handler
        self._host = host
        self._port = port
        self._sock: socket.socket | None = None
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

    def serve_forever(self):
        """Start receiving in the current thread (blocking)."""
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self._host, self._port))
        self._sock.settimeout(0.5)
        actual_port = self._sock.getsockname()[1]
        logger.info("UDP server listening on %s:%d", self._host, actual_port)

        while not self._stop.is_set():
            try:
                packet, addr = self._sock.recvfrom(_RECV_BUF)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                self._handler(packet, addr)
            except Exception:
                logger.exception("UDP handler error from %s", addr)

    def start(self):
        """Start receiving in a background thread (non-blocking)."""
        self._thread = threading.Thread(
            target=self.serve_forever, name="udp_server", daemon=True,
        )
        self._thread.start()

    def shutdown(self):
        """Stop the server."""
        self._stop.set()
        if self._sock is not None:
            self._sock.close()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
