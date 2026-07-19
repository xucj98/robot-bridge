"""UDP transport — the fire-and-forget message-push pair.

Encodes/decodes messages with the shared msgpack codec from
``robot_bridge.transport.codec``; one message = one UDP datagram.  No
response, no acknowledgment, no ordering guarantees — suitable for
low-latency teleop data streaming where packet loss is tolerable.

Usage:
    server = UDPServer(handler_fn, host="0.0.0.0", port=9947)
    server.serve_forever()  # blocking; or server.start() for a thread
    # handler_fn(msg: dict, addr: tuple) -> None

    client = UDPClient()
    client.send("192.168.31.174", 9947, {"cmd": "execute", ...})
"""

import logging
import socket
import threading
from typing import Any, Dict

from robot_bridge.transport.codec import packb, unpackb

logger = logging.getLogger(__name__)

_RECV_BUF = 65536
# IPv4 UDP hard limit: 65535 − 20 (IP header) − 8 (UDP header)
_MAX_DATAGRAM = 65507
# Above this, IP fragments the datagram (MTU 1500 − headers); one lost
# fragment drops the whole message — a loss amplifier on lossy links.
_FRAGMENT_THRESHOLD = 1472


class UDPClient:
    """Simple UDP message sender."""

    def __init__(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._fragment_warned = False

    def send(self, addr: str, port: int, msg: Dict[str, Any]):
        """Send a single message to addr:port as one UDP packet."""
        data = packb(msg)
        if len(data) > _MAX_DATAGRAM:
            raise ValueError(
                f"message is {len(data)} bytes, exceeds the UDP datagram "
                f"limit ({_MAX_DATAGRAM}); UDP cannot carry it"
            )
        if len(data) > _FRAGMENT_THRESHOLD and not self._fragment_warned:
            self._fragment_warned = True
            logger.warning(
                "UDP message is %d bytes (> %d): will IP-fragment; expect "
                "amplified loss on lossy links (warned once per client)",
                len(data), _FRAGMENT_THRESHOLD,
            )
        self._sock.sendto(data, (addr, port))

    def close(self):
        self._sock.close()


class UDPServer:
    """Simple UDP message receiver.

    Args:
        handler: callable ``(msg: dict, addr: tuple) -> None``.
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

    def _ensure_bound(self):
        if self._sock is not None:
            return
        # No SO_REUSEADDR: UDP has no TIME_WAIT, so it buys nothing on
        # restart — but it would let two processes silently bind the
        # same port, with packets delivered to only one of them.  A
        # conflict must fail loudly here instead.
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.bind((self._host, self._port))
        sock.settimeout(0.5)
        self._sock = sock
        self._port = sock.getsockname()[1]
        logger.info("UDP server listening on %s:%d", self._host, self._port)

    @property
    def port(self) -> int:
        """The actual bound port (resolves 0 to the assigned port)."""
        self._ensure_bound()
        return self._port

    def serve_forever(self):
        """Start receiving in the current thread (blocking)."""
        self._ensure_bound()

        while not self._stop.is_set():
            try:
                packet, addr = self._sock.recvfrom(_RECV_BUF)
            except socket.timeout:
                continue
            except OSError:
                break
            try:
                msg = unpackb(packet)
                self._handler(msg, addr)
            except Exception:
                logger.exception("UDP handler error from %s", addr)

    def start(self):
        """Start receiving in a background thread (non-blocking)."""
        self._ensure_bound()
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
