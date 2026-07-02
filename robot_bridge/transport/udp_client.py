"""UDP client — fire-and-forget packet sender.

Sends UDP packets to a destination address.  No response, no
acknowledgment, no connection state.  Suitable for low-latency
teleop data streaming where packet loss is tolerable.

Usage:
    client = UDPClient()
    client.send("192.168.31.174", 9947, msgpack.packb({"cmd": "execute", ...}))
"""

import logging
import socket

logger = logging.getLogger(__name__)


class UDPClient:
    """Simple UDP packet sender."""

    def __init__(self):
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)

    def send(self, addr: str, port: int, data: bytes):
        """Send a single UDP packet to addr:port."""
        self._sock.sendto(data, (addr, port))

    def close(self):
        self._sock.close()
