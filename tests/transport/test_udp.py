"""Tests for the message-level UDP transport.

The UDP client/server pair speaks the same msgpack codec as the
WebSocket transport: business code sends and receives dicts, the
transport owns the wire format.  The client enforces the IPv4
datagram limit and warns once when a message would IP-fragment.
"""

import logging
import time

import numpy as np
import pytest

from robot_bridge.transport.udp import (
    UDPClient,
    UDPServer,
    _FRAGMENT_THRESHOLD,
    _MAX_DATAGRAM,
)

PORT = 18990


def test_dict_roundtrip_with_ndarray():
    received = []
    server = UDPServer(lambda msg, addr: received.append(msg),
                       host="127.0.0.1", port=PORT)
    server.start()
    time.sleep(0.2)
    client = UDPClient()
    try:
        client.send("127.0.0.1", PORT, {
            "cmd": "state", "ts": 1.5,
            "action": [0.0, 1.0],
            "arr": np.arange(3, dtype=np.float32),
        })
        deadline = time.time() + 3.0
        while not received and time.time() < deadline:
            time.sleep(0.01)
    finally:
        server.shutdown()
        client.close()

    assert received, "message not received"
    out = received[0]
    assert out["cmd"] == "state"
    assert out["ts"] == 1.5
    assert out["action"] == [0.0, 1.0]
    np.testing.assert_array_equal(out["arr"], np.arange(3, dtype=np.float32))


def test_oversize_message_raises():
    client = UDPClient()
    try:
        with pytest.raises(ValueError, match="datagram limit"):
            client.send("127.0.0.1", PORT, {"data": b"x" * (_MAX_DATAGRAM + 100)})
    finally:
        client.close()


def test_fragment_size_warns_once(caplog):
    client = UDPClient()
    msg = {"data": b"x" * (_FRAGMENT_THRESHOLD * 2)}
    try:
        with caplog.at_level(logging.WARNING,
                             logger="robot_bridge.transport.udp"):
            client.send("127.0.0.1", PORT, msg)
            client.send("127.0.0.1", PORT, msg)
    finally:
        client.close()
    warnings = [r for r in caplog.records if "IP-fragment" in r.getMessage()]
    assert len(warnings) == 1
