"""Length-framed worker RPC using the bridge ndarray/msgpack codec."""

import os
import select
import struct
import time
from typing import Any, BinaryIO

from robot_bridge.transport.codec import packb, unpackb

_HEADER = struct.Struct(">I")
MAX_FRAME_BYTES = 1 << 30


def _read_exact(source: BinaryIO | int, count: int, deadline: float | None = None) -> bytes:
    chunks = bytearray()
    while len(chunks) < count:
        if isinstance(source, int):
            if deadline is None:
                raise ValueError("file-descriptor reads require a deadline")
            remaining = deadline - time.monotonic()
            if remaining <= 0 or not select.select([source], [], [], remaining)[0]:
                raise TimeoutError("timed out waiting for RMBench worker response")
            chunk = os.read(source, count - len(chunks))
        else:
            chunk = source.read(count - len(chunks))
        if not chunk:
            raise EOFError("worker closed the RPC stream during a frame")
        chunks.extend(chunk)
    return bytes(chunks)


def _read_frame(source: BinaryIO | int, deadline: float | None = None) -> dict[str, Any]:
    size = _HEADER.unpack(_read_exact(source, _HEADER.size, deadline))[0]
    if size > MAX_FRAME_BYTES:
        raise ValueError(f"RPC frame is too large: {size} bytes")
    message = unpackb(_read_exact(source, size, deadline))
    if not isinstance(message, dict):
        raise TypeError("RPC frame must contain a dict")
    return message


def write_frame(stream: BinaryIO, message: dict[str, Any]) -> None:
    """Encode and flush one protocol frame."""
    payload = packb(message)
    if len(payload) > MAX_FRAME_BYTES:
        raise ValueError(f"RPC frame is too large: {len(payload)} bytes")
    data = memoryview(_HEADER.pack(len(payload)) + payload)
    while data:
        written = stream.write(data)
        if not written:
            raise OSError("failed to write RMBench RPC frame")
        data = data[written:]
    stream.flush()


def read_frame(stream: BinaryIO) -> dict[str, Any]:
    return _read_frame(stream)


def read_frame_fd(fd: int, timeout: float) -> dict[str, Any]:
    """Read one frame from an unbuffered subprocess pipe within *timeout*."""
    return _read_frame(fd, time.monotonic() + float(timeout))
