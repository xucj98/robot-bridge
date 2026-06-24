"""Transport layer base classes.

Defines the abstract interface for request-response communication
between scheduler, policy server, and robot server.


Data contract
=============
Every message — both requests and responses — is a plain ``dict``.
The dict keys are ``str``, and values may be any of the following types:

    np.ndarray      numpy array, any shape, any numeric dtype
    bytes           raw byte string (e.g. JPEG-compressed image data)
    str             UTF-8 string
    int, float      scalar numbers
    bool            boolean
    None            null / nil
    list            nested list (elements must also be supported types)
    dict            nested dict (keys must be str, values supported types)

Both ``TransportServer`` and ``TransportClient`` implementations must
ensure all types above survive a round-trip over the wire.

``packb`` and ``unpackb`` are provided as default serialization helpers
using ``msgpack`` with custom ndarray packing.  Subclasses may reuse
them or bring their own.
"""

import functools
from typing import Any, Callable, Dict

import msgpack
import numpy as np


# ---------------------------------------------------------------------------
# ndarray serialization helpers
# ---------------------------------------------------------------------------
def _pack_array(obj):
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }
    return obj


def _unpack_array(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(
            buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"]
        )
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=_pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=_unpack_array)


# ---------------------------------------------------------------------------
# Base classes
# ---------------------------------------------------------------------------
class TransportServer:
    """Abstract request-response server.

    Subclasses must implement ``serve_forever`` and ``shutdown``.

    The server receives a request dict from a client, passes it to the
    ``handler`` callable, and sends back the handler's return dict.

    Implementation requirements:
    - ``serve_forever`` must block until ``shutdown`` is called.
    - Multiple clients may connect simultaneously.
    - Client disconnection must not crash the server.
    - All value types in the data contract must survive the wire.
    """

    def __init__(self, handler: Callable[[Dict[str, Any]], Dict[str, Any]]):
        self._handler = handler

    def serve_forever(self) -> None:
        raise NotImplementedError

    def shutdown(self) -> None:
        raise NotImplementedError


class TransportClient:
    """Abstract request-response client.

    Subclasses must implement ``call``.

    Usage::

        client = MyClient("ws://localhost:9000")
        response = client.call({"cmd": "get_obs"})
        client.close()

    ``call`` is fully synchronous: send request, block until response
    arrives, return it.

    Implementation requirements:
    - ``call`` must be synchronous (no async / callbacks).
    - All value types in the data contract must survive the wire.
    - ``close`` may be called multiple times safely.
    """

    def call(self, request: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError

    def close(self) -> None:
        pass
