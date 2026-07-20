"""Shared message contract and wire codec for the transport layer.

The transport package is organized by communication pattern, not by a
common base class:

  - **request-response (RPC)** — ``websocket.py``.  Synchronous
    ``call(dict) → dict``; the scheduler talks to the policy/robot
    servers this way.
  - **fire-and-forget message push** — ``udp.py``.  ``send(msg)``
    with no reply; used for the teleop state stream.
  - future transports (e.g. MQTT pub/sub, WebRTC media streaming)
    join as their own concrete pairs; media streams carry video
    tracks, not messages, and share nothing here.

There is currently no abstract base — each pattern has a single
implementation, so there is nothing to constrain; implementations are
swapped by duck typing (anything with ``call``/``close`` is an RPC
client).  When a pattern gains a second implementation (e.g. MQTT
push), extract its interface then.  What the first two patterns *do*
share is the message contract and the codec below.


Data contract
=============
Every message is a plain ``dict``.  The dict keys are ``str``, and
values may be any of the following types:

    np.ndarray      numpy array, any shape, any numeric dtype
    bytes           raw byte string (e.g. JPEG-compressed image data)
    str             UTF-8 string
    int, float      scalar numbers
    bool            boolean
    None            null / nil
    list            nested list (elements must also be supported types)
    dict            nested dict (keys must be str, values supported types)

Every transport must ensure all types above survive a round-trip over
the wire.  ``packb`` / ``unpackb`` implement this with msgpack plus
custom ndarray packing — use them unless the wire format itself
dictates otherwise.
"""

import functools

import msgpack
import numpy as np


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
