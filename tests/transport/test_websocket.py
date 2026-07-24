"""WebSocketServer shutdown semantics.

Regression for the slow model-switch stop: websockets' sync handler
threads are non-daemon, so a server process with an attached client
would hang in ``recv()`` after SIGINT until escalated.  ``shutdown()``
must close live connections so those threads unblock.
"""

import threading
import time

import websockets.sync.client

from robot_bridge.transport import WebSocketServer
from robot_bridge.transport.codec import packb, unpackb

PORT = 18960


def test_shutdown_closes_live_connections():
    server = WebSocketServer(lambda req: {"status": "ok"}, host="127.0.0.1", port=PORT)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    time.sleep(0.3)

    client = websockets.sync.client.connect(
        f"ws://127.0.0.1:{PORT}", compression=None, max_size=None)
    client.send(packb({"cmd": "ping"}))
    assert unpackb(client.recv(timeout=5))["status"] == "ok"

    t0 = time.monotonic()
    server.shutdown()
    # the held connection must be closed by the server, promptly
    try:
        client.recv(timeout=5)
        raised = False
    except Exception:
        raised = True
    assert raised, "client connection survived shutdown"
    assert time.monotonic() - t0 < 3.0
    thread.join(timeout=5)
    assert not thread.is_alive()
