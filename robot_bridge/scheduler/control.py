"""Scheduler control plane — JSON WebSocket API + operator web UI.

Runs inside the scheduler process (started by ``SchedulerBase.run``
when ``control_port`` is configured).  A browser opens
``http://<scheduler-host>:<control_port>/`` and gets the operator page
(served from ``static/control.html``); the page then connects to the
same port with a WebSocket and speaks a small JSON protocol:

    {"id": 1, "cmd": "status"}
        → {"id": 1, "status": "ok", "state": {...}}
    {"id": 2, "cmd": "action", "name": "set_phase", "args": {"phase": 3}}
        → {"id": 2, "status": "ok"}
    {"id": 3, "cmd": "get_log", "target": "policy", "lines": 200}
        → {"id": 3, "status": "ok", "lines": [...]}
    {"id": 4, "cmd": "get_attention"}
        → {"id": 4, "status": "ok", "attention": {...}}

Actions are the same methods the keyboard shortcuts call (registered
via ``SchedulerBase.control_actions``), so UI and terminal drive one
code path.  ``get_log`` for policy/robot/master is proxied through the
scheduler's existing transport clients — the browser never needs to
reach those machines directly.

The protocol is plain JSON text frames (no msgpack, no numpy) so the
page needs zero dependencies.
"""

import json
import logging
import threading
from pathlib import Path
from typing import Any, Dict

logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).parent / "static"


class ControlServer:
    """Control-plane server for a running scheduler.

    Args:
        scheduler: The scheduler instance (SchedulerBase subclass).
        host: Bind address.
        port: Listen port (HTTP page + WebSocket on the same port).
    """

    def __init__(self, scheduler, host: str = "0.0.0.0", port: int = 8088):
        self._scheduler = scheduler
        self._host = host
        self._port = port
        self._server = None
        self._thread: threading.Thread | None = None

    # ------------------------------------------------------------------
    # Request handling
    # ------------------------------------------------------------------
    def _handle(self, request: Dict[str, Any]) -> Dict[str, Any]:
        cmd = request.get("cmd")
        if cmd == "status":
            return {"status": "ok", "state": self._scheduler.get_status()}

        if cmd == "action":
            name = request.get("name")
            actions = self._scheduler.control_actions()
            if name not in actions:
                return {"status": "error", "message": f"unknown action: {name}"}
            result = actions[name](request.get("args") or {})
            if isinstance(result, dict):
                if "status" in result:
                    return result
                return {"status": "ok", **result}
            return {"status": "ok"}

        if cmd == "get_log":
            target = request.get("target", "scheduler")
            lines = int(request.get("lines", 200))
            if target == "scheduler":
                from robot_bridge.utils.logging import get_recent_logs
                return {"status": "ok", "lines": get_recent_logs(lines)}
            client = self._scheduler.log_clients().get(target)
            if client is None:
                return {"status": "error", "message": f"no such log target: {target}"}
            resp = client.call({"cmd": "get_log", "lines": lines})
            if resp.get("status") != "ok":
                return {"status": "error", "message": str(resp.get("message", resp))}
            return {"status": "ok", "lines": resp["lines"]}

        if cmd == "get_attention":
            getter = getattr(self._scheduler, "get_attention_snapshot", None)
            if getter is None:
                return {"status": "error", "message": "scheduler has no attention maps"}
            return {"status": "ok", "attention": getter()}

        return {"status": "error", "message": f"unknown cmd: {cmd}"}

    # ------------------------------------------------------------------
    # Server plumbing
    # ------------------------------------------------------------------
    def _ws_handler(self, conn):
        logger.info("Control client connected: %s", conn.remote_address)
        try:
            while True:
                raw = conn.recv()
                try:
                    request = json.loads(raw)
                    response = self._handle(request)
                except Exception as e:  # bad request must not kill the connection
                    logger.exception("Control request failed")
                    response = {"status": "error", "message": str(e)}
                if isinstance(request, dict) and "id" in request:
                    response["id"] = request["id"]
                conn.send(json.dumps(response))
        except Exception as e:
            logger.info("Control client disconnected: %s", e)

    def _process_request(self, conn, request):
        """Serve the static operator page for plain (non-WS) HTTP GETs."""
        if "websocket" in request.headers.get("Upgrade", "").lower():
            return None  # continue the WebSocket handshake
        import http
        path = request.path.split("?")[0]
        if path in ("/", "/index.html"):
            page = _STATIC_DIR / "control.html"
            resp = conn.respond(http.HTTPStatus.OK, page.read_text(encoding="utf-8"))
            del resp.headers["Content-Type"]
            resp.headers["Content-Type"] = "text/html; charset=utf-8"
            return resp
        return conn.respond(http.HTTPStatus.NOT_FOUND, "not found\n")

    def start(self):
        import websockets.sync.server

        self._server = websockets.sync.server.serve(
            self._ws_handler,
            self._host,
            self._port,
            compression=None,
            process_request=self._process_request,
        )
        self._thread = threading.Thread(
            target=self._server.serve_forever, name="control-server", daemon=True
        )
        self._thread.start()
        logger.info(
            "Control UI: http://%s:%d/",
            self._host if self._host != "0.0.0.0" else "<this-host>",
            self._port,
        )

    def stop(self):
        if self._server is not None:
            self._server.shutdown()
            self._server = None
