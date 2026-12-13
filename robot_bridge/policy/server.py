"""Policy server — generic request-response server wrapping a backend.

Commands (explicit ``cmd`` required; anything else is an error):

* ``{"cmd": "infer", ...obs...}`` -> ``backend.infer(obs)`` result.
* ``{"cmd": "get_metadata"}`` -> checkpoint metadata for scheduler
  auto-configuration.
* ``{"cmd": "get_log", "lines": int?}`` -> recent server log lines.

The server is stateless and contains no business logic; it works with
any ``PolicyBackend``.  Policy-specific logic lives in the backend.
"""


import logging
from threading import Lock
from typing import Any, Dict

from robot_bridge.policy.backends.base import PolicyBackend
from robot_bridge.transport import WebSocketServer

logger = logging.getLogger(__name__)


_BACKENDS = {
    "openpi": "robot_bridge.policy.backends.openpi:OpenPiBackend",
    "mock": "robot_bridge.policy.backends.mock:MockPolicyBackend",
    "move": "robot_bridge.policy.backends.move:MovePolicyBackend",
}


def create_backend(config: Dict[str, Any]) -> PolicyBackend:
    """Instantiate a policy backend from a config dict.

    Args:
        config: Config dict with ``backend`` (name) and ``params`` (dict).

    Returns:
        A ``PolicyBackend`` instance.
    """
    name = config["backend"]
    params = config.get("params", {})

    if name not in _BACKENDS:
        raise ValueError(f"Unknown backend: {name}")

    module_path, cls_name = _BACKENDS[name].split(":")
    import importlib
    module = importlib.import_module(module_path)
    cls = getattr(module, cls_name)
    return cls(params)


def create_policy_server(
    backend: PolicyBackend,
    host: str = "0.0.0.0",
    port: int = 8000,
) -> WebSocketServer:
    """Create a policy server with the given backend.

    Args:
        backend: Any implementation of ``PolicyBackend``.
        host: Listen address.
        port: Listen port.
    """

    infer_lock = Lock()

    def handler(request: Dict[str, Any]) -> Dict[str, Any]:
        try:
            cmd = request.get("cmd")
            if cmd == "get_metadata":
                return {"status": "ok", "metadata": backend.get_metadata()}
            if cmd == "get_log":
                from robot_bridge.utils.logging import get_recent_logs
                return {"status": "ok", "lines": get_recent_logs(request.get("lines", 200))}
            if cmd == "infer":
                obs = {k: v for k, v in request.items() if k != "cmd"}
                with infer_lock:
                    result = backend.infer(obs)
                # New dict — don't mutate what the backend returned.
                return {**result, "status": "ok"}
            if cmd == "infer_batch":
                infer_batch = getattr(backend, "infer_batch", None)
                if infer_batch is None:
                    return {"status": "error", "message": "Backend does not support batched inference"}
                with infer_lock:
                    actions = infer_batch(request["observations"])
                return {"status": "ok", "actions": actions}
            return {"status": "error", "message": f"Unknown cmd: {cmd}"}
        except Exception as e:
            logger.exception("Handler error")
            return {"status": "error", "message": str(e)}

    # A rollout can spend minutes loading or stepping a large simulation batch.
    return WebSocketServer(handler, host=host, port=port, ping_timeout=900.)


def create_policy_server_from_config(
    config: Dict[str, Any],
    host: str = "0.0.0.0",
    port: int = 8000,
) -> WebSocketServer:
    """Create a policy server from a config dict.

    Args:
        config: Config dict with ``backend`` (name) and ``params`` (dict).
        host: Listen address.
        port: Listen port.
    """
    backend = create_backend(config)
    return create_policy_server(backend, host=host, port=port)
