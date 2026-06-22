"""Policy server — generic request-response server wrapping a backend.

Receives an obs dict, calls ``backend.infer(obs)``, returns the result.
The server is stateless and contains no business logic.

The server is generic: it works with any ``PolicyBackend``.
Policy-specific logic lives in the backend.
"""


import dataclasses
import logging
from typing import Any, Dict, Optional

from robot_bridge.policy.backends.base import PolicyBackend
from robot_bridge.transport.base import TransportServer
from robot_bridge.transport.websocket import WebSocketServer

logger = logging.getLogger(__name__)


@dataclasses.dataclass
class PolicyServerArgs:
    host: str = "0.0.0.0"
    port: int = 8000


def create_policy_server(
    backend: PolicyBackend,
    args: PolicyServerArgs,
) -> TransportServer:
    """Create a policy server with the given backend.

    Args:
        backend: Any implementation of ``PolicyBackend``.
        args: Server configuration (host, port).
    """

    def handler(request: Dict[str, Any]) -> Dict[str, Any]:
        # request is the obs dict directly: {images, state, prompt}
        try:
            result = backend.infer(request)
            return result
        except Exception as e:
            logger.exception("Inference failed")
            return {"error": str(e)}

    return WebSocketServer(handler, host=args.host, port=args.port)
