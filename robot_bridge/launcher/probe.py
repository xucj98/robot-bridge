"""探活 —— 服务端口的 TCP 连通性，以及推理服务的模型信息。

三个 server 都是先把控制器/调度器构造完再 ``serve_forever``，所以**端口开始监听
就等于真的可服务了**，一次 TCP connect 就够——不必发业务命令，对端日志里也就
没有每秒一条的连接噪音。

scheduler 尤其成立：三个 ``WebSocketClient`` 在 ``SchedulerBase.__init__`` 里就
eager connect（``scheduler/base.py``），控制端口在 ``run()`` → ``_startup()`` 里
才 bind，所以 8088 一开就意味着 policy/robot/master 都已连上。

推理服务不是启动器的会话，只能探：常规轮询用 TCP（无日志噪音），
``get_metadata``（能拿到模型名）只在页面打开、点[测试]、一键启动时各取一次。
"""

import logging
import socket
from typing import Any, Dict, Optional
from urllib.parse import urlparse

logger = logging.getLogger(__name__)


def port_open(host: str, port: int, timeout: float = 1.0) -> bool:
    try:
        with socket.create_connection((host, int(port)), timeout=timeout):
            return True
    except OSError:
        return False


def url_open(url: str, timeout: float = 1.0) -> bool:
    parsed = urlparse(url)
    if not parsed.hostname or not parsed.port:
        return False
    return port_open(parsed.hostname, parsed.port, timeout)


def policy_metadata(url: str, timeout: float = 5.0) -> Dict[str, Any]:
    """``get_metadata`` → 页面上的模型名与摘要。

    连不上/不支持都返回 ``reachable`` 为假的结构，不抛——它只是页面上的一行。
    """
    from robot_bridge.transport.websocket import WebSocketClient

    result: Dict[str, Any] = {"reachable": False, "metadata": {}, "model": None,
                              "message": ""}
    client = None
    try:
        client = WebSocketClient(url=url, timeout=timeout)
        resp = client.call({"cmd": "get_metadata"})
    except Exception as e:
        result["message"] = str(e)
        return result
    finally:
        if client is not None:
            try:
                client.close()
            except Exception:
                pass

    result["reachable"] = True
    if resp.get("status") != "ok":
        result["message"] = str(resp.get("message") or "推理服务不支持 get_metadata")
        return result
    meta = resp.get("metadata") or {}
    result["metadata"] = meta
    result["model"] = _model_name(meta)
    return result


def _model_name(meta: Dict[str, Any]) -> Optional[str]:
    """从 metadata 里挑一个能让操作者认出"是不是那个模型"的名字。"""
    for key in ("policy_dir", "checkpoint", "run_name", "name"):
        value = meta.get(key)
        if value:
            return str(value)
    return None
