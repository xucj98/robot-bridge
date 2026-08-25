"""推理服务模型信息。

Launcher 不再用短 TCP 连接探活；受管理服务的监听状态通过目标机上的 ``ss``
被动读取。推理服务只在操作者点[测试]或一键启动时取一次 ``get_metadata``。
"""

from typing import Any, Dict, Optional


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
