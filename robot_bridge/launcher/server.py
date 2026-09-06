"""启动器控制面 —— JSON WebSocket API + 操作页面。

与 ``policy_manager/server.py`` 同构：一个端口发静态页（HTTP GET）+ JSON WS，
``{"id", "cmd", ...} → {"id", "status", ...}``，``handle_`` 前缀方法即全部命令面。

编排（一键启动）在后台线程里跑，进度进 ``status`` 快照，页面读取快照就能看到。
服务状态只在启动等待、操作动作和显式刷新时检查，不做常驻心跳。
互斥规则在这里强制，UI 的按钮禁用只是提示。
"""

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from robot_bridge.launcher import probe as probe_mod
from robot_bridge.launcher import services as services_mod
from robot_bridge.launcher import session as session_mod
from robot_bridge.launcher import settings as settings_mod
from robot_bridge.launcher import ssh as ssh_mod

logger = logging.getLogger(__name__)

_STATIC_DIR = Path(__file__).parent / "static"
_REPO_ROOT = Path(__file__).resolve().parents[2]

# 一键启动的五步（页面按序显示）
FLOW_STEPS = ("检查设置", "检查推理服务", "启动主臂与从臂", "启动调度", "完成")


class Launcher:
    """控制面背后的业务逻辑（与传输无关）。"""

    def __init__(self, config: Optional[Dict[str, Any]] = None,
                 repo_root: Optional[Path] = None, home: Optional[Path] = None,
                 monitor: Optional[session_mod.SessionMonitor] = None,
                 policy_metadata: Optional[Callable[[str], Dict[str, Any]]] = None,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        config = config or {}
        self._home = home
        self._repo_root = Path(repo_root or _REPO_ROOT)
        self._ready_timeout = float(config.get("ready_timeout_s", 30))
        self._clock = clock
        self._sleep = sleep
        self._policy_metadata = policy_metadata or probe_mod.policy_metadata

        self._monitor = monitor or session_mod.SessionMonitor(
            repo_root=self._repo_root, targets=self._targets,
            ready_timeout_s=self._ready_timeout, home=home)

        self._lock = threading.RLock()
        self._settings_error: Optional[str] = None
        self._ssh_probe: Dict[str, Any] = {}
        self._policy: Dict[str, Any] = {"url": None, "reachable": False,
                                        "model": None, "metadata": {},
                                        "message": "", "checked_at": None}
        self._scheduler_host: Optional[str] = None
        self._pending_restart = False
        self._flow: Dict[str, Any] = {"running": False, "step": 0,
                                      "steps": list(FLOW_STEPS), "message": "",
                                      "failed": False}
        self._flow_thread: Optional[threading.Thread] = None

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------
    def start(self) -> None:
        """启动时取一次现场快照；之后不创建常驻探活线程。"""
        self.poll()

    def shutdown(self) -> None:
        """启动器退出 —— **不动三个服务**，它们在 tmux 里常驻。"""
        pass

    def poll(self) -> None:
        settings = self._read_settings()
        self._monitor.poll(force_sessions=True)
        self._sync_policy_settings(settings)
        self._sync_scheduler_settings(settings)
        with self._lock:
            if all(s["state"] == session_mod.IDLE for s in self._monitor.snapshot()):
                self._pending_restart = False

    def _read_settings(self) -> Optional[settings_mod.Settings]:
        try:
            settings = settings_mod.read(self._home)
        except settings_mod.SettingsError as e:
            with self._lock:
                self._settings_error = str(e)
            return None
        with self._lock:
            self._settings_error = None
        return settings

    def _targets(self) -> Dict[str, Optional[session_mod.Endpoint]]:
        """每个服务所在机器；状态通过这些机器的 SSH 被动读取。"""
        settings = settings_mod.read(self._home)
        return {
            name: (session_mod.Endpoint(ssh=target) if target else None)
            for name, target in self._effective_ssh_targets(settings).items()
        }

    def _effective_ssh_targets(self, settings) -> Dict[str, Optional[str]]:
        """Configured targets, with localhost fallbacks for old deployments."""
        local = services_mod.local_target()
        return {
            "master": settings.value("RB_MASTER_SSH") or local,
            "robot": settings.value("RB_ROBOT_SSH"),
            "scheduler": settings.value("RB_SCHEDULER_SSH") or local,
        }

    def _sync_scheduler_settings(self, settings) -> None:
        if settings is None:
            with self._lock:
                self._scheduler_host = None
            return
        target = self._effective_ssh_targets(settings)["scheduler"]
        try:
            host = settings_mod.ssh_host(target) if target else None
        except settings_mod.SettingsError:
            host = None
        # A browser must use the launcher's visible hostname rather than its
        # own 127.0.0.1 when scheduler uses the backward-compatible local target.
        if host in ("127.0.0.1", "localhost", "::1"):
            host = None
        with self._lock:
            self._scheduler_host = host

    def _sync_policy_settings(self, settings) -> None:
        """同步配置到快照，不为探活连接推理服务。

        推理服务只在点[测试]或一键启动时通过 ``get_metadata`` 检查一次。
        """
        url = settings.value("RB_POLICY_URL") if settings else None
        with self._lock:
            previous = self._policy
            if not url:
                self._policy = {"url": None, "reachable": False, "model": None,
                                "metadata": {}, "message": "还没设置推理服务地址",
                                "checked_at": self._clock()}
                return
            if previous.get("url") == url:
                return
            self._policy = {"url": url, "reachable": False, "model": None,
                            "metadata": {}, "message": "尚未检查",
                            "checked_at": None}

    def refresh_policy(self, url: Optional[str] = None) -> Dict[str, Any]:
        """取一次 get_metadata（点[测试]或一键启动时）。"""
        if url is None:
            settings = self._read_settings()
            url = settings.value("RB_POLICY_URL") if settings else None
        if not url:
            raise ValueError("还没设置推理服务地址")
        info = self._policy_metadata(url)
        with self._lock:
            self._policy = {"url": url, "checked_at": self._clock(), **info}
            return dict(self._policy)

    # ------------------------------------------------------------------
    # 分发
    # ------------------------------------------------------------------
    def handle(self, request: Dict[str, Any]) -> Dict[str, Any]:
        cmd = request.get("cmd")
        handler = getattr(self, f"handle_{cmd}", None) if isinstance(cmd, str) else None
        if handler is None or not cmd or cmd.startswith("_"):
            return {"status": "error", "message": f"unknown cmd: {cmd}"}
        try:
            return handler(request)
        except (ValueError, KeyError, RuntimeError) as e:
            return {"status": "error", "message": str(e)}

    # ------------------------------------------------------------------
    # 命令面
    # ------------------------------------------------------------------
    def handle_status(self, request: Dict[str, Any]) -> Dict[str, Any]:
        services = self._monitor.snapshot()
        # A single-service start checks readiness once immediately after
        # creating its tmux session. The TCP listener commonly appears a
        # fraction of a second later. Keep advancing only transitional states
        # while the page polls; stable snapshots create no background SSH.
        if any(
            service["state"] in (session_mod.STARTING, session_mod.STOPPING)
            for service in services
        ):
            self._monitor.poll()
            services = self._monitor.snapshot()
        with self._lock:
            state = {
                "services": services,
                "policy": dict(self._policy),
                "settings": self._settings_snapshot(),
                "settings_error": self._settings_error,
                "ssh": dict(self._ssh_probe),
                "system": _system_state(services, self._flow),
                "flow": dict(self._flow),
                "pending_restart": self._pending_restart,
                "control_port": services_mod.CONTROL_PORT,
                "policy_manager_port": int(os.environ.get(
                    "RB_POLICY_MANAGER_PORT", services_mod.POLICY_MANAGER_PORT)),
                "scheduler_host": self._scheduler_host,
                "now": time.time(),
                # 服务的 since 用的是单调时钟，页面算时长要跟它同源
                "now_mono": self._clock(),
            }
        return {"status": "ok", "state": state}

    def handle_refresh_status(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """操作者显式刷新服务状态；只读 SSH 状态，不连接业务端口。"""
        self.poll()
        return {"status": "ok"}

    def handle_start_service(self, request: Dict[str, Any]) -> Dict[str, Any]:
        name = self._service_name(request)
        self._monitor.start(name, self._launch_env())
        return {"status": "ok"}

    def handle_stop_service(self, request: Dict[str, Any]) -> Dict[str, Any]:
        self._monitor.stop(self._service_name(request))
        return {"status": "ok"}

    def handle_restart_service(self, request: Dict[str, Any]) -> Dict[str, Any]:
        name = self._service_name(request)
        self._monitor.restart(name, self._launch_env())
        return {"status": "ok"}

    def handle_kill_session(self, request: Dict[str, Any]) -> Dict[str, Any]:
        self._monitor.kill(self._service_name(request))
        return {"status": "ok"}

    def handle_start_all(self, request: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self._flow["running"]:
                raise RuntimeError("正在启动中")
            self._flow = {"running": True, "step": 0, "steps": list(FLOW_STEPS),
                          "message": "", "failed": False}
            self._flow_thread = threading.Thread(target=self._run_flow,
                                                 name="launcher-start-all",
                                                 daemon=True)
            self._flow_thread.start()
        return {"status": "ok"}

    def handle_stop_all(self, request: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if self._flow["running"]:
                raise RuntimeError("正在启动中，先等它结束")
        # 反序：scheduler 退出时要做 stop_state_push 等清理，先杀它下面的服务
        # 会让这些清理对着已死的连接超时
        for service in reversed(services_mod.SERVICES):
            self._monitor.stop(service.name)
        return {"status": "ok"}

    def handle_save_settings(self, request: Dict[str, Any]) -> Dict[str, Any]:
        values = request.get("values") or {}
        current = settings_mod.read(self._home)
        effective = self._effective_ssh_targets(current)
        master_ssh = values.get("master_ssh") or effective["master"]
        robot_ssh = values.get("robot_ssh")
        scheduler_ssh = values.get("scheduler_ssh") or effective["scheduler"]
        policy_url = values.get("policy_url")
        if not master_ssh or not robot_ssh or not scheduler_ssh or not policy_url:
            raise ValueError("主臂机、从臂机、调度机与推理服务地址都要填")
        settings_mod.write(settings_mod.derive(
            master_ssh, robot_ssh, scheduler_ssh, policy_url,
        ), self._home)
        live = [s for s in self._monitor.snapshot() if s["state"] != session_mod.IDLE]
        with self._lock:
            self._pending_restart = bool(live)
            self._ssh_probe.clear()
        self.poll()
        return {"status": "ok", "pending_restart": bool(live)}

    def handle_test_ssh(self, request: Dict[str, Any]) -> Dict[str, Any]:
        target = self._ssh_target(request)
        result = ssh_mod.test_connection(target, home=self._home)
        entry = {"status": result.status, "message": result.message,
                 "target": target, "checked_at": self._clock()}
        with self._lock:
            self._ssh_probe[request.get("name", "robot")] = entry
        return {"status": "ok", "result": entry}

    def handle_authorize_ssh(self, request: Dict[str, Any]) -> Dict[str, Any]:
        target = self._ssh_target(request)
        password = request.get("password")
        if not password:
            raise ValueError("要填那台机器的登录密码")
        ssh_mod.authorize(target, password, home=self._home)
        return self.handle_test_ssh(request)

    def handle_forget_host_key(self, request: Dict[str, Any]) -> Dict[str, Any]:
        ssh_mod.forget_host_key(self._ssh_target(request), home=self._home)
        return self.handle_test_ssh(request)

    def handle_test_policy(self, request: Dict[str, Any]) -> Dict[str, Any]:
        return {"status": "ok", "result": self.refresh_policy(request.get("url"))}

    def handle_get_log(self, request: Dict[str, Any]) -> Dict[str, Any]:
        target = request.get("target", "launcher")
        lines = int(request.get("lines", session_mod.PANE_LINES))
        if target == "launcher":
            from robot_bridge.utils.logging import get_recent_logs
            return {"status": "ok", "lines": get_recent_logs(lines)}
        services_mod.get(target)
        return {"status": "ok", "lines": self._monitor.capture(target, lines)}

    # ------------------------------------------------------------------
    # 编排
    # ------------------------------------------------------------------
    def _run_flow(self) -> None:
        try:
            self._flow_step(0)
            env = self._launch_env()

            self._flow_step(1)
            info = self.refresh_policy()
            if not info.get("reachable"):
                raise RuntimeError(
                    "推理服务没有运行 —— 请到「模型管理」页面部署一个模型"
                    + (f"（{info.get('message')}）" if info.get("message") else ""))

            self._flow_step(2)
            self._start_wave(services_mod.FIRST_WAVE, env)

            self._flow_step(3)
            self._start_wave((services_mod.LAST,), env)

            self._flow_step(4, "全部就绪")
        except Exception as e:
            logger.warning("一键启动失败：%s", e)
            with self._lock:
                self._flow.update(running=False, failed=True, message=str(e))
            return
        with self._lock:
            self._flow.update(running=False, failed=False)

    def _flow_step(self, index: int, message: str = "") -> None:
        with self._lock:
            self._flow.update(step=index, message=message)
        logger.info("一键启动 [%d/%d] %s", index + 1, len(FLOW_STEPS),
                    FLOW_STEPS[index])

    def _start_wave(self, group, env: Dict[str, str]) -> None:
        """起一组服务并等它们就绪。已 running 的跳过（不重启）。"""
        pending = []
        for service in group:
            if self._monitor.state_of(service.name) == session_mod.RUNNING:
                continue
            self._monitor.start(service.name, env)
            pending.append(service)
        if not pending:
            return

        deadline = self._clock() + self._ready_timeout + 5
        while self._clock() < deadline:
            self._monitor.poll(force_sessions=True)
            states = {s.name: self._monitor.state_of(s.name) for s in pending}
            if any(state == session_mod.ERROR for state in states.values()):
                broken = [s for s in pending
                          if states[s.name] == session_mod.ERROR]
                raise RuntimeError(
                    "、".join(s.label for s in broken) + " 没起来（看卡片上的原始输出）")
            if all(state == session_mod.RUNNING for state in states.values()):
                return
            self._sleep(1.0)
        slow = [s.label for s in pending
                if self._monitor.state_of(s.name) != session_mod.RUNNING]
        raise RuntimeError("、".join(slow) + f" 超过 {self._ready_timeout:.0f}s 还没就绪")

    # ------------------------------------------------------------------
    # 辅助
    # ------------------------------------------------------------------
    def _service_name(self, request: Dict[str, Any]) -> str:
        return services_mod.get(request.get("name")).name

    def _ssh_target(self, request: Dict[str, Any]) -> str:
        name = request.get("name", "robot")
        if name not in ("master", "robot", "scheduler"):
            raise ValueError(f"没有这个 SSH 目标：{name}")
        labels = {"master": "主臂机", "robot": "从臂机", "scheduler": "调度机"}
        target = request.get("target")
        if target:
            return settings_mod.validate_ssh_target(target, labels[name])
        settings = settings_mod.read(self._home)
        saved = self._effective_ssh_targets(settings)[name]
        if not saved:
            raise ValueError(f"还没设置{labels[name]}地址")
        return saved

    def _launch_env(self) -> Dict[str, str]:
        settings = settings_mod.read(self._home)
        return services_mod.launch_env_from_settings(settings)

    def _settings_snapshot(self) -> Dict[str, Any]:
        try:
            settings = settings_mod.read(self._home)
        except settings_mod.SettingsError:
            return {}
        out: Dict[str, Any] = {}
        effective = self._effective_ssh_targets(settings)
        for key, entry in settings.entries.items():
            value = entry.value
            if value is None and key == "RB_MASTER_SSH":
                value = effective["master"]
            elif value is None and key == "RB_SCHEDULER_SSH":
                value = effective["scheduler"]
            out[key] = {"value": value, "editable": entry.editable,
                        "reason": entry.reason, "lines": entry.lines}
        out["readonly"] = dict(settings.others)
        out["path"] = str(settings.path)
        return out


def _system_state(services: List[Dict[str, Any]], flow: Dict[str, Any]) -> str:
    """页面顶部那一行的状态。"""
    states = {s["state"] for s in services}
    if session_mod.ERROR in states or flow.get("failed"):
        return session_mod.ERROR
    if flow.get("running") or session_mod.STARTING in states:
        return session_mod.STARTING
    if states == {session_mod.RUNNING}:
        return session_mod.RUNNING
    if states == {session_mod.IDLE}:
        return session_mod.IDLE
    return "partial"


class LauncherServer:
    """HTTP 页面 + JSON WebSocket，同一个端口（与 ControlServer 一样的管道）。"""

    def __init__(self, launcher: Launcher, host: str = "0.0.0.0",
                 port: int = 8200):
        self._launcher = launcher
        self._host = host
        self._port = port
        self._server = None
        self._thread: Optional[threading.Thread] = None

    def _ws_handler(self, conn):
        logger.info("页面已连接：%s", conn.remote_address)
        try:
            while True:
                raw = conn.recv()
                request = None
                try:
                    request = json.loads(raw)
                    response = self._launcher.handle(request)
                except Exception as e:   # 坏请求不该弄断连接
                    logger.exception("请求处理失败")
                    response = {"status": "error", "message": str(e)}
                if isinstance(request, dict) and "id" in request:
                    response["id"] = request["id"]
                conn.send(json.dumps(response))
        except Exception as e:
            logger.info("页面已断开：%s", e)

    def _process_request(self, conn, request):
        if "websocket" in request.headers.get("Upgrade", "").lower():
            return None  # 继续 WebSocket 握手
        import http
        path = request.path.split("?")[0]
        if path in ("/", "/index.html"):
            page = _STATIC_DIR / "launcher.html"
            resp = conn.respond(http.HTTPStatus.OK, page.read_text(encoding="utf-8"))
            del resp.headers["Content-Type"]
            resp.headers["Content-Type"] = "text/html; charset=utf-8"
            return resp
        return conn.respond(http.HTTPStatus.NOT_FOUND, "not found\n")

    def start(self) -> None:
        import websockets.sync.server

        self._server = websockets.sync.server.serve(
            self._ws_handler, self._host, self._port, compression=None,
            process_request=self._process_request,
        )
        self._thread = threading.Thread(target=self._server.serve_forever,
                                        name="launcher-server", daemon=True)
        self._thread.start()
        logger.info("启动器页面：http://%s:%d/",
                    self._host if self._host != "0.0.0.0" else "<this-host>",
                    self._port)

    def serve_forever(self) -> None:
        self.start()
        self._thread.join()

    def stop(self) -> None:
        if self._server is not None:
            self._server.shutdown()
            self._server = None
