"""tmux 会话 —— 状态、启动、停止、抓 pane。

启动器没有子进程：三个服务在 tmux 会话里常驻，所以启动器重启不影响它们，
会话已存在时（不论谁起的）启动器接管。状态从两个可观测量推出：

===============  ==========================  =========================
会话             监听端口                    状态
===============  ==========================  =========================
不存在           —                           ``idle``
存在             正在监听                    ``running``
存在             不通，pane 含 exited 标记    ``error``
存在             不通                        ``starting``（超时判 error）
===============  ==========================  =========================

端口被非 RB 进程占着时会话查不到 → ``idle``；点启动后新起的 server 会
EADDRINUSE 退出 → pane 里就是那条报错，走和别的启动失败完全一样的路径。

``tmux ls`` 与 ``ss -ltn`` 按**机器**用一次 SSH 查完；多个服务配置到同一机器时
自动共用一次调用。这里只读取内核监听表，不连接服务端口，所以不会在 WebSocket
服务端制造 ``connection closed``；``capture-pane`` 只在服务没就绪时抓。
"""

import logging
import subprocess
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Set

from robot_bridge.launcher import services as services_mod
from robot_bridge.launcher import ssh as ssh_mod

logger = logging.getLogger(__name__)

IDLE, STARTING, RUNNING, STOPPING, ERROR = (
    "idle", "starting", "running", "stopping", "error")
LIVE_STATES = (STARTING, RUNNING, STOPPING)


@dataclass(frozen=True)
class Endpoint:
    """服务所在机器的 SSH 目标（可以是 ``~/.ssh/config`` 别名）。"""

    ssh: str


# _tmux_run.sh 在命令退出后留下的标记，失败输出因此留在会话里
EXITED_MARKER = "[process exited"
PANE_LINES = 200


@dataclass(frozen=True)
class HostState:
    """一次 SSH 取得的一台机器的 tmux 会话与 TCP 监听端口。"""

    sessions: Set[str]
    listening_ports: Set[int]


def inspect_host(target: str, home=None, timeout: float = 20.0) -> HostState:
    """被动读取目标机状态，不向任何业务端口发起连接。"""
    command = ("tmux list-sessions -F 'S #{session_name}' 2>/dev/null || true; "
               "ss -H -ltn 2>/dev/null")
    proc = ssh_mod.run(target, command, home=home, timeout=timeout)
    if proc.returncode != 0:
        raise ssh_mod.SshError(f"查不了 {target} 的会话与监听端口："
                               f"{(proc.stderr or '').strip()}")

    sessions: Set[str] = set()
    ports: Set[int] = set()
    for raw in proc.stdout.splitlines():
        line = raw.strip()
        if line.startswith("S "):
            session = line[2:].strip()
            if session:
                sessions.add(session)
            continue
        fields = line.split()
        if len(fields) < 4:
            continue
        _address, separator, port = fields[3].rpartition(":")
        if separator and port.isdigit():
            ports.add(int(port))
    return HostState(sessions=sessions, listening_ports=ports)


def list_sessions(target: str, home=None, timeout: float = 20.0) -> Set[str]:
    """目标机上现有的 tmux 会话名。

    ``|| true`` 把"tmux 没在跑"变成 rc=0 的空输出——它是个正常状态，而 tmux 对它的
    措辞随版本和 socket 路径变（"no server running on …"、"error connecting to …"），
    不值得去匹配。于是 rc≠0 只剩一种含义：**ssh 本身没连上**，那个要报出来。
    """
    proc = ssh_mod.run(target, "tmux list-sessions -F '#{session_name}' 2>/dev/null || true",
                       home=home, timeout=timeout)
    if proc.returncode != 0:
        raise ssh_mod.SshError(f"连不上 {target}：{(proc.stderr or '').strip()}")
    return {line.strip() for line in proc.stdout.splitlines() if line.strip()}


def capture_pane(target: str, session: str, lines: int = PANE_LINES,
                 home=None, timeout: float = 20.0) -> List[str]:
    """抓会话里的输出 —— 与工程师 tmux attach 进去看到的是同一屏。"""
    proc = ssh_mod.run(
        target, f"tmux capture-pane -p -S -{int(lines)} -t {session}",
        home=home, timeout=timeout)
    if proc.returncode != 0:
        return []
    out = [ln.rstrip("\r") for ln in proc.stdout.splitlines()]
    while out and not out[-1].strip():
        out.pop()
    return out


def has_exited(pane: Sequence[str]) -> bool:
    return any(EXITED_MARKER in line for line in pane)


def start(service, target: str, env: Dict[str, str], repo_root,
          home=None, timeout: float = 60.0) -> str:
    """调 run_*.sh 起会话（detached）。会话已存在时脚本自己就是 no-op。"""
    argv = ["bash", service.script_path, *service.args]
    child_env = dict(env)
    child_env["RB_TMUX_DETACHED"] = "1"
    child_env["RB_SSH_OPTS"] = " ".join(ssh_mod.options(home))
    child_env[service.ssh_var] = target

    logger.info("启动 %s（会话 %s，目标 %s）", service.label, service.session, target)
    proc = subprocess.run(argv, cwd=str(repo_root), capture_output=True,
                          text=True, timeout=timeout,
                          env={**_base_env(), **child_env})
    output = (proc.stdout or "") + (proc.stderr or "")
    if proc.returncode != 0:
        raise ssh_mod.SshError(
            f"启动 {service.label} 失败（{service.script} 返回 "
            f"{proc.returncode}）：\n{output.strip()}")
    return output


def send_interrupt(service, target: str, home=None) -> None:
    """向 pane 发 Ctrl-C —— 与手工在 tmux 里停服务是同一条清理路径。"""
    ssh_mod.run(target, f"tmux send-keys -t {service.session} C-c", home=home)


def kill_session(service, target: str, home=None) -> None:
    ssh_mod.run(target, f"tmux kill-session -t {service.session}", home=home)


def _base_env() -> Dict[str, str]:
    """给 run_*.sh 的最小环境（PATH/HOME 等），不带本进程的 RB_*。

    启动器自己的 RB_* 是开机那一刻的快照（systemd 拉起），一律不传——
    要用的值都从设置文件解析后显式传入。
    """
    import os
    return {k: v for k, v in os.environ.items() if not k.startswith("RB_")}


# ----------------------------------------------------------------------
# 状态
# ----------------------------------------------------------------------
@dataclass
class ServiceStatus:
    name: str
    label: str
    session: str
    port: int
    remote: bool
    target: Optional[str] = None
    state: str = IDLE
    since: Optional[float] = None      # 进入当前状态的时刻
    message: str = ""
    pane: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, object]:
        return {
            "name": self.name, "label": self.label, "session": self.session,
            "port": self.port, "location": self.target,
            "target": self.target, "state": self.state, "since": self.since,
            "message": self.message, "pane_tail": self.pane,
        }


class SessionMonitor:
    """三个服务的状态与动作。

    动作（启动/停止/重启/关闭）都在一把锁里串行化，并且在动作前后立刻刷新状态，
    所以页面不会看到"点了没反应"的窗口。每轮刷新按机器用一次 SSH 同时读取
    tmux 会话与内核监听表；``starting``/``stopping`` 期间页面 status 会继续推动
    检查，进入稳定状态后 Launcher 不再轮询。
    """

    def __init__(self, repo_root, targets: Callable[[], Dict[str, "Endpoint"]],
                 ready_timeout_s: float = 30.0, home=None,
                 session_interval: float = 5.0,
                 graceful_timeout_s: float = 180.0, kill_grace_s: float = 5.0,
                 clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep):
        self._repo_root = repo_root
        self._targets = targets
        self._ready_timeout = ready_timeout_s
        self._home = home
        self._session_interval = session_interval
        self._graceful_timeout = graceful_timeout_s
        self._kill_grace = kill_grace_s
        self._clock = clock
        self._sleep = sleep

        self._lock = threading.RLock()
        self._endpoints: Dict[str, Endpoint] = {}
        self._statuses: Dict[str, ServiceStatus] = {
            s.name: ServiceStatus(name=s.name, label=s.label, session=s.session,
                                  port=s.port, remote=s.remote)
            for s in services_mod.SERVICES
        }
        self._sessions: Dict[str, Set[str]] = {}     # target → 会话名集合
        self._listening_ports: Dict[str, Set[int]] = {}
        self._last_session_poll = 0.0
        self._stopping: Set[str] = set()

    # ------------------------------------------------------------------
    def snapshot(self) -> List[Dict[str, object]]:
        with self._lock:
            return [self._statuses[s.name].as_dict() for s in services_mod.SERVICES]

    def state_of(self, name: str) -> str:
        with self._lock:
            return self._statuses[name].state

    # ------------------------------------------------------------------
    # 轮询
    # ------------------------------------------------------------------
    def poll(self, force_sessions: bool = False) -> None:
        """按需跑一轮状态刷新；启动等待与显式刷新会调用它。"""
        try:
            targets = self._targets()
        except Exception as e:              # 设置不完整/文件读不了
            with self._lock:
                for st in self._statuses.values():
                    st.target = None
                    st.message = str(e)
            return

        now = self._clock()
        refresh_sessions = (force_sessions
                            or now - self._last_session_poll >= self._session_interval)
        if refresh_sessions:
            self._refresh_hosts(targets)
            self._last_session_poll = now

        for service in services_mod.SERVICES:
            endpoint = targets.get(service.name)
            with self._lock:
                self._endpoints[service.name] = endpoint
                self._statuses[service.name].target = endpoint.ssh if endpoint else None
            if endpoint is None:
                self._set_state(service.name, IDLE, f"还没设置{service.label}机地址")
                continue
            self._evaluate(service, endpoint, refresh_sessions)

    def _refresh_hosts(self, targets: Dict[str, "Endpoint"]) -> None:
        """按机器用一次 SSH 查会话和监听端口。"""
        sessions: Dict[str, Set[str]] = {}
        listening_ports: Dict[str, Set[int]] = {}
        for target in {e.ssh for e in targets.values() if e}:
            try:
                state = inspect_host(target, home=self._home)
                sessions[target] = state.sessions
                listening_ports[target] = state.listening_ports
            except ssh_mod.SshError as e:
                logger.debug("查 %s 的状态失败：%s", target, e)
                sessions[target] = self._sessions.get(target, set())
                listening_ports[target] = self._listening_ports.get(target, set())
        self._sessions = sessions
        self._listening_ports = listening_ports

    def _evaluate(self, service, endpoint: "Endpoint", refreshed: bool) -> None:
        target = endpoint.ssh
        exists = service.session in self._sessions.get(target, set())
        if not exists:
            with self._lock:
                if service.name in self._stopping:
                    self._stopping.discard(service.name)
            self._set_state(service.name, IDLE)
            return

        if service.port in self._listening_ports.get(target, set()):
            with self._lock:
                if service.name in self._stopping:
                    return          # 正在停，别报回 running
            self._set_state(service.name, RUNNING)
            return

        with self._lock:
            if service.name in self._stopping:
                self._set_state(service.name, STOPPING)
                return
            st = self._statuses[service.name]
            elapsed = self._clock() - (st.since or self._clock())
            was = st.state

        # 端口不通才抓 pane：running 的稳态不产生任何 ssh
        pane = capture_pane(target, service.session, home=self._home) if refreshed \
            else self._statuses[service.name].pane
        if has_exited(pane):
            self._set_state(service.name, ERROR, "进程已退出", pane)
        elif was in (STARTING, IDLE) and elapsed > self._ready_timeout:
            self._set_state(service.name, ERROR,
                            f"起了 {elapsed:.0f}s 还没就绪（端口 {service.port} 不通）",
                            pane)
        else:
            self._set_state(service.name, STARTING, pane=pane)

    def _set_state(self, name: str, state: str, message: str = "",
                   pane: Optional[List[str]] = None) -> None:
        with self._lock:
            st = self._statuses[name]
            if st.state != state:
                st.since = self._clock()
                logger.info("%s: %s → %s%s", st.label, st.state, state,
                            f"（{message}）" if message else "")
            st.state = state
            st.message = message
            if pane is not None:
                st.pane = pane
            if state in (IDLE, RUNNING):
                st.pane = []

    # ------------------------------------------------------------------
    # 动作
    # ------------------------------------------------------------------
    def start(self, name: str, env: Dict[str, str]) -> str:
        service = services_mod.get(name)
        with self._lock:
            st = self._statuses[name]
            if st.state in (STARTING, STOPPING):
                raise ssh_mod.SshError(f"{st.label}正在{'启动' if st.state == STARTING else '停止'}中")
            if st.state == RUNNING:
                return "already running"
            endpoint = self._endpoints.get(name)
        if not endpoint:
            raise ssh_mod.SshError(f"还没设置{service.label}机地址")
        output = start(service, endpoint.ssh, env, self._repo_root, home=self._home)
        self._set_state(name, STARTING)
        self.poll(force_sessions=True)
        return output

    def stop(self, name: str) -> None:
        """Ctrl-C → 等进程真的退出 → kill-session。

        **完成信号是 pane 里的 ``[process exited``**，不是端口关掉：
        ``WebSocketServer.serve_forever`` 自己 catch 了 ``KeyboardInterrupt``
        并立刻关监听端口（``transport/websocket.py``），而 ``controller.shutdown()``
        ——停录制（往 recorder 容器发 SIGINT）、把 episode 打成 tar——是之后才在
        ``run_robot_server.py`` 的 ``finally`` 里跑的。按端口判会在 ~1s 就以为停完了，
        然后 kill-session 把收尾拦腰砍断；最坏情况砍在"给容器发 SIGINT"之前，
        那个 ``ros2 bag record`` 就再也没人停，一直写到磁盘满。
        """
        service = services_mod.get(name)
        with self._lock:
            st = self._statuses[name]
            if st.state == IDLE:
                return
            if st.state == STOPPING:
                raise ssh_mod.SshError(f"{st.label}正在停止中")
            endpoint = self._endpoints.get(name)
            self._stopping.add(name)
        self._set_state(name, STOPPING)
        try:
            send_interrupt(service, endpoint.ssh, home=self._home)
            if not self._wait_exited(service, endpoint):
                logger.warning("%s 收到 Ctrl-C 后 %.0fs 仍没退出，kill-session",
                               service.label, self._graceful_timeout)
            kill_session(service, endpoint.ssh, home=self._home)
            self._wait_port_closed(endpoint, service.port, self._kill_grace)
        finally:
            with self._lock:
                self._stopping.discard(name)
        self.poll(force_sessions=True)

    def kill(self, name: str) -> None:
        """关闭红卡 = 直接删会话（进程早就死了）。"""
        service = services_mod.get(name)
        with self._lock:
            endpoint = self._endpoints.get(name)
        if endpoint:
            kill_session(service, endpoint.ssh, home=self._home)
        self.poll(force_sessions=True)

    def restart(self, name: str, env: Dict[str, str]) -> str:
        self.stop(name)
        return self.start(name, env)

    def capture(self, name: str, lines: int = PANE_LINES) -> List[str]:
        service = services_mod.get(name)
        with self._lock:
            endpoint = self._endpoints.get(name)
        if not endpoint:
            return []
        return capture_pane(endpoint.ssh, service.session, lines=lines,
                            home=self._home)

    def _wait_exited(self, service, endpoint: "Endpoint",
                     step: float = 2.0) -> bool:
        """等 pane 打出 ``[process exited`` —— 那才是收尾跑完。

        会话自己没了也算（有人手工 kill 掉了）。轮询间隔 2s：每次一个 ssh，
        只在停止期间发生。
        """
        deadline = self._clock() + self._graceful_timeout
        while True:
            pane = capture_pane(endpoint.ssh, service.session, home=self._home)
            if has_exited(pane):
                return True
            if not pane and service.session not in list_sessions(
                    endpoint.ssh, home=self._home):
                return True
            if self._clock() >= deadline:
                return False
            self._sleep(step)

    def _wait_port_closed(self, endpoint: "Endpoint", port: int, timeout: float,
                          step: float = 0.5) -> bool:
        deadline = self._clock() + timeout
        while True:
            try:
                state = inspect_host(endpoint.ssh, home=self._home)
                if port not in state.listening_ports:
                    return True
            except ssh_mod.SshError as e:
                logger.debug("等 %s:%d 关闭时查状态失败：%s",
                             endpoint.ssh, port, e)
            if self._clock() >= deadline:
                return False
            self._sleep(step)
