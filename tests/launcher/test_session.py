"""tmux 原语与状态机。

原语（``inspect_host`` / ``list_sessions`` / ``capture_pane`` / ``start``）
对真 tmux + 假 ssh 测；
状态机把这两个原语换掉，专测状态表与停止阶梯。
"""

import os
import subprocess
import time

import pytest

from robot_bridge.launcher import services as services_mod
from robot_bridge.launcher import session as sess
from robot_bridge.launcher import ssh as ssh_mod
from tests.launcher.conftest import REPO_ROOT

TARGET = "xr@172.16.12.118"


# ----------------------------------------------------------------------
# 原语（真 tmux + 假 ssh）
# ----------------------------------------------------------------------
@pytest.mark.usefixtures("tmux_env")
def test_list_sessions_empty_when_no_server(fake_ssh, tmp_path):
    """tmux 没在跑不是错误，是"什么都没启动"。"""
    assert sess.list_sessions(TARGET, home=tmp_path) == set()


def test_list_sessions_raises_when_ssh_fails(tmp_path, monkeypatch):
    """rc≠0 只剩一种含义：ssh 没连上 —— 这个要报出来。"""
    class Failed:
        returncode, stdout, stderr = 255, "", "ssh: connect to host … timed out"
    monkeypatch.setattr(ssh_mod, "run", lambda *a, **k: Failed())
    with pytest.raises(ssh_mod.SshError, match="连不上"):
        sess.list_sessions(TARGET, home=tmp_path)


def test_inspect_host_parses_sessions_and_ipv4_ipv6_listeners(tmp_path, monkeypatch):
    """会话和监听端口来自同一次 SSH，不需要连接任何业务端口。"""
    class Result:
        returncode, stderr = 0, ""
        stdout = ("S rb_master\nS rb_scheduler\n"
                  "LISTEN 0 128 127.0.0.1:9948 0.0.0.0:*\n"
                  "LISTEN 0 128 [::]:8088 [::]:*\n")

    seen = {}
    def run(target, command, **kwargs):
        seen.update(target=target, command=command)
        return Result()
    monkeypatch.setattr(ssh_mod, "run", run)

    state = sess.inspect_host(TARGET, home=tmp_path)
    assert state.sessions == {"rb_master", "rb_scheduler"}
    assert state.listening_ports == {9948, 8088}
    assert seen["target"] == TARGET
    assert "tmux list-sessions" in seen["command"] and "ss -H -ltn" in seen["command"]


@pytest.mark.usefixtures("tmux_env")
def test_list_sessions_and_capture(fake_ssh, tmp_path):
    subprocess.run(["tmux", "new-session", "-d", "-s", "rb_robot",
                    "bash -c 'echo hello-from-pane; sleep 30'"], check=True)
    assert "rb_robot" in sess.list_sessions(TARGET, home=tmp_path)

    for _ in range(50):
        pane = sess.capture_pane(TARGET, "rb_robot", home=tmp_path)
        if pane:
            break
        time.sleep(0.1)
    assert any("hello-from-pane" in line for line in pane)
    assert not sess.has_exited(pane)


@pytest.mark.usefixtures("tmux_env")
def test_capture_pane_of_missing_session_is_empty(fake_ssh, tmp_path):
    assert sess.capture_pane(TARGET, "rb_nope", home=tmp_path) == []


def test_has_exited():
    assert sess.has_exited(["boom", "[process exited — press Enter to close]"])
    assert not sess.has_exited(["still running"])


@pytest.mark.usefixtures("tmux_env")
def test_start_passes_flags_and_target(fake_ssh, tmp_path):
    """start() 调 run_*.sh，必须带上 detached 开关、ssh 选项和 ssh 目标。"""
    repo = tmp_path / "repo"
    (repo / "scripts" / "remote_server").mkdir(parents=True)
    (repo / "scripts" / "remote_server" / "run_fake.sh").write_text(
        "set -u\n"
        'printf "detached=%s\\n" "$RB_TMUX_DETACHED"\n'
        'printf "opts=%s\\n" "$RB_SSH_OPTS"\n'
        'printf "target=%s\\n" "$RB_ROBOT_SSH"\n'
        'printf "policy=%s\\n" "$RB_POLICY_URL"\n'
        'printf "args=%s\\n" "$*"\n')
    service = services_mod.Service(
        name="robot", label="从臂", session="rb_robot", script="run_fake.sh",
        port=9946, ssh_var="RB_ROBOT_SSH", remote=True, args=("some-config",))

    out = sess.start(service, TARGET, {"RB_POLICY_URL": "ws://1.2.3.4:8946"},
                     repo, home=tmp_path)

    assert "detached=1" in out
    assert f"target={TARGET}" in out
    assert "policy=ws://1.2.3.4:8946" in out
    assert "args=some-config" in out
    assert "IdentitiesOnly=yes" in out and "id_rb_launcher" in out


@pytest.mark.usefixtures("tmux_env")
def test_start_reports_script_failure(fake_ssh, tmp_path):
    repo = tmp_path / "repo"
    (repo / "scripts" / "remote_server").mkdir(parents=True)
    (repo / "scripts" / "remote_server" / "run_fake.sh").write_text(
        "echo 'boom from script' >&2\nexit 3\n")
    service = services_mod.Service(
        name="robot", label="从臂", session="rb_robot", script="run_fake.sh",
        port=9946, ssh_var="RB_ROBOT_SSH", remote=True)

    with pytest.raises(ssh_mod.SshError, match="boom from script"):
        sess.start(service, TARGET, {}, repo, home=tmp_path)


def test_start_does_not_leak_launcher_rb_vars(fake_ssh, tmp_path, monkeypatch):
    """启动器自己的 RB_*（开机快照）不能漏给 run_*.sh。"""
    monkeypatch.setenv("RB_POLICY_URL", "ws://stale:8946")
    repo = tmp_path / "repo"
    (repo / "scripts" / "remote_server").mkdir(parents=True)
    (repo / "scripts" / "remote_server" / "run_fake.sh").write_text(
        'printf "policy=%s\\n" "${RB_POLICY_URL:-unset}"\n')
    service = services_mod.Service(
        name="robot", label="从臂", session="rb_robot", script="run_fake.sh",
        port=9946, ssh_var="RB_ROBOT_SSH", remote=True)

    out = sess.start(service, TARGET, {}, repo, home=tmp_path)
    assert "policy=unset" in out


# ----------------------------------------------------------------------
# 状态机
# ----------------------------------------------------------------------
class FakeWorld:
    """替掉 tmux 原语：一组会话名 + 每个会话的 pane 内容 + 端口开关。"""

    def __init__(self):
        self.sessions = set()
        self.panes = {}
        self.open_ports = set()
        self.interrupts = []
        self.killed = []
        self.started = []
        self.inspected = []
        self.now = 1000.0

    # 原语
    def list_sessions(self, target, home=None, timeout=20.0):
        return set(self.sessions)

    def inspect_host(self, target, home=None, timeout=20.0):
        self.inspected.append(target)
        return sess.HostState(set(self.sessions), set(self.open_ports))

    def capture_pane(self, target, session, lines=200, home=None, timeout=20.0):
        return list(self.panes.get(session, []))

    def send_interrupt(self, service, target, home=None):
        self.interrupts.append(service.name)

    def kill_session(self, service, target, home=None):
        self.killed.append(service.name)
        self.sessions.discard(service.session)
        self.open_ports.discard(service.port)

    def start(self, service, target, env, repo_root, home=None, timeout=60.0):
        self.started.append(service.name)
        self.sessions.add(service.session)
        return "started"

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def world(monkeypatch):
    w = FakeWorld()
    for name in ("inspect_host", "list_sessions", "capture_pane", "send_interrupt",
                 "kill_session", "start"):
        monkeypatch.setattr(sess, name, getattr(w, name))
    return w


LOCAL = sess.Endpoint(ssh="xr@127.0.0.1")
ROBOT_EP = sess.Endpoint(ssh="jx-x1pro-369")


@pytest.fixture
def monitor(world, tmp_path):
    return sess.SessionMonitor(
        repo_root=tmp_path,
        targets=lambda: {"master": LOCAL, "robot": ROBOT_EP, "scheduler": LOCAL},
        ready_timeout_s=30.0, home=tmp_path,
        clock=world.clock, sleep=world.sleep)


def states(monitor):
    return {s["name"]: s["state"] for s in monitor.snapshot()}


def test_no_session_is_idle(monitor):
    monitor.poll()
    assert states(monitor) == {"master": "idle", "robot": "idle",
                               "scheduler": "idle"}


def test_session_plus_port_is_running(monitor, world):
    world.sessions.add("rb_robot")
    world.open_ports.add(9946)
    monitor.poll()
    assert states(monitor)["robot"] == "running"


def test_session_without_port_is_starting_then_times_out(monitor, world):
    world.sessions.add("rb_robot")
    monitor.poll()
    assert states(monitor)["robot"] == "starting"

    world.now += 31.0
    monitor.poll(force_sessions=True)
    snapshot = {s["name"]: s for s in monitor.snapshot()}["robot"]
    assert snapshot["state"] == "error"
    assert "还没就绪" in snapshot["message"]


def test_exited_pane_is_error_with_output(monitor, world):
    world.sessions.add("rb_robot")
    world.panes["rb_robot"] = [
        "Stream worker: connecting to x2://127.0.0.1:50051",
        "RuntimeError: Stream worker did not become ready within 30s",
        "[process exited — press Enter to close the session]",
    ]
    monitor.poll()
    snapshot = {s["name"]: s for s in monitor.snapshot()}["robot"]
    assert snapshot["state"] == "error"
    # 原始输出整段带回来，不只是最后一行
    assert any("Stream worker: connecting" in ln for ln in snapshot["pane_tail"])


def test_external_process_on_the_port_is_still_idle(monitor, world):
    """端口被别的进程占着但没有我们的会话 → 未启动。

    点启动后新起的 server 会 EADDRINUSE 退出，走和别的启动失败一样的路径。
    """
    world.open_ports.add(9946)
    monitor.poll()
    assert states(monitor)["robot"] == "idle"


def test_running_state_carries_no_pane(monitor, world):
    world.sessions.add("rb_robot")
    world.panes["rb_robot"] = ["noise"]
    world.open_ports.add(9946)
    monitor.poll()
    assert {s["name"]: s for s in monitor.snapshot()}["robot"]["pane_tail"] == []


def test_start_is_noop_when_running(monitor, world):
    world.sessions.add("rb_robot")
    world.open_ports.add(9946)
    monitor.poll()
    assert monitor.start("robot", {}) == "already running"
    assert world.started == []


def test_start_then_running(monitor, world):
    monitor.poll()
    monitor.start("robot", {})
    assert world.started == ["robot"]
    assert states(monitor)["robot"] == "starting"

    world.open_ports.add(9946)
    monitor.poll(force_sessions=True)
    assert states(monitor)["robot"] == "running"


def test_stop_ctrl_c_then_kill_session(monitor, world):
    world.sessions.add("rb_robot")
    world.open_ports.add(9946)
    monitor.poll()

    # 端口一直不释放 → 阶梯升级到 kill-session
    monitor.stop("robot")
    assert world.interrupts == ["robot"]
    assert world.killed == ["robot"]
    assert states(monitor)["robot"] == "idle"


def make_monitor(world, tmp_path, **kw):
    return sess.SessionMonitor(
        repo_root=tmp_path,
        targets=lambda: {"master": LOCAL, "robot": ROBOT_EP, "scheduler": LOCAL},
        home=tmp_path, clock=world.clock, sleep=world.sleep, **kw)


def test_stop_waits_for_the_pane_to_report_the_process_exited(world, tmp_path,
                                                              monkeypatch):
    """回归：收尾完成的信号是 pane 里的 `[process exited`，不是端口关掉。

    robot server 的 WS 端口在收到 Ctrl-C 时就立刻关了（serve_forever 自己
    catch 了 KeyboardInterrupt），而停录制 + 打 tar 是之后才跑的。按端口判会在
    ~1s 就 kill-session，把收尾砍断——最坏砍在"给 recorder 容器发 SIGINT"之前，
    `ros2 bag record` 就再也没人停了。
    """
    world.sessions.add("rb_robot")
    world.open_ports.add(9946)
    monitor = make_monitor(world, tmp_path, graceful_timeout_s=180.0)
    monitor.poll()

    finish_at = world.now + 40          # 收尾（打包）要 40s

    def interrupt(service, target, home=None):
        world.interrupts.append(service.name)
        world.open_ports.discard(9946)  # 端口立刻就关了，但收尾还没完
    monkeypatch.setattr(sess, "send_interrupt", interrupt)

    def capture(target, session, lines=200, home=None, timeout=20.0):
        return (["...", "[process exited — press Enter to close the session]"]
                if world.now >= finish_at else ["正在打包 episode…"])
    monkeypatch.setattr(sess, "capture_pane", capture)

    monitor.stop("robot")
    assert world.interrupts == ["robot"]
    assert world.now >= finish_at, "端口一关就往下走了，收尾会被砍断"
    assert world.killed == ["robot"]


def test_stop_gives_up_after_the_graceful_timeout(world, tmp_path):
    """卡死的服务不能让页面永远停在"停止中"。"""
    world.sessions.add("rb_robot")
    world.open_ports.add(9946)
    monitor = make_monitor(world, tmp_path, graceful_timeout_s=30.0)
    monitor.poll()
    started = world.now
    monitor.stop("robot")               # pane 永远不出 exited 标记
    assert world.killed == ["robot"]
    assert world.now - started >= 30, "没等够宽限期就杀了"


def test_stop_returns_promptly_when_the_process_is_already_gone(world, tmp_path,
                                                                monkeypatch):
    """常态：健康的服务两三秒就退出，不该白等。"""
    world.sessions.add("rb_robot")
    world.open_ports.add(9946)
    monitor = make_monitor(world, tmp_path, graceful_timeout_s=180.0)
    monitor.poll()
    monkeypatch.setattr(sess, "capture_pane",
                        lambda *a, **k: ["[process exited"])
    started = world.now
    monitor.stop("robot")
    assert world.now - started < 5, "健康停止不该慢"


def test_stop_when_ctrl_c_is_enough(monitor, world, monkeypatch):
    world.sessions.add("rb_robot")
    world.open_ports.add(9946)
    monitor.poll()

    # Ctrl-C 就把端口放掉的情况：仍然删会话（pane 会停留，不删就永远是 error）
    def interrupt(service, target, home=None):
        world.interrupts.append(service.name)
        world.open_ports.discard(service.port)
    monkeypatch.setattr(sess, "send_interrupt", interrupt)

    monitor.stop("robot")
    assert world.interrupts == ["robot"] and world.killed == ["robot"]
    assert states(monitor)["robot"] == "idle"


def test_stop_idle_service_is_noop(monitor, world):
    monitor.poll()
    monitor.stop("robot")
    assert world.interrupts == [] and world.killed == []


def test_kill_clears_error_card(monitor, world):
    world.sessions.add("rb_robot")
    world.panes["rb_robot"] = ["boom", "[process exited"]
    monitor.poll()
    assert states(monitor)["robot"] == "error"

    monitor.kill("robot")
    assert world.killed == ["robot"]
    assert states(monitor)["robot"] == "idle"


def test_restart(monitor, world):
    world.sessions.add("rb_robot")
    world.open_ports.add(9946)
    monitor.poll()
    monitor.restart("robot", {})
    assert world.killed == ["robot"] and world.started == ["robot"]


def test_master_and_scheduler_share_one_host_query(monitor, world, monkeypatch):
    """主臂与 scheduler 同机 —— 会话和端口一轮只查一次那台机器。"""
    calls = []

    def inspect_host(target, home=None, timeout=20.0):
        calls.append(target)
        return sess.HostState(set(world.sessions), set(world.open_ports))
    monkeypatch.setattr(sess, "inspect_host", inspect_host)

    monitor.poll(force_sessions=True)
    assert sorted(calls) == sorted({LOCAL.ssh, ROBOT_EP.ssh})


def test_three_distinct_targets_are_queried_independently(world, tmp_path, monkeypatch):
    calls = []

    def inspect_host(target, home=None, timeout=20.0):
        calls.append(target)
        return sess.HostState(set(), set())
    monkeypatch.setattr(sess, "inspect_host", inspect_host)
    targets = {
        "master": sess.Endpoint(ssh="master-x1pro"),
        "robot": sess.Endpoint(ssh="slave-x1pro"),
        "scheduler": sess.Endpoint(ssh="inference-host"),
    }
    separate = sess.SessionMonitor(
        repo_root=tmp_path, targets=lambda: targets, home=tmp_path,
        clock=world.clock, sleep=world.sleep,
    )

    separate.poll(force_sessions=True)

    assert sorted(calls) == sorted(endpoint.ssh for endpoint in targets.values())
    snapshot = {item["name"]: item for item in separate.snapshot()}
    assert snapshot["master"]["location"] == "master-x1pro"
    assert snapshot["robot"]["location"] == "slave-x1pro"
    assert snapshot["scheduler"]["location"] == "inference-host"


def test_readiness_is_passive_and_uses_the_ssh_target(monitor, world):
    """回归：状态检查只走 SSH 读监听表，不再 TCP 连接业务端口。"""
    world.sessions.add("rb_robot")
    world.open_ports.add(9946)
    monitor.poll()
    assert states(monitor)["robot"] == "running"
    assert ROBOT_EP.ssh in world.inspected


def test_incomplete_settings_do_not_crash_the_poll(world, tmp_path):
    def targets():
        raise ValueError("设置还不完整，缺：RB_ROBOT_SSH")
    monitor = sess.SessionMonitor(
        repo_root=tmp_path, targets=targets, home=tmp_path,
        clock=world.clock)
    monitor.poll()
    snapshot = {s["name"]: s for s in monitor.snapshot()}
    assert snapshot["robot"]["state"] == "idle"
    assert "设置还不完整" in snapshot["robot"]["message"]


def test_missing_endpoint_is_idle_with_a_reason(world, tmp_path):
    """从臂机地址还没填时（robot 的 endpoint 为 None），别的服务不受影响。"""
    monitor = sess.SessionMonitor(
        repo_root=tmp_path,
        targets=lambda: {"master": LOCAL, "robot": None, "scheduler": LOCAL},
        home=tmp_path, clock=world.clock, sleep=world.sleep)
    monitor.poll()
    snapshot = {s["name"]: s for s in monitor.snapshot()}
    assert snapshot["robot"]["state"] == "idle"
    assert "从臂机地址" in snapshot["robot"]["message"]
    assert snapshot["master"]["target"] == LOCAL.ssh
