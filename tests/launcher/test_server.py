"""命令面与一键启动编排。

用一个假的 SessionMonitor（状态机本身在 test_session.py 里测过）+ 真的设置文件，
把 handle_ 命令面和六步编排走全。
"""

import pytest

from robot_bridge.launcher import server as server_mod
from robot_bridge.launcher import session as session_mod
from robot_bridge.launcher import settings as settings_mod
from robot_bridge.launcher import ssh as ssh_mod

ENV = ("export RB_ROBOT_SSH=xr@172.16.12.118\n"
       "export RB_ROBOT_URL=ws://172.16.12.118:9946\n"
       "export RB_MASTER_URL=ws://127.0.0.1:9948\n"
       "export RB_POLICY_URL=ws://172.16.12.22:8946\n"
       "export RB_ROBOT_PORT=9948\n"
       "export RB_PY=/home/xr/Projects/sdk_robot/.venv/bin/python\n")


class FakeMonitor:
    def __init__(self):
        self.states = {"master": "idle", "robot": "idle", "scheduler": "idle"}
        self.panes = {}
        self.calls = []
        # 起了之后自动变 running；置 False 模拟起不来
        self.starts_succeed = True

    def snapshot(self):
        return [{"name": n, "label": n, "session": f"rb_{n}", "port": 1,
                 "location": "local", "target": "xr@1.2.3.4", "state": s,
                 "since": 0, "message": "", "pane_tail": self.panes.get(n, [])}
                for n, s in self.states.items()]

    def state_of(self, name):
        return self.states[name]

    def poll(self, force_sessions=False):
        self.calls.append(("poll", force_sessions))

    def start(self, name, env):
        self.calls.append(("start", name))
        self.states[name] = "running" if self.starts_succeed else "error"
        return "ok"

    def stop(self, name):
        self.calls.append(("stop", name))
        self.states[name] = "idle"

    def restart(self, name, env):
        self.calls.append(("restart", name))
        self.states[name] = "running"
        return "ok"

    def kill(self, name):
        self.calls.append(("kill", name))
        self.states[name] = "idle"

    def capture(self, name, lines=200):
        self.calls.append(("capture", name))
        return self.panes.get(name, [])


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.now += seconds


@pytest.fixture
def home(tmp_path):
    settings_mod.env_file(tmp_path).write_text(ENV, encoding="utf-8")
    return tmp_path


@pytest.fixture
def monitor():
    return FakeMonitor()


@pytest.fixture
def launcher(home, monitor):
    clock = Clock()
    return server_mod.Launcher(
        config={"ready_timeout_s": 30}, repo_root=home, home=home,
        monitor=monitor,
        policy_metadata=lambda url: {"reachable": True, "metadata": {"policy_dir": "/ckpt/39999"},
                                     "model": "/ckpt/39999", "message": ""},
        clock=clock, sleep=clock.sleep)


def ok(response):
    assert response.get("status") == "ok", response
    return response


# ----------------------------------------------------------------------
# 分发与 status
# ----------------------------------------------------------------------
def test_targets_accept_an_ssh_alias(home, monitor):
    """被动状态查询直接使用 ssh 别名，不需要另造 socket 探活地址。"""
    settings_mod.env_file(home).write_text(
        ENV.replace("export RB_ROBOT_SSH=xr@172.16.12.118",
                    "export RB_ROBOT_SSH=jx-x1pro-369"), encoding="utf-8")
    launcher = server_mod.Launcher(repo_root=home, home=home, monitor=monitor,
                                   policy_metadata=lambda url: {})
    targets = launcher._targets()
    assert targets["robot"].ssh == "jx-x1pro-369"
    assert targets["master"].ssh.endswith("@127.0.0.1")


def test_targets_is_none_when_the_robot_machine_is_unset(tmp_path, monitor):
    settings_mod.env_file(tmp_path).write_text("export RB_PY=/usr/bin/python3\n",
                                               encoding="utf-8")
    launcher = server_mod.Launcher(repo_root=tmp_path, home=tmp_path,
                                   monitor=monitor, policy_metadata=lambda url: {})
    targets = launcher._targets()
    assert targets["robot"] is None and targets["scheduler"] is not None


def test_unknown_and_private_commands_are_rejected(launcher):
    assert launcher.handle({"cmd": "nope"})["status"] == "error"
    assert launcher.handle({"cmd": "_read_settings"})["status"] == "error"
    assert launcher.handle({})["status"] == "error"


def test_status_shape(launcher):
    launcher.poll()
    state = ok(launcher.handle({"cmd": "status"}))["state"]
    assert [s["name"] for s in state["services"]] == ["master", "robot", "scheduler"]
    assert state["system"] == "idle"
    assert state["settings"]["RB_ROBOT_SSH"]["value"] == "xr@172.16.12.118"
    assert state["settings"]["readonly"]["RB_ROBOT_PORT"] == "9948"
    assert state["policy"]["url"] == "ws://172.16.12.22:8946"
    assert state["control_port"] == 8088
    assert state["flow"]["steps"][0] == "检查设置"


def test_status_survives_a_missing_env_file(tmp_path, monitor):
    launcher = server_mod.Launcher(repo_root=tmp_path, home=tmp_path,
                                   monitor=monitor, policy_metadata=lambda url: {})
    launcher.poll()
    state = ok(launcher.handle({"cmd": "status"}))["state"]
    assert "x1pro_master.sh" in state["settings_error"]
    assert state["settings"] == {}


@pytest.mark.parametrize("states, expected", [
    ({"master": "idle", "robot": "idle", "scheduler": "idle"}, "idle"),
    ({"master": "running", "robot": "running", "scheduler": "running"}, "running"),
    ({"master": "running", "robot": "starting", "scheduler": "idle"}, "starting"),
    ({"master": "running", "robot": "error", "scheduler": "idle"}, "error"),
    ({"master": "running", "robot": "idle", "scheduler": "idle"}, "partial"),
])
def test_system_state(launcher, monitor, states, expected):
    monitor.states = states
    assert ok(launcher.handle({"cmd": "status"}))["state"]["system"] == expected


# ----------------------------------------------------------------------
# 单个服务
# ----------------------------------------------------------------------
def test_single_service_actions(launcher, monitor):
    ok(launcher.handle({"cmd": "start_service", "name": "robot"}))
    ok(launcher.handle({"cmd": "restart_service", "name": "robot"}))
    ok(launcher.handle({"cmd": "stop_service", "name": "robot"}))
    ok(launcher.handle({"cmd": "kill_session", "name": "robot"}))
    assert [c for c in monitor.calls if c[0] != "poll"] == [
        ("start", "robot"), ("restart", "robot"), ("stop", "robot"),
        ("kill", "robot")]


def test_unknown_service_name(launcher):
    assert launcher.handle({"cmd": "start_service", "name": "nope"})["status"] == "error"


def test_stop_all_is_reverse_order(launcher, monitor):
    monitor.states = dict.fromkeys(monitor.states, "running")
    ok(launcher.handle({"cmd": "stop_all"}))
    assert [c[1] for c in monitor.calls if c[0] == "stop"] == [
        "scheduler", "robot", "master"]


# ----------------------------------------------------------------------
# 一键启动
# ----------------------------------------------------------------------
def run_flow(launcher):
    ok(launcher.handle({"cmd": "start_all"}))
    launcher._flow_thread.join(timeout=10)
    assert not launcher._flow_thread.is_alive()
    return launcher.handle({"cmd": "status"})["state"]["flow"]


def test_start_all_order(launcher, monitor):
    flow = run_flow(launcher)
    assert not flow["failed"] and not flow["running"]
    assert flow["step"] == 5
    started = [c[1] for c in monitor.calls if c[0] == "start"]
    # 主臂与从臂先起，scheduler 最后
    assert started[:2] == ["master", "robot"] and started[2] == "scheduler"


def test_start_all_applies_enabled_pose_before_services(home, monitor):
    settings_mod.write(settings_mod.derive_robot_pose(True, 0.52, -0.2, 0.35), home)
    events = []

    def apply_pose(pose, target, home=None):
        events.append(("pose", pose.as_dict(), target))
        assert [c for c in monitor.calls if c[0] == "start"] == []
        return {"current": pose.as_dict()}

    clock = Clock()
    launcher = server_mod.Launcher(
        repo_root=home, home=home, monitor=monitor,
        policy_metadata=lambda url: {"reachable": True, "message": ""},
        pose_applier=apply_pose, clock=clock, sleep=clock.sleep,
    )
    flow = run_flow(launcher)
    assert not flow["failed"]
    assert events == [("pose", {"lift": 0.52, "head_yaw": -0.2,
                                "head_pitch": 0.35}, "xr@172.16.12.118")]


def test_start_all_refuses_pose_change_while_robot_is_running(home, monitor):
    settings_mod.write(settings_mod.derive_robot_pose(True, 0.5, 0, 0.3), home)
    monitor.states["robot"] = "running"
    clock = Clock()
    launcher = server_mod.Launcher(
        repo_root=home, home=home, monitor=monitor,
        policy_metadata=lambda url: {"reachable": True, "message": ""},
        pose_applier=lambda *a, **k: pytest.fail("must not move a running robot"),
        clock=clock, sleep=clock.sleep,
    )
    flow = run_flow(launcher)
    assert flow["failed"] and flow["step"] == 2
    assert "先全部停止" in flow["message"]


def test_start_all_stops_when_policy_is_down(home, monitor):
    clock = Clock()
    launcher = server_mod.Launcher(
        repo_root=home, home=home, monitor=monitor,
        policy_metadata=lambda url: {"reachable": False, "message": "拒绝连接"},
        clock=clock, sleep=clock.sleep)
    flow = run_flow(launcher)
    assert flow["failed"] and flow["step"] == 1
    assert "模型管理" in flow["message"]
    assert [c for c in monitor.calls if c[0] == "start"] == []   # 一个都没起


def test_start_all_skips_running_services(launcher, monitor):
    monitor.states["master"] = "running"
    run_flow(launcher)
    assert [c[1] for c in monitor.calls if c[0] == "start"] == ["robot", "scheduler"]


def test_start_all_stops_at_the_failing_step(launcher, monitor):
    monitor.starts_succeed = False
    flow = run_flow(launcher)
    assert flow["failed"] and flow["step"] == 3
    assert "原始输出" in flow["message"]
    # 第 3 步没走到：scheduler 没被启动
    assert "scheduler" not in [c[1] for c in monitor.calls if c[0] == "start"]


def test_start_all_refuses_to_run_twice(launcher, monitor):
    monitor.starts_succeed = True
    ok(launcher.handle({"cmd": "start_all"}))
    launcher._flow_thread.join(timeout=10)
    # 结束之后可以再来一次
    ok(launcher.handle({"cmd": "start_all"}))
    launcher._flow_thread.join(timeout=10)


def test_stop_all_refused_while_starting(launcher):
    with launcher._lock:
        launcher._flow["running"] = True
    assert launcher.handle({"cmd": "stop_all"})["status"] == "error"
    assert launcher.handle({"cmd": "start_all"})["status"] == "error"


# ----------------------------------------------------------------------
# 设置
# ----------------------------------------------------------------------
def test_save_settings_writes_all_four_keys(launcher, home):
    ok(launcher.handle({"cmd": "save_settings", "values": {
        "robot_ssh": "xr@172.16.12.99", "policy_url": "ws://172.16.12.22:8947"}}))
    s = settings_mod.read(home)
    assert s.value("RB_ROBOT_SSH") == "xr@172.16.12.99"
    assert s.value("RB_ROBOT_URL") == "ws://172.16.12.99:9946"
    assert s.value("RB_POLICY_URL") == "ws://172.16.12.22:8947"
    assert s.value("RB_MASTER_URL") == "ws://127.0.0.1:9948"


def test_save_settings_writes_robot_initial_pose(launcher, home):
    ok(launcher.handle({"cmd": "save_settings", "values": {
        "robot_ssh": "xr@172.16.12.118",
        "policy_url": "ws://172.16.12.22:8946",
        "pose_enabled": True,
        "lift": 0.51,
        "head_yaw": -0.3,
        "head_pitch": 0.25,
    }}))
    enabled, pose = settings_mod.robot_pose(settings_mod.read(home))
    assert enabled is True
    assert pose.as_dict() == {"lift": 0.51, "head_yaw": -0.3,
                              "head_pitch": 0.25}


def test_save_settings_is_allowed_while_running_and_flags_restart(launcher, monitor):
    monitor.states["robot"] = "running"
    resp = ok(launcher.handle({"cmd": "save_settings", "values": {
        "robot_ssh": "xr@172.16.12.99", "policy_url": "ws://1.2.3.4:8946"}}))
    assert resp["pending_restart"] is True
    assert launcher.handle({"cmd": "status"})["state"]["pending_restart"] is True


def test_pending_restart_clears_once_everything_is_idle(launcher, monitor):
    monitor.states["robot"] = "running"
    launcher.handle({"cmd": "save_settings", "values": {
        "robot_ssh": "xr@172.16.12.99", "policy_url": "ws://1.2.3.4:8946"}})
    monitor.states["robot"] = "idle"
    launcher.poll()
    assert launcher.handle({"cmd": "status"})["state"]["pending_restart"] is False


def test_save_settings_validates(launcher):
    for values in ({"robot_ssh": "xr@1.2.3.4; rm -rf /", "policy_url": "ws://1.2.3.4:8946"},
                   {"robot_ssh": "xr@1.2.3.4", "policy_url": "1.2.3.4:8946"},
                   {"robot_ssh": "xr@1.2.3.4"},
                   {"robot_ssh": "", "policy_url": "ws://1.2.3.4:8946"}):
        assert launcher.handle({"cmd": "save_settings", "values": values})["status"] == "error"


def test_save_settings_accepts_an_ssh_alias(launcher, home):
    """现场每台机器的 RB_ROBOT_SSH 都是别名，URL 里的 host 由 ssh -G 解析。"""
    ok(launcher.handle({"cmd": "save_settings", "values": {
        "robot_ssh": "jx-x1pro-369", "policy_url": "ws://1.2.3.4:8946"}}))
    s = settings_mod.read(home)
    assert s.value("RB_ROBOT_SSH") == "jx-x1pro-369"
    assert s.value("RB_ROBOT_URL") == "ws://jx-x1pro-369:9946"   # 测试里的假解析


def test_save_settings_refuses_when_a_key_is_hand_written(launcher, home):
    settings_mod.env_file(home).write_text(
        ENV + "export RB_ROBOT_URL=$(cat /tmp/url)\n", encoding="utf-8")
    resp = launcher.handle({"cmd": "save_settings", "values": {
        "robot_ssh": "xr@1.2.3.4", "policy_url": "ws://1.2.3.4:8946"}})
    assert resp["status"] == "error" and "不接管" in resp["message"]


# ----------------------------------------------------------------------
# ssh 与推理
# ----------------------------------------------------------------------
def test_test_ssh_uses_the_saved_target(launcher, monkeypatch):
    seen = {}

    def fake(target, home=None):
        seen["target"] = target
        return ssh_mod.Probe("auth_required", "需要授权")
    monkeypatch.setattr(ssh_mod, "test_connection", fake)

    result = ok(launcher.handle({"cmd": "test_ssh", "name": "robot"}))["result"]
    assert seen["target"] == "xr@172.16.12.118"
    assert result["status"] == "auth_required"
    assert launcher.handle({"cmd": "status"})["state"]["ssh"]["robot"]["status"] \
        == "auth_required"


def test_test_ssh_accepts_a_not_yet_saved_target(launcher, monkeypatch):
    monkeypatch.setattr(ssh_mod, "test_connection",
                        lambda target, home=None: ssh_mod.Probe("ok", target))
    result = ok(launcher.handle({"cmd": "test_ssh", "name": "robot",
                                "target": "xr@10.0.0.1"}))["result"]
    assert result["target"] == "xr@10.0.0.1"
    # 格式不对当场拒绝，不去连
    assert launcher.handle({"cmd": "test_ssh", "name": "robot",
                            "target": "bad target"})["status"] == "error"


def test_only_the_robot_machine_needs_authorizing(launcher):
    for cmd in ("test_ssh", "authorize_ssh"):
        resp = launcher.handle({"cmd": cmd, "name": "master", "password": "x"})
        assert resp["status"] == "error" and "本机" in resp["message"]


def test_authorize_requires_a_password(launcher):
    assert launcher.handle({"cmd": "authorize_ssh", "name": "robot"})["status"] == "error"


def test_authorize_then_retests(launcher, monkeypatch):
    calls = []
    monkeypatch.setattr(ssh_mod, "authorize",
                        lambda target, password, home=None: calls.append(password) or "")
    monkeypatch.setattr(ssh_mod, "test_connection",
                        lambda target, home=None: ssh_mod.Probe("ok", "免密可用"))
    result = ok(launcher.handle({"cmd": "authorize_ssh", "name": "robot",
                                "password": "pw"}))["result"]
    assert calls == ["pw"] and result["status"] == "ok"


def test_forget_host_key_then_retests(launcher, monkeypatch):
    calls = []
    monkeypatch.setattr(ssh_mod, "forget_host_key",
                        lambda target, home=None: calls.append(target))
    monkeypatch.setattr(ssh_mod, "test_connection",
                        lambda target, home=None: ssh_mod.Probe("ok", ""))
    ok(launcher.handle({"cmd": "forget_host_key", "name": "robot"}))
    assert calls == ["xr@172.16.12.118"]


def test_test_policy_returns_the_model_name(launcher):
    result = ok(launcher.handle({"cmd": "test_policy"}))["result"]
    assert result["reachable"] and result["model"] == "/ckpt/39999"


def test_policy_unreachable_message(home, monitor):
    launcher = server_mod.Launcher(
        repo_root=home, home=home, monitor=monitor,
        policy_metadata=lambda url: {"reachable": False, "message": "拒绝连接"})
    launcher.poll()
    ok(launcher.handle({"cmd": "test_policy"}))
    policy = launcher.handle({"cmd": "status"})["state"]["policy"]
    assert not policy["reachable"] and "拒绝连接" in policy["message"]


def test_start_takes_one_snapshot_without_creating_a_poller(launcher, monitor):
    launcher.start()
    assert monitor.calls == [("poll", True)]
    assert not hasattr(launcher, "_poller")


def test_status_is_cached_and_refresh_is_explicit(launcher, monitor):
    launcher.start()
    monitor.calls.clear()
    launcher.handle({"cmd": "status"})
    launcher.handle({"cmd": "status"})
    assert monitor.calls == []
    ok(launcher.handle({"cmd": "refresh_status"}))
    assert monitor.calls == [("poll", True)]


# ----------------------------------------------------------------------
# 日志
# ----------------------------------------------------------------------
def test_get_log_launcher_and_service(launcher, monitor):
    monitor.panes["robot"] = ["boom", "[process exited"]
    assert ok(launcher.handle({"cmd": "get_log", "target": "robot"}))["lines"] \
        == ["boom", "[process exited"]
    ok(launcher.handle({"cmd": "get_log", "target": "launcher"}))
    assert launcher.handle({"cmd": "get_log", "target": "nope"})["status"] == "error"


def test_shutdown_does_not_stop_services(launcher, monitor):
    """启动器退出不动三个服务 —— 它们在 tmux 里常驻。"""
    monitor.states = dict.fromkeys(monitor.states, "running")
    launcher.shutdown()
    assert [c for c in monitor.calls if c[0] in ("stop", "kill")] == []
