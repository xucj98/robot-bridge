"""部署体检 —— 每类残留物都要被认出来，正规那一个不能被误报。"""

from pathlib import Path

import pytest

from robot_bridge.launcher import preflight as pf

ENV_OK = ("export RB_PY={py}\n"
          "export RB_ROBOT_PORT=9948\n"
          "export RB_REPO=$HOME/Projects/robot-bridge\n")


@pytest.fixture
def home(tmp_path):
    """一台部署好的主臂机。"""
    repo = tmp_path / "Projects" / "robot-bridge" / "scripts"
    repo.mkdir(parents=True)
    (repo / "run_launcher.py").write_text("#\n")
    py = tmp_path / "python"
    py.write_text("#!/bin/sh\n")
    py.chmod(0o755)
    (tmp_path / ".robot_bridge_env.sh").write_text(ENV_OK.format(py=py),
                                                   encoding="utf-8")
    (tmp_path / ".config" / "systemd" / "user").mkdir(parents=True)
    return tmp_path


@pytest.fixture(autouse=True)
def no_host_probing(monkeypatch):
    """体检默认不去碰真机器上的 tmux / crontab / ss / loginctl。"""
    monkeypatch.setattr(pf, "_tmux_sessions", lambda: set())
    monkeypatch.setattr(pf, "_crontab_lines", lambda: iter(()))
    monkeypatch.setattr(pf, "_listening_pids", lambda port: [])
    monkeypatch.setattr(pf, "_unit_main_pid", lambda: None)
    monkeypatch.setattr(pf, "_is_launcher_process", lambda pid: False)
    monkeypatch.setattr(pf, "_linger_enabled", lambda: False)


def blockers(report):
    return [f.what for f in report.blockers]


# ----------------------------------------------------------------------
# 前置
# ----------------------------------------------------------------------
def test_clean_machine_passes(home):
    code, text = pf.run(home, 8200)
    assert code == pf.OK
    assert "体检通过" in text


def test_missing_repo(tmp_path):
    code, text = pf.run(tmp_path, 8200)
    assert code == pf.MISSING_PREREQ and "x1pro_master.sh" in text


def test_missing_env_file(home):
    (home / ".robot_bridge_env.sh").unlink()
    code, text = pf.run(home, 8200)
    assert code == pf.MISSING_PREREQ and "x1pro_master.sh" in text


def test_rb_py_not_executable(home):
    (home / ".robot_bridge_env.sh").write_text(
        "export RB_PY=/nope/python\nexport RB_ROBOT_PORT=9948\n", encoding="utf-8")
    code, text = pf.run(home, 8200)
    assert code == pf.MISSING_PREREQ and "/nope/python" in text


def test_rb_py_unset_falls_back_to_the_default_venv(home):
    """现场有机器没设 RB_PY —— unit 和 run_*.sh 都有兜底，体检也得有。"""
    (home / ".robot_bridge_env.sh").write_text(
        "export RB_ROBOT_PORT=9948\n", encoding="utf-8")
    assert pf.run(home, 8200)[0] == pf.MISSING_PREREQ    # 默认路径也不存在时仍然拦

    venv = home / "Projects" / "sdk_robot" / ".venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").write_text("#!/bin/sh\n")
    (venv / "python").chmod(0o755)
    assert pf.run(home, 8200)[0] == pf.OK


def test_robot_port_must_be_the_master_one(home):
    """9946 说明这台机器跑过的是 x1pro.sh（从臂脚本），不是主臂机。"""
    text = (home / ".robot_bridge_env.sh").read_text()
    (home / ".robot_bridge_env.sh").write_text(
        text.replace("9948", "9946"), encoding="utf-8")
    code, out = pf.run(home, 8200)
    assert code == pf.MISSING_PREREQ
    assert "9948" in out and "x1pro_master.sh" in out


# ----------------------------------------------------------------------
# 冲突自启
# ----------------------------------------------------------------------
def test_canonical_unit_is_not_a_conflict(home):
    unit = home / ".config" / "systemd" / "user" / pf.UNIT_NAME
    unit.write_text("[Service]\nExecStart=/bin/bash -lc 'python scripts/run_launcher.py'\n")
    code, text = pf.run(home, 8200)
    assert code == pf.OK
    assert "已装过启动器 unit" in text


def test_renamed_unit_is_a_conflict(home):
    unit = home / ".config" / "systemd" / "user" / "my-launcher.service"
    unit.write_text("[Service]\nExecStart=/usr/bin/python3 scripts/run_launcher.py\n")
    code, text = pf.run(home, 8200)
    assert code == pf.CONFLICT
    assert "my-launcher.service" in text


def test_system_unit_is_a_conflict(home, tmp_path):
    system = tmp_path / "system"
    system.mkdir()
    (system / "rb.service").write_text("ExecStart=python scripts/run_launcher.py\n")
    report = pf.scan_autostart(home, system_units=system)
    assert any("rb.service" in b for b in blockers(report))


def test_other_robot_bridge_unit_is_only_a_note(home):
    unit = home / ".config" / "systemd" / "user" / "rb-policy-manager.service"
    unit.write_text("ExecStart=python scripts/run_policy_manager.py  # robot-bridge\n")
    code, text = pf.run(home, 8200)
    assert code == pf.OK
    assert "rb-policy-manager.service" in text


def test_desktop_autostart(home):
    autostart = home / ".config" / "autostart"
    autostart.mkdir(parents=True)
    (autostart / "rb.desktop").write_text("Exec=python scripts/run_launcher.py\n")
    assert blockers(pf.scan_autostart(home))


def test_bashrc_line(home):
    (home / ".bashrc").write_text(
        "source ~/.robot_bridge_env.sh\n"
        "nohup python scripts/run_launcher.py &\n")
    report = pf.scan_autostart(home)
    assert any("每次登录" in b for b in blockers(report))
    assert any(".bashrc:2" in f.where for f in report.blockers)


def test_commented_out_line_is_not_a_conflict(home):
    (home / ".bashrc").write_text("# python scripts/run_launcher.py\n")
    assert not blockers(pf.scan_autostart(home))


def test_crontab_reboot(home, monkeypatch):
    monkeypatch.setattr(pf, "_crontab_lines",
                        lambda: iter([(3, "@reboot python scripts/run_launcher.py")]))
    code, text = pf.run(home, 8200)
    assert code == pf.CONFLICT and "crontab" in text


# ----------------------------------------------------------------------
# 端口与会话
# ----------------------------------------------------------------------
def test_port_taken_by_a_foreign_process(home, monkeypatch):
    monkeypatch.setattr(pf, "_listening_pids",
                        lambda port: [4321] if port == 8200 else [])
    code, text = pf.run(home, 8200)
    assert code == pf.CONFLICT and "8200" in text
    # 换端口就过了（不是写死 8200）
    assert pf.run(home, 8201)[0] == pf.OK


def test_port_taken_by_our_own_running_launcher_is_the_upgrade_path(home,
                                                                    monkeypatch):
    """回归：这个脚本也负责升级老机器，端口被启动器自己占着是常态，不能拦。"""
    monkeypatch.setattr(pf, "_listening_pids",
                        lambda port: [163827] if port == 8200 else [])
    monkeypatch.setattr(pf, "_unit_main_pid", lambda: 163827)
    code, text = pf.run(home, 8200)
    assert code == pf.OK
    assert "这次会重启它" in text


def test_port_taken_by_a_hand_started_launcher_is_blocked(home, monkeypatch):
    """手工跑的 run_launcher.py 占着端口 —— systemd 那份会 bind 失败，要拦。"""
    monkeypatch.setattr(pf, "_listening_pids",
                        lambda port: [999] if port == 8200 else [])
    monkeypatch.setattr(pf, "_unit_main_pid", lambda: None)
    monkeypatch.setattr(pf, "_is_launcher_process", lambda pid: pid == 999)
    code, text = pf.run(home, 8200)
    assert code == pf.CONFLICT
    assert "手工跑了" in text


def test_parse_listening_pids():
    out = ("State  Recv-Q Send-Q Local Address:Port  Peer Address:Port Process\n"
           "LISTEN 0      128          0.0.0.0:8200       0.0.0.0:*     "
           'users:(("python",pid=163827,fd=8))\n'
           "LISTEN 0      128          0.0.0.0:22         0.0.0.0:*     \n"
           "LISTEN 0      4096         0.0.0.0:9948       0.0.0.0:*     \n")
    assert pf.parse_listening_pids(out, 8200) == [163827]
    assert pf.parse_listening_pids(out, 9948) == [-1]   # 占着但看不到 pid
    assert pf.parse_listening_pids(out, 8201) == []


def test_running_sessions_are_reported_not_blocked(home, monkeypatch):
    monkeypatch.setattr(pf, "_tmux_sessions",
                        lambda: {"rb_robot", "rb_master", "someone_else"})
    code, text = pf.run(home, 8200)
    assert code == pf.OK
    assert "rb_master、rb_robot" in text
    assert "someone_else" not in text


def test_plain_exports_expands_home_and_ignores_comments(tmp_path):
    """部署脚本写的是 `RB_PY=$HOME/...`，这是常态。"""
    values = pf._plain_exports("# export RB_PY=/nope\n"
                               "export RB_PY=$HOME/venv/bin/python  # 注释\n"
                               "export RB_REPO=${HOME}/Projects/robot-bridge\n"
                               "export RB_X=$(hostname)\n", home=tmp_path)
    assert values == {"RB_PY": f"{tmp_path}/venv/bin/python",
                      "RB_REPO": f"{tmp_path}/Projects/robot-bridge"}


def test_env_written_by_the_real_deploy_script(tmp_path):
    """x1pro_master.sh 实际写出来的那几行要能过体检。"""
    repo = tmp_path / "Projects" / "robot-bridge" / "scripts"
    repo.mkdir(parents=True)
    (repo / "run_launcher.py").write_text("#\n")
    venv = tmp_path / "Projects" / "sdk_robot" / ".venv" / "bin"
    venv.mkdir(parents=True)
    (venv / "python").write_text("#!/bin/sh\n")
    (venv / "python").chmod(0o755)
    (tmp_path / ".robot_bridge_env.sh").write_text(
        "export RB_REPO=$HOME/Projects/robot-bridge\n"
        "export RB_ROBOT_PORT=9948\n"
        "export RB_PY=$HOME/Projects/sdk_robot/.venv/bin/python\n"
        "export RB_X1PRO_MASTER_SDK_URL=x2://127.0.0.1:50051\n", encoding="utf-8")
    (tmp_path / ".config" / "systemd" / "user").mkdir(parents=True)
    assert pf.run(tmp_path, 8200)[0] == pf.OK
