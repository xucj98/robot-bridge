"""``_tmux_run.sh`` 的 detached 分支 —— 对真 tmux 测。

启动器是 daemon，调用必须立刻拿到退出码；现状的两个分支（attach / 前台
new-session）都是交互式阻塞。这里钉住三件事：加了 ``RB_TMUX_DETACHED`` 之后
两个分支都立刻返回、**未设时行为不变**、以及失败输出会留在 pane 里。
"""

import os
import subprocess
import time

import pytest

from tests.launcher.conftest import REPO_ROOT

SCRIPT = os.path.join(REPO_ROOT, "scripts", "remote_server", "_tmux_run.sh")
SESSION = "rb_test_tmux_run"


def run_script(*command, detached=True, timeout=15):
    env = dict(os.environ)
    if detached:
        env["RB_TMUX_DETACHED"] = "1"
    else:
        env.pop("RB_TMUX_DETACHED", None)
    return subprocess.run(["bash", SCRIPT, SESSION, *command],
                          capture_output=True, text=True, timeout=timeout,
                          env=env, cwd=REPO_ROOT)


def sessions():
    proc = subprocess.run(["tmux", "list-sessions", "-F", "#{session_name}"],
                          capture_output=True, text=True)
    return {ln.strip() for ln in proc.stdout.splitlines() if ln.strip()}


def capture():
    proc = subprocess.run(["tmux", "capture-pane", "-p", "-S", "-200",
                           "-t", SESSION], capture_output=True, text=True)
    return proc.stdout


pytestmark = pytest.mark.usefixtures("tmux_env")


def test_detached_creates_session_and_returns():
    proc = run_script("sleep", "30")
    assert proc.returncode == 0, proc.stderr
    assert "started (detached)" in proc.stdout
    assert SESSION in sessions()


def test_detached_is_idempotent():
    run_script("sleep", "30")
    proc = run_script("sleep", "30")
    assert proc.returncode == 0
    assert "already running" in proc.stdout
    assert sessions() == {SESSION}          # 没起第二个


def test_without_the_flag_it_still_tries_to_attach():
    """未设变量时行为不变：走 attach 分支（没有 tty 所以失败，正是证据）。"""
    run_script("sleep", "30")
    proc = run_script("sleep", "30", detached=False)
    assert proc.returncode != 0
    assert "attaching to running session" in proc.stdout
    assert "not a terminal" in proc.stderr.lower() or "no current" in proc.stderr.lower()


@pytest.mark.parametrize("script, session", [
    ("run_x1pro_master_server.sh", "rb_master"),
    ("run_x1pro_server.sh", "rb_robot"),
    ("run_scheduler.sh", "rb_scheduler"),
])
def test_run_scripts_spell_the_flag_into_the_remote_command(script, session):
    """回归：ssh 不转发环境变量，所以 RB_TMUX_DETACHED 必须写进远端命令里。

    漏掉的后果是远端走 attach 分支，报 "open terminal failed: not a terminal"。
    """
    text = open(os.path.join(REPO_ROOT, "scripts", "remote_server", script),
                encoding="utf-8").read()
    assert "export RB_TMUX_DETACHED=${RB_TMUX_DETACHED:-}" in text
    assert f"_tmux_run.sh {session}" in text
    # 没有 tty 时不要 -t（否则一句 "Pseudo-terminal will not be allocated" 噪音）
    assert "[ -t 0 ] && tty_opt=(-t)" in text
    assert 'ssh "${tty_opt[@]}"' in text


def test_pane_keeps_failure_output():
    """命令退出后 pane 停留 —— 失败输出留在会话里，启动器抓 pane 就拿得到。"""
    run_script("bash", "-c", "echo boom-from-service >&2; exit 1")
    for _ in range(50):
        pane = capture()
        if "[process exited" in pane:
            break
        time.sleep(0.1)
    assert "boom-from-service" in pane
    assert "[process exited" in pane
    assert SESSION in sessions()            # 会话没自己消失
