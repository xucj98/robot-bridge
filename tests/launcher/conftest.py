"""启动器测试的公共夹具。

``fake_ssh`` 把 ssh 换成"在本机执行那条远端命令"，于是 tmux 相关的逻辑是对
**真 tmux** 测的（配合 ``TMUX_TMPDIR`` 用一个独立的 tmux server，不碰开发者
自己的会话）。
"""

import os
import subprocess
import sys
import textwrap

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))))


@pytest.fixture(autouse=True)
def offline_host_resolver(monkeypatch):
    """别名解析默认走 ``ssh -G``；测试里换成取 ``@`` 后面那段，不碰 ssh。"""
    from robot_bridge.launcher import settings as settings_mod
    monkeypatch.setattr(settings_mod, "_default_resolver",
                        lambda target: target.split("@", 1)[-1])


@pytest.fixture
def tmux_env(tmp_path, monkeypatch):
    """独立的 tmux server（TMUX_TMPDIR），退出时清理掉。"""
    tmpdir = tmp_path / "tmux"
    tmpdir.mkdir()
    monkeypatch.setenv("TMUX_TMPDIR", str(tmpdir))
    yield tmpdir
    subprocess.run(["tmux", "kill-server"], capture_output=True)


@pytest.fixture
def fake_ssh(tmp_path, monkeypatch):
    """一个把远端命令就地执行的假 ssh（忽略选项与目标）。

    参数形态与真 ssh 一致（``ssh [-t] [-o …] target command…``），
    所以命令构造上的错误照样会暴露出来。把收到的目标记到文件里，
    测试可以断言"连的是哪台机器"。
    """
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    log = tmp_path / "ssh-calls.log"
    script = bin_dir / "ssh"
    script.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import os, subprocess, sys
        args = sys.argv[1:]
        i = 0
        while i < len(args):
            if args[i] in ("-t", "-tt", "-T"):
                i += 1
            elif args[i] in ("-o", "-i"):
                i += 2
            else:
                break
        target, command = args[i], " ".join(args[i + 1:])
        with open({str(log)!r}, "a") as f:
            f.write(target + "\\t" + command + "\\n")
        sys.exit(subprocess.run(["bash", "-c", command]).returncode)
        """))
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    return log
