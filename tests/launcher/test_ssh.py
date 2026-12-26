"""ssh 选项、失败分类、密钥、授权。

密钥相关的测试全在临时 HOME 下跑，并且专门钉住一条承诺：
**启动器永不碰 ``~/.ssh/id_ed25519``**。
"""

import logging
import os
import stat
import subprocess
import sys
import textwrap

import pytest

from robot_bridge.launcher import ssh


# ----------------------------------------------------------------------
# 选项与命令
# ----------------------------------------------------------------------
def test_options_pin_our_key(tmp_path):
    opts = ssh.options(tmp_path)
    pairs = list(zip(opts, opts[1:]))
    assert ("-i", str(ssh.key_path(tmp_path))) in pairs
    # 不让 agent 里的每把密钥都递上去（会撞 MaxAuthTries）
    assert "IdentitiesOnly=yes" in opts
    assert "BatchMode=yes" in opts
    assert "StrictHostKeyChecking=accept-new" in opts
    assert f"ConnectTimeout={ssh.CONNECT_TIMEOUT}" in opts
    assert f"ServerAliveInterval={ssh.ALIVE_INTERVAL}" in opts
    assert f"ServerAliveCountMax={ssh.ALIVE_COUNT_MAX}" in opts


def test_copy_id_options(tmp_path):
    """copy-id 那次要能交互喂密码，而且不能带 -i。"""
    normal = ssh.options(tmp_path)
    copy_id = ssh.options(tmp_path, batch=False, identity=False)
    assert "BatchMode=yes" in normal and "BatchMode=yes" not in copy_id
    # ssh-copy-id 自己用 -i 指定要安装的公钥，传两个它会直接报错
    assert "-i" in normal and "-i" not in copy_id
    # 其余 -o 选项两边一致
    assert [o for o in copy_id if o.startswith(("Identities", "Strict", "Connect",
                                                "ServerAlive"))] \
        == [o for o in normal if o.startswith(("Identities", "Strict", "Connect",
                                               "ServerAlive"))]




def test_command_shape(tmp_path):
    argv = ssh.command("xr@1.2.3.4", home=tmp_path)
    assert argv[0] == "ssh" and argv[-2:] == ["xr@1.2.3.4", "true"]
    argv = ssh.command("xr@1.2.3.4", "tmux ls", home=tmp_path, tty=True)
    assert argv[1] == "-t" and argv[-1] == "tmux ls"


# ----------------------------------------------------------------------
# 失败分类
# ----------------------------------------------------------------------
@pytest.mark.parametrize("stderr, expected", [
    ("", "ok"),
    ("xr@1.2.3.4: Permission denied (publickey,password).", "auth_required"),
    ("Received disconnect from 1.2.3.4 port 22:2: Too many authentication failures",
     "auth_required"),
    ("@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@@\n"
     "@    WARNING: REMOTE HOST IDENTIFICATION HAS CHANGED!     @\n"
     "Host key verification failed.", "host_key_changed"),
    ("ssh: connect to host 1.2.3.4 port 22: Connection timed out", "unreachable"),
    ("ssh: connect to host 1.2.3.4 port 22: No route to host", "unreachable"),
    ("ssh: Could not resolve hostname nope: Name or service not known",
     "unreachable"),
])
def test_classify(stderr, expected):
    rc = 0 if expected == "ok" else 255
    assert ssh.classify(rc, stderr).status == expected


def test_unreachable_message_is_the_last_line(tmp_path):
    probe = ssh.classify(255, "banner\nssh: connect to host 1.2.3.4 port 22: "
                              "Connection refused")
    assert "Connection refused" in probe.message


def test_test_connection_without_key(tmp_path):
    """密钥还没生成时不该去连（也就不会有一次莫名的失败）。"""
    assert ssh.test_connection("xr@1.2.3.4", home=tmp_path).status == "auth_required"


# ----------------------------------------------------------------------
# 密钥
# ----------------------------------------------------------------------
def test_ensure_key_generates_both(tmp_path):
    priv = ssh.ensure_key(tmp_path)
    pub = ssh.pub_path(tmp_path)
    assert priv.exists() and pub.exists()
    assert pub.read_text().startswith("ssh-ed25519 ")
    assert "rb-launcher@" in pub.read_text()
    assert stat.S_IMODE(priv.stat().st_mode) == 0o600


def test_ensure_key_reuses_existing(tmp_path):
    priv = ssh.ensure_key(tmp_path)
    before = (priv.read_bytes(), priv.stat().st_mtime_ns,
              ssh.pub_path(tmp_path).read_bytes())
    ssh.ensure_key(tmp_path)
    assert (priv.read_bytes(), priv.stat().st_mtime_ns,
            ssh.pub_path(tmp_path).read_bytes()) == before


def test_ensure_key_derives_missing_pub(tmp_path):
    """现场遇到的半残状态：私钥在、公钥不在。对我们自己的密钥可以修。"""
    priv = ssh.ensure_key(tmp_path)
    pub = ssh.pub_path(tmp_path)
    expected = pub.read_text().split()[1]
    pub.unlink()

    ssh.ensure_key(tmp_path)
    assert pub.exists() and pub.read_text().split()[1] == expected


def test_never_touches_the_machine_owners_key(tmp_path):
    """预置一个只有私钥的 id_ed25519（复刻现场那台机器）→ 全程一个字节不动。"""
    ssh_dir = ssh.ssh_dir(tmp_path)
    ssh_dir.mkdir(mode=0o700, parents=True)
    subprocess.run(["ssh-keygen", "-t", "ed25519", "-N", "", "-q",
                    "-f", str(ssh_dir / "id_ed25519")], check=True)
    (ssh_dir / "id_ed25519.pub").unlink()          # 只留私钥
    before = (ssh_dir / "id_ed25519").read_bytes()
    mtime = (ssh_dir / "id_ed25519").stat().st_mtime_ns

    ssh.ensure_key(tmp_path)
    ssh.ensure_key(tmp_path)                        # 幂等再来一次
    ssh.authorize_local(tmp_path)

    assert (ssh_dir / "id_ed25519").read_bytes() == before
    assert (ssh_dir / "id_ed25519").stat().st_mtime_ns == mtime
    assert not (ssh_dir / "id_ed25519.pub").exists()


def test_authorize_local_is_idempotent(tmp_path):
    ssh.authorize_local(tmp_path)
    ssh.authorize_local(tmp_path)
    authorized = (ssh.ssh_dir(tmp_path) / "authorized_keys").read_text()
    assert authorized.count("ssh-ed25519") == 1
    assert authorized.endswith("\n")


def test_authorize_local_appends_to_existing(tmp_path):
    ssh_dir = ssh.ssh_dir(tmp_path)
    ssh_dir.mkdir(mode=0o700, parents=True)
    (ssh_dir / "authorized_keys").write_text("ssh-rsa AAAAsomeoneelse someone")
    ssh.authorize_local(tmp_path)
    lines = (ssh_dir / "authorized_keys").read_text().splitlines()
    assert len(lines) == 2 and lines[0].endswith("someone")


def test_resolve_host(tmp_path, monkeypatch):
    """别名交给 ssh -G 解析（现场 RB_ROBOT_SSH 就是别名）。"""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    script = bin_dir / "ssh"
    script.write_text(f"#!{sys.executable}\nimport sys\n"
                      "print('user xr')\nprint('hostname 198.51.100.118')\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    assert ssh.resolve_host("x1pro-example") == "198.51.100.118"


def test_resolve_host_falls_back_when_ssh_fails(tmp_path, monkeypatch):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    script = bin_dir / "ssh"
    script.write_text(f"#!{sys.executable}\nimport sys\nsys.exit(1)\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
    assert ssh.resolve_host("xr@198.51.100.118") == "198.51.100.118"


def test_forget_host_key_without_known_hosts_is_noop(tmp_path):
    ssh.ssh_dir(tmp_path).mkdir(mode=0o700, parents=True)
    ssh.forget_host_key("xr@1.2.3.4", home=tmp_path)     # 不该抛


# ----------------------------------------------------------------------
# 授权：密码只走 pty，绝不进日志
# ----------------------------------------------------------------------
PASSWORD = "s3cr3t-pw"


def fake_copy_id(tmp_path, *, accept=True):
    """一个会要密码的假 ssh-copy-id，装到 PATH 前面。"""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    script = bin_dir / "ssh-copy-id"
    script.write_text(textwrap.dedent(f"""\
        #!{sys.executable}
        import sys
        # 真的 ssh-copy-id 只允许一个 -i（回归：曾经传了两个）
        if sys.argv.count("-i") != 1:
            sys.stdout.write("ERROR: -i option must not be specified more than once\\n")
            sys.exit(1)
        # pty 默认回显，所以密码会被回显回 master —— 正好用来验证脱敏
        sys.stdout.write("xr@1.2.3.4's password: ")
        sys.stdout.flush()
        got = sys.stdin.readline().strip()
        if got == {PASSWORD!r} and {accept!r}:
            sys.stdout.write("\\nNumber of key(s) added: 1\\n")
            sys.exit(0)
        sys.stdout.write("\\nPermission denied, please try again.\\n")
        sys.exit(1)
        """))
    script.chmod(0o755)
    return bin_dir


def test_authorize_feeds_password_and_redacts_it(tmp_path, monkeypatch, caplog):
    bin_dir = fake_copy_id(tmp_path)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    with caplog.at_level(logging.DEBUG):
        output = ssh.authorize("xr@1.2.3.4", PASSWORD, home=tmp_path)

    assert "Number of key(s) added: 1" in output
    assert PASSWORD not in output          # 回显被脱敏
    assert PASSWORD not in caplog.text     # 日志里没有密码


def test_authorize_wrong_password_raises_without_leaking(tmp_path, monkeypatch,
                                                        caplog):
    bin_dir = fake_copy_id(tmp_path, accept=False)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    with caplog.at_level(logging.DEBUG):
        with pytest.raises(ssh.SshError) as excinfo:
            ssh.authorize("xr@1.2.3.4", PASSWORD, home=tmp_path)

    assert "密码可能不对" in str(excinfo.value)
    assert PASSWORD not in str(excinfo.value)
    assert PASSWORD not in caplog.text


def test_authorize_without_prompt_says_so(tmp_path, monkeypatch):
    """没等到密码提示（比如已经免密了却走了授权）要说清楚，别报"密码不对"。"""
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir(exist_ok=True)
    script = bin_dir / "ssh-copy-id"
    script.write_text(f"#!{sys.executable}\nimport sys\n"
                      "sys.stdout.write('some other failure\\n')\nsys.exit(1)\n")
    script.chmod(0o755)
    monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")

    with pytest.raises(ssh.SshError, match="没等到密码提示"):
        ssh.authorize("xr@1.2.3.4", PASSWORD, home=tmp_path)
