"""ssh —— 选项、连通性分类、密钥与授权。

启动器只管理**自己的一把密钥** ``~/.ssh/id_rb_launcher``，永不读写
``~/.ssh/id_ed25519``（那是机器主人的；现场遇到过"私钥在、公钥不在"的机器）。
它出现在启动器发起的每一条 ssh 命令里（``-i`` + ``IdentitiesOnly=yes``），
所以不需要往 ``~/.ssh/config`` 写 ``IdentityFile``——也就不用管理那个文件。

``IdentitiesOnly=yes`` 让 ssh 不把 agent 里的每一把密钥都递上去（那会撞
``MaxAuthTries``，报成莫名的 "Too many authentication failures"）。
注意它**不排除默认身份文件**（``~/.ssh/id_ed25519`` 等仍是候选，实测如此），
所以开发者机器上本来能免密的目标不会因此变得连不上——[测试]与真正启动服务
用的是同一组选项，两者的结果始终一致。

另外：ssh 解析 ``~/.ssh`` 用的是 passwd 里的 home，**不看 ``$HOME``**。
本模块所有路径都由 ``home`` 参数显式给出（测试因此可以隔离），但 ssh 自己读的
config 与默认密钥不受 ``home`` 影响。

``authorize`` 是唯一携带秘密的入口：密码只走 pty 交给 ``ssh-copy-id``，
不落盘、不进日志、不进返回值。
"""

import logging
import os
import pty
import re
import select
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

KEY_NAME = "id_rb_launcher"
CONNECT_TIMEOUT = 5
# 断网在 ~15s 内被发现，而不是无限期"看起来还在跑"
ALIVE_INTERVAL = 5
ALIVE_COUNT_MAX = 3

_PASSWORD_PROMPT_RE = re.compile(rb"password.*:", re.IGNORECASE)


class SshError(RuntimeError):
    """ssh 相关操作失败（消息直接给操作者看）。"""


@dataclass
class Probe:
    """[测试]的结果。``status`` 决定页面给哪个下一步。"""

    status: str          # ok | auth_required | unreachable | host_key_changed
    message: str = ""

    @property
    def ok(self) -> bool:
        return self.status == "ok"


def ssh_dir(home: Optional[Path] = None) -> Path:
    return (Path(home) if home else Path.home()) / ".ssh"


def key_path(home: Optional[Path] = None) -> Path:
    return ssh_dir(home) / KEY_NAME


def pub_path(home: Optional[Path] = None) -> Path:
    return ssh_dir(home) / f"{KEY_NAME}.pub"


def options(home: Optional[Path] = None, batch: bool = True,
            identity: bool = True) -> List[str]:
    """启动器发起的每一条 ssh 命令共用这一组。

    共用是关键：[测试]与启动服务走同一组选项，结果才有可比性。

    ``ssh-copy-id`` 那次要两处不同：去掉 ``BatchMode``（它就是要交互输密码），
    以及 **去掉 ``-i``**——``ssh-copy-id`` 自己用 ``-i`` 指定要安装的公钥，
    传两个 ``-i`` 它会直接报 "must not be specified more than once"。
    """
    opts = []
    if identity:
        # 启动器自己的密钥优先；IdentitiesOnly 只是不让 agent 里的每把密钥都试一遍
        opts += ["-i", str(key_path(home))]
    if batch:
        # 连不上就立刻失败，而不是挂在一个永远不会有人输入的密码提示上
        opts += ["-o", "BatchMode=yes"]
    opts += [
        "-o", "IdentitiesOnly=yes",
        "-o", "StrictHostKeyChecking=accept-new",
        "-o", f"ConnectTimeout={CONNECT_TIMEOUT}",
        "-o", f"ServerAliveInterval={ALIVE_INTERVAL}",
        "-o", f"ServerAliveCountMax={ALIVE_COUNT_MAX}",
    ]
    return opts


def command(target: str, remote: Optional[str] = None,
            home: Optional[Path] = None, tty: bool = False) -> List[str]:
    """拼一条 ssh 命令。``remote`` 为 None 时只连接（探活用 ``true``）。"""
    argv = ["ssh"]
    if tty:
        argv.append("-t")
    argv += options(home)
    argv.append(target)
    argv.append(remote if remote is not None else "true")
    return argv


def run(target: str, remote: Optional[str] = None, home: Optional[Path] = None,
        timeout: float = 30.0, tty: bool = False) -> subprocess.CompletedProcess:
    """在目标机上跑一条命令，返回 CompletedProcess（不抛 CalledProcessError）。"""
    argv = command(target, remote, home, tty=tty)
    logger.debug("ssh: %s", " ".join(argv))
    try:
        return subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired as e:
        raise SshError(f"ssh {target} 超时（{timeout:.0f}s）") from e


# ----------------------------------------------------------------------
# 连通性
# ----------------------------------------------------------------------
def classify(returncode: int, stderr: str) -> Probe:
    """ssh 的失败原因 → 页面上的四种结果。"""
    if returncode == 0:
        return Probe("ok", "免密可用")
    err = stderr or ""
    low = err.lower()
    if ("remote host identification has changed" in low
            or "host key verification failed" in low):
        return Probe("host_key_changed", "这个 IP 换过机器（主机密钥变了）")
    if "permission denied" in low or "too many authentication failures" in low:
        return Probe("auth_required", "需要授权（还没把启动器的密钥装到那台机器上）")
    return Probe("unreachable", (err.strip().splitlines() or ["连不上"])[-1])


def test_connection(target: str, home: Optional[Path] = None) -> Probe:
    """[测试]：免密能不能连上，连不上是哪一类。"""
    if not key_path(home).exists():
        return Probe("auth_required", "还没生成启动器的密钥")
    try:
        proc = run(target, home=home, timeout=CONNECT_TIMEOUT + 10)
    except SshError as e:
        return Probe("unreachable", str(e))
    return classify(proc.returncode, proc.stderr)


def resolve_host(target: str) -> str:
    """目标实际连的主机名/IP —— 交给 ssh 自己算（``ssh -G``）。

    现场的机器上 ``RB_ROBOT_SSH`` 往往是 ``~/.ssh/config`` 里的别名
    （``x1pro-example``），而 ``RB_ROBOT_URL`` 需要一个能被 socket 解析的地址。
    别名不是 DNS 名，所以只能问 ssh：它读的就是那份 config。
    解析不出来时退回目标里的 host 部分。
    """
    fallback = target.split("@", 1)[-1]
    try:
        proc = subprocess.run(["ssh", "-G", target], capture_output=True,
                              text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return fallback
    if proc.returncode != 0:
        return fallback
    for line in proc.stdout.splitlines():
        if line.startswith("hostname "):
            return line.split(None, 1)[1].strip() or fallback
    return fallback


def forget_host_key(target: str, home: Optional[Path] = None) -> None:
    """主机密钥变了时清掉旧记录（``ssh-keygen -R``）。"""
    host = target.split("@", 1)[-1]
    known_hosts = ssh_dir(home) / "known_hosts"
    if not known_hosts.exists():
        return
    proc = subprocess.run(["ssh-keygen", "-R", host, "-f", str(known_hosts)],
                          capture_output=True, text=True, timeout=30)
    if proc.returncode != 0:
        raise SshError(f"清除 {host} 的旧密钥记录失败：{proc.stderr.strip()}")
    logger.info("已清除 %s 的旧主机密钥记录", host)


# ----------------------------------------------------------------------
# 密钥
# ----------------------------------------------------------------------
def ensure_key(home: Optional[Path] = None) -> Path:
    """确保启动器自己的密钥可用，返回私钥路径。

    - 都不存在 → 生成；
    - 都在 → 原样复用（不重新生成）；
    - 私钥在、公钥缺 → 用 ``-y`` 反推出公钥（这正是现场遇到过的半残状态，
      对**我们自己的**密钥可以修；对机器主人的密钥不该动）。
    """
    priv, pub = key_path(home), pub_path(home)
    priv.parent.mkdir(mode=0o700, parents=True, exist_ok=True)

    if not priv.exists():
        proc = subprocess.run(
            ["ssh-keygen", "-t", "ed25519", "-N", "", "-f", str(priv),
             "-C", f"rb-launcher@{os.uname().nodename}"],
            capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            raise SshError(f"生成启动器密钥失败：{proc.stderr.strip()}")
        logger.info("已生成启动器密钥 %s", priv)
        return priv

    if not pub.exists():
        # 私钥固定无口令，-y 不会停下来要口令；仍然掐死 stdin 与超时，
        # 万一那是别人放的加密私钥要报错而不是挂住。
        with open(os.devnull, "rb") as devnull:
            proc = subprocess.run(["ssh-keygen", "-y", "-f", str(priv)],
                                  stdin=devnull, capture_output=True,
                                  text=True, timeout=15)
        if proc.returncode != 0 or not proc.stdout.strip():
            raise SshError(
                f"{priv} 存在但推不出公钥（可能带口令）：{proc.stderr.strip()}")
        pub.write_text(proc.stdout, encoding="utf-8")
        pub.chmod(0o644)
        logger.info("已由 %s 反推出公钥 %s", priv, pub)

    return priv


def authorize_local(home: Optional[Path] = None) -> None:
    """把启动器的公钥加到本机 authorized_keys（主臂 server 与 scheduler 走
    ssh 到自己，与从臂一套代码路径）。已存在则不重复追加。"""
    ensure_key(home)
    pub = pub_path(home).read_text(encoding="utf-8").strip()
    path = ssh_dir(home) / "authorized_keys"
    existing = path.read_text(encoding="utf-8") if path.exists() else ""
    if pub.split()[1] in existing:
        return
    with open(path, "a", encoding="utf-8") as f:
        if existing and not existing.endswith("\n"):
            f.write("\n")
        f.write(pub + "\n")
    path.chmod(0o600)
    logger.info("已把启动器公钥加入本机 %s", path)


# ----------------------------------------------------------------------
# 授权（唯一携带秘密的入口）
# ----------------------------------------------------------------------
def _redact(text: str, secret: str) -> str:
    return text.replace(secret, "***") if secret else text


def authorize(target: str, password: str, home: Optional[Path] = None,
              timeout: float = 60.0) -> str:
    """把启动器的公钥装到目标机上，返回 ssh-copy-id 的输出（已脱敏）。

    密码在 pty 上喂给 ``ssh-copy-id``，不落盘、不进日志。
    """
    ensure_key(home)
    argv = ["ssh-copy-id", "-i", str(pub_path(home)),
            *options(home, batch=False, identity=False), target]
    logger.info("给 %s 授权（ssh-copy-id）", target)

    pid, fd = pty.fork()
    if pid == 0:  # 子进程：pty 的另一端就是它的 stdin/stdout/stderr
        try:
            os.execvp(argv[0], argv)
        finally:
            os._exit(127)

    chunks: List[bytes] = []
    sent = False
    deadline = time.monotonic() + timeout
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise SshError(f"给 {target} 授权超时（{timeout:.0f}s）")
            ready, _, _ = select.select([fd], [], [], min(remaining, 1.0))
            if not ready:
                continue
            try:
                data = os.read(fd, 4096)
            except OSError:
                break
            if not data:
                break
            chunks.append(data)
            if not sent and _PASSWORD_PROMPT_RE.search(data):
                os.write(fd, password.encode() + b"\n")
                sent = True
    finally:
        os.close(fd)
        _, status = os.waitpid(pid, 0)

    output = _redact(b"".join(chunks).decode(errors="replace")
                     .replace("\r\n", "\n"), password)
    code = os.waitstatus_to_exitcode(status)
    if code != 0:
        if not sent:
            raise SshError(f"给 {target} 授权失败（没等到密码提示）：\n{output.strip()}")
        raise SshError(f"给 {target} 授权失败（密码可能不对）：\n{output.strip()}")
    return output
