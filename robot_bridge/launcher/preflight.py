"""部署体检 —— 装启动器之前先看看这台机器上有什么残留。

**靠查现场判定，不写清单文件**：清单会被换人重装、手工改动、`git clean` 冲掉，
然后骗人。

要防的主要事故是**两个自启互相打架**：改了名字的 unit、`.desktop`、`@reboot`、
`.bashrc` 里的启动行，都会在开机时再起一个启动器，第二个 bind 失败，
而现象（页面时好时坏）与原因离得极远。所以发现这类东西就停下来，
把确切的文件路径与行号打出来让人去删——**不代删**，删别人写的自启是不可逆的。

正在跑的 `rb_*` tmux 会话只报告不拦：重装启动器不影响它们（它们不在 unit 的
control group 里），启动器起来后会接管。

退出码：0 干净 / 1 前置缺失 / 11 有冲突自启或端口被占。
"""

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

OK, MISSING_PREREQ, CONFLICT = 0, 1, 11

ENTRY = "run_launcher.py"
UNIT_NAME = "rb-launcher.service"
# 与 rb-launcher.service 和 run_*.sh 里的兜底一致
DEFAULT_PY = "Projects/sdk_robot/.venv/bin/python"
MASTER_ROBOT_PORT = "9948"          # 主臂机的 RB_ROBOT_PORT（x1pro_master.sh 写入）
SESSION_PREFIX = "rb_"


@dataclass
class Finding:
    level: str                       # blocker | note
    what: str
    where: str = ""
    fix: str = ""


@dataclass
class Report:
    findings: List[Finding] = field(default_factory=list)

    def add(self, level, what, where="", fix=""):
        self.findings.append(Finding(level, what, where, fix))

    @property
    def blockers(self) -> List[Finding]:
        return [f for f in self.findings if f.level == "blocker"]

    def text(self) -> str:
        if not self.findings:
            return "体检通过：没有残留"
        out = []
        for f in self.findings:
            mark = "✗" if f.level == "blocker" else "·"
            line = f"{mark} {f.what}"
            if f.where:
                line += f"\n    位置：{f.where}"
            if f.fix:
                line += f"\n    处理：{f.fix}"
            out.append(line)
        return "\n".join(out)


# ----------------------------------------------------------------------
# 前置
# ----------------------------------------------------------------------
def check_prerequisites(home: Path, repo: Optional[Path] = None) -> Report:
    """仓库、RB_PY、以及"跑过的是 master 部署脚本"。"""
    report = Report()
    repo = Path(repo) if repo else home / "Projects" / "robot-bridge"
    if not (repo / "scripts" / "run_launcher.py").exists():
        report.add("blocker", f"没找到 robot-bridge 仓库（{repo}）",
                   fix="先跑 bash scripts/deployment/x1pro_master.sh <master-ssh>")
        return report

    env_path = home / ".robot_bridge_env.sh"
    if not env_path.exists():
        report.add("blocker", f"{env_path} 不存在",
                   fix="先跑 bash scripts/deployment/x1pro_master.sh <master-ssh>")
        return report

    values = _plain_exports(env_path.read_text(encoding="utf-8"), home)
    # 和 unit / run_*.sh 用同一个兜底：${RB_PY:-~/Projects/sdk_robot/.venv/bin/python}
    # ——现场有机器没设 RB_PY，靠的就是这个默认值，检查设没设是问错了问题
    py = values.get("RB_PY") or str(home / DEFAULT_PY)
    if not os.access(os.path.expanduser(py), os.X_OK):
        report.add("blocker", f"python 解释器不可执行：{py}",
                   where=str(env_path) if values.get("RB_PY") else "（RB_PY 未设置，用的是默认路径）",
                   fix="先跑 bash scripts/deployment/x1pro_master.sh <master-ssh>")

    port = values.get("RB_ROBOT_PORT")
    if port != MASTER_ROBOT_PORT:
        # 两个部署脚本写同名键、值不同（x1pro.sh 9946 / x1pro_master.sh 9948），
        # 只查"存在"分不出这台机器上跑的是哪一个
        report.add("blocker",
                   f"RB_ROBOT_PORT={port or '未设置'}，主臂机应为 {MASTER_ROBOT_PORT}",
                   where=str(env_path),
                   fix="这台机器看起来不是主臂机（或跑过的是 x1pro.sh）；"
                       "主臂机请跑 bash scripts/deployment/x1pro_master.sh <master-ssh>")
    return report


# ----------------------------------------------------------------------
# 残留
# ----------------------------------------------------------------------
def scan_autostart(home: Path, system_units: Optional[Path] = None) -> Report:
    """所有会在开机时再起一个启动器的地方（正规那一个除外）。"""
    report = Report()
    user_units = home / ".config" / "systemd" / "user"
    canonical = user_units / UNIT_NAME

    for unit_dir in [user_units, Path(system_units or "/etc/systemd/system")]:
        for path in sorted(_glob(unit_dir, "*.service")):
            text = _read(path)
            if ENTRY in text and path != canonical:
                report.add("blocker", f"另一个会启动启动器的 unit：{path.name}",
                           where=str(path),
                           fix=f"确认后删掉它（systemctl --user disable {path.name}）")
            elif "robot-bridge" in text and path != canonical:
                report.add("note", f"这台机器上还有个 robot-bridge 的 unit：{path.name}",
                           where=str(path))

    for path in sorted(_glob(home / ".config" / "autostart", "*.desktop")):
        if ENTRY in _read(path):
            report.add("blocker", f"桌面自启项会再起一个启动器：{path.name}",
                       where=str(path), fix="确认后删掉这个文件")

    for path in (home / ".bashrc", home / ".profile", home / ".bash_profile",
                 Path("/etc/rc.local")):
        for lineno, line in _matching_lines(path, ENTRY):
            report.add("blocker", f"{path.name} 里有启动启动器的行（每次登录都会再起一个）",
                       where=f"{path}:{lineno}", fix=f"删掉这一行：{line.strip()}")

    for lineno, line in _crontab_lines():
        report.add("blocker", "crontab 里有 @reboot 启动启动器",
                   where=f"crontab:{lineno}", fix=f"crontab -e 删掉：{line.strip()}")

    return report


def check_unit(home: Path) -> Report:
    """已装过的正规 unit / linger —— 都是正常路径，只报告。"""
    report = Report()
    path = home / ".config" / "systemd" / "user" / UNIT_NAME
    if path.exists():
        report.add("note", "已装过启动器 unit，这次覆盖并重启它", where=str(path))
    if _linger_enabled():
        report.add("note", "linger 已开（开机不用登录也会拉起启动器）")
    return report


def check_sessions() -> Report:
    """正在跑的 rb_* 会话 —— 重装不影响它们，启动器起来后接管。"""
    report = Report()
    sessions = _tmux_sessions()
    ours = sorted(s for s in sessions if s.startswith(SESSION_PREFIX))
    if ours:
        report.add("note", "这些服务正在跑，重装启动器不影响它们："
                           + "、".join(ours))
    return report


def check_port(port: int) -> Report:
    """端口被占 —— 但**被启动器自己占着是正常升级路径**，不是残留。

    这个脚本既装新机器也升级老机器，所以"上一次自己装的东西"一律只报告：
    unit 已存在、linger 已开、rb_* 会话在跑，都是这个道理。端口同理——
    拦住一台正在正常运行的机器去升级它自己，是没道理的。
    """
    report = Report()
    pids = _listening_pids(port)
    if not pids:
        return report

    main_pid = _unit_main_pid()
    if main_pid and main_pid in pids:
        report.add("note", f"启动器正在运行（:{port}，pid {main_pid}），这次会重启它")
        return report

    ours = [pid for pid in pids if _is_launcher_process(pid)]
    if ours:
        report.add("blocker",
                   f"端口 {port} 被一个不受 systemd 管的启动器占着"
                   f"（pid {'、'.join(str(p) for p in ours)}）",
                   fix="多半是有人手工跑了 run_launcher.py：先停掉它再来")
    else:
        report.add("blocker", f"端口 {port} 已被别的进程监听，启动器起不来",
                   fix=f"腾出这个端口，或用 --port 换一个（ss -ltnp | grep {port}）")
    return report


def run(home: Path, port: int, repo: Optional[Path] = None) -> tuple:
    """返回 (退出码, 报告文本)。"""
    prereq = check_prerequisites(home, repo)
    if prereq.blockers:
        return MISSING_PREREQ, prereq.text()

    report = Report()
    report.findings += prereq.findings
    for part in (check_unit(home), check_sessions(), scan_autostart(home),
                 check_port(port)):
        report.findings += part.findings
    code = CONFLICT if report.blockers else OK
    return code, report.text()


# ----------------------------------------------------------------------
# 小工具
# ----------------------------------------------------------------------
_EXPORT_RE = re.compile(r"^\s*export\s+(RB_[A-Z0-9_]+)=(.*)$")


def _plain_exports(text: str, home: Optional[Path] = None) -> dict:
    """文件里的 ``RB_*`` → 值。``$HOME`` 要认（部署脚本写的就是这个形式）。"""
    home = Path(home) if home else Path.home()
    out = {}
    for line in text.splitlines():
        if line.strip().startswith("#"):
            continue
        m = _EXPORT_RE.match(line)
        if not m:
            continue
        value = m.group(2).split("#", 1)[0].strip().strip("'\"")
        value = value.replace("${HOME}", str(home)).replace("$HOME", str(home))
        if "$" not in value and "`" not in value:
            out[m.group(1)] = value
    return out


def _glob(directory: Path, pattern: str):
    try:
        return list(Path(directory).glob(pattern))
    except OSError:
        return []


def _read(path: Path) -> str:
    try:
        return Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _matching_lines(path: Path, needle: str):
    for lineno, line in enumerate(_read(path).splitlines(), start=1):
        if needle in line and not line.strip().startswith("#"):
            yield lineno, line


def _crontab_lines():
    try:
        proc = subprocess.run(["crontab", "-l"], capture_output=True, text=True,
                              timeout=10)
    except (OSError, subprocess.SubprocessError):
        return
    for lineno, line in enumerate(proc.stdout.splitlines(), start=1):
        if ENTRY in line and not line.strip().startswith("#"):
            yield lineno, line


def _tmux_sessions():
    try:
        proc = subprocess.run(
            ["bash", "-c", "tmux list-sessions -F '#{session_name}' 2>/dev/null || true"],
            capture_output=True, text=True, timeout=15)
    except (OSError, subprocess.SubprocessError):
        return set()
    return {ln.strip() for ln in proc.stdout.splitlines() if ln.strip()}


def _linger_enabled() -> bool:
    try:
        proc = subprocess.run(
            ["loginctl", "show-user", os.environ.get("USER", ""), "-p", "Linger"],
            capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return False
    return "Linger=yes" in proc.stdout


def _listening_pids(port: int) -> List[int]:
    """在 ``port`` 上监听的进程 pid（``ss -ltnp`` 只对自己的进程给 pid，够用）。

    端口被占但拿不到 pid（别的用户的进程）时返回 ``[-1]``——占着就是占着，
    调用方按"别人的进程"处理。
    """
    try:
        proc = subprocess.run(["ss", "-ltnp"], capture_output=True, text=True,
                              timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    return parse_listening_pids(proc.stdout, port)


def parse_listening_pids(ss_output: str, port: int) -> List[int]:
    pids: List[int] = []
    for line in ss_output.splitlines()[1:]:
        if not re.search(rf"[:.]{port}\s", line):
            continue
        found = re.findall(r"pid=(\d+)", line)
        if found:
            pids.extend(int(p) for p in found)
        else:
            pids.append(-1)
    return pids


def _unit_main_pid() -> Optional[int]:
    try:
        proc = subprocess.run(
            ["systemctl", "--user", "show", UNIT_NAME, "--property=MainPID",
             "--value"], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return None
    value = (proc.stdout or "").strip()
    return int(value) if value.isdigit() and value != "0" else None


def _is_launcher_process(pid: int) -> bool:
    if pid < 0:
        return False
    try:
        cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="replace")
    except OSError:
        return False
    return ENTRY in cmdline


def main() -> int:
    p = argparse.ArgumentParser(description="启动器部署体检")
    p.add_argument("--port", type=int,
                   default=int(os.environ.get("RB_LAUNCHER_PORT", 8200)))
    p.add_argument("--home", default=str(Path.home()))
    p.add_argument("--repo", default=None)
    args = p.parse_args()

    code, text = run(Path(args.home), args.port, args.repo)
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main())
