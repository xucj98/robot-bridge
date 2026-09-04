"""现场设置 —— 本机 ``~/.robot_bridge_env.sh`` 里拓扑与初始姿态的读写。

启动器不新造状态文件：机器拓扑与部署初始姿态的权威位置都在这个文件里。
于是重启保留、与手工路径
（``run_*.sh``、``push_code.sh auto``）同源。

管理键：

===================  ===========================================
``RB_ROBOT_SSH``     ``用户名@IP``，页面填
``RB_POLICY_URL``    ``ws://IP:PORT``，页面填
``RB_ROBOT_URL``     ``ws://<从臂IP>:9946``，由从臂机地址生成
``RB_MASTER_URL``    ``ws://127.0.0.1:9948``，常量（主臂与 scheduler 同机）
``RB_ROBOT_INIT_POSE_ENABLED`` 是否在部署启动前应用初始姿态（0/1）
``RB_ROBOT_LIFT_POSITION``     腰高（m）
``RB_ROBOT_HEAD_YAW``          头部 yaw（rad）
``RB_ROBOT_HEAD_PITCH``        头部 pitch（rad）
===================  ===========================================

写入规则：只认上述管理键，其余行一个字节不动；**只按键名定位，不依赖行位置**
（``x1pro_master.sh`` 重跑时会把它管理的键移到文件末尾）；原子写 + ``.bak``。

某个键以非朴素形式出现（命令替换、变量展开、不带 export）或**出现多次**时标
``editable=False`` 并拒绝写入——shell 是后者生效，猜改哪一行会静默失效。
"""

import logging
import re
import shutil
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional
from urllib.parse import urlparse

from robot_bridge.robot.x1pro_pose import (
    DEFAULT_HEAD_PITCH,
    DEFAULT_HEAD_YAW,
    DEFAULT_LIFT,
    X1ProPose,
    validate_pose,
)

logger = logging.getLogger(__name__)

ENV_FILENAME = ".robot_bridge_env.sh"

# 从臂 server 的监听端口由**从臂机自己**的 RB_ROBOT_PORT 决定（部署脚本写死
# 9946），启动器改本机的 URL 端口对它毫无作用 —— 所以这里定死，不给参数。
ROBOT_PORT = 9946
# 主臂 server 与 scheduler 同机，走回环。
MASTER_PORT = 9948
MASTER_URL = f"ws://127.0.0.1:{MASTER_PORT}"

# 页面上可编辑的拓扑键、初始姿态键，以及两个派生键。
TOPOLOGY_KEYS = ("RB_ROBOT_SSH", "RB_POLICY_URL")
POSE_KEYS = (
    "RB_ROBOT_INIT_POSE_ENABLED",
    "RB_ROBOT_LIFT_POSITION",
    "RB_ROBOT_HEAD_YAW",
    "RB_ROBOT_HEAD_PITCH",
)
EDITABLE_KEYS = TOPOLOGY_KEYS + POSE_KEYS
DERIVED_KEYS = ("RB_ROBOT_URL", "RB_MASTER_URL")
MANAGED_KEYS = EDITABLE_KEYS + DERIVED_KEYS
# 启动服务必须具备的键；初始姿态是向后兼容的可选配置。
REQUIRED_KEYS = TOPOLOGY_KEYS + DERIVED_KEYS

MARKER = "# --- managed by launcher ---"

_EXPORT_RE = re.compile(r"^\s*export\s+(RB_[A-Z0-9_]+)=(.*)$")
_ASSIGN_RE = re.compile(r"\b(RB_[A-Z0-9_]+)=")
# 写盘时不加引号，所以只接受 shell 里无需转义的字符。
_SAFE_VALUE_RE = re.compile(r"\A[A-Za-z0-9_@.:/-]+\Z")
_SSH_TARGET_RE = re.compile(r"\A(?:[A-Za-z0-9_.-]+@)?[A-Za-z0-9_.-]+\Z")
_HOST_RE = re.compile(r"\A[A-Za-z0-9_.:-]+\Z")


class SettingsError(ValueError):
    """设置文件读写失败（消息直接给操作者看）。"""


@dataclass
class Entry:
    """一个管理键在文件里的状态。"""

    key: str
    value: Optional[str] = None
    editable: bool = True
    reason: Optional[str] = None
    # 该键出现的行号（1-based，给页面/日志指路用）
    lines: List[int] = field(default_factory=list)


@dataclass
class Settings:
    path: Path
    entries: Dict[str, Entry]
    # 文件里其他 RB_* 的朴素值，只读展示（RB_ROBOT_PORT / RB_PY / RB_REPO …）
    others: Dict[str, str]

    def value(self, key: str) -> Optional[str]:
        entry = self.entries.get(key)
        return entry.value if entry else None


def env_file(home: Optional[Path] = None) -> Path:
    return (Path(home) if home else Path.home()) / ENV_FILENAME


# ----------------------------------------------------------------------
# 解析
# ----------------------------------------------------------------------
def _strip(raw: str) -> Optional[str]:
    """赋值右侧 → 字面文本（去引号、按 shell 规则去行尾注释）。

    形式不朴素（引号不闭合、多个词）返回 None。
    """
    raw = raw.strip()
    if raw[:1] in ("'", '"'):
        quote = raw[0]
        end = raw.find(quote, 1)
        if end < 0:
            return None
        value, rest = raw[1:end], raw[end + 1:].strip()
        if rest and not rest.startswith("#"):
            return None
        return value
    parts = raw.split("#", 1)[0].split()
    return parts[0] if len(parts) == 1 else None


def _unquote(raw: str) -> Optional[str]:
    """被管理键的值：必须是能被原地改写的朴素字面量。

    含 ``$``/反引号的一律不接管——那种值只有 shell 知道结果，改写它就是猜。
    """
    value = _strip(raw)
    if value is None or "$" in value or "`" in value:
        return None
    return value


def expand_home(value: str, home: Optional[Path] = None) -> Optional[str]:
    """只读展示用：认 ``$HOME``/``${HOME}``（部署脚本写的就是这个形式）。

    展开后仍含 ``$`` 或反引号的（命令替换、别的变量）返回 None——那种值只有
    shell 才知道结果，启动器不猜。被管理的四个键不走这条路：它们要能被改写，
    所以只接受朴素字面量（``_unquote``）。
    """
    if value is None:
        return None
    expanded = value.replace("${HOME}", str(home or Path.home())) \
                    .replace("$HOME", str(home or Path.home()))
    if "$" in expanded or "`" in expanded:
        return None
    return expanded


def parse(text: str, path: Optional[Path] = None,
          home: Optional[Path] = None) -> Settings:
    """解析文件内容（不碰磁盘，便于测试）。"""
    entries = {key: Entry(key=key) for key in MANAGED_KEYS}
    # 每个管理键的朴素赋值 [(行号, 值)] 与非朴素出现的行号
    plain: Dict[str, List[tuple]] = {key: [] for key in MANAGED_KEYS}
    odd: Dict[str, List[int]] = {key: [] for key in MANAGED_KEYS}
    others: Dict[str, str] = {}

    for lineno, line in enumerate(text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        m = _EXPORT_RE.match(line)
        if m:
            key, value = m.group(1), _unquote(m.group(2))
            if key not in entries:
                # 只读展示：$HOME 是部署脚本写的常见形式，认它
                display = value if value is not None else expand_home(
                    _strip(m.group(2)), home)
                if display is not None:
                    others[key] = display
            elif value is not None:
                plain[key].append((lineno, value))
            else:
                odd[key].append(lineno)
            continue

        # 不带 export、条件赋值、内联在别的命令里 —— 都算非朴素形式
        for key in _ASSIGN_RE.findall(line):
            if key in entries:
                odd[key].append(lineno)

    for key, entry in entries.items():
        hits, weird = plain[key], odd[key]
        entry.lines = sorted([lineno for lineno, _ in hits] + weird)
        # 值按 shell 的规则取最后一次朴素赋值（不可编辑时只用于展示）
        entry.value = hits[-1][1] if hits else None
        if weird:
            entry.editable = False
            entry.reason = (f"第 {weird[0]} 行不是 `export {key}=值` 的朴素形式，"
                            "启动器不接管，请手工编辑")
        elif len(hits) > 1:
            entry.editable = False
            entry.reason = (f"{key} 在第 {'、'.join(str(n) for n, _ in hits)} 行"
                            "重复出现，启动器不接管，请先手工删掉多余的")

    return Settings(path=path or env_file(), entries=entries, others=others)


def read(home: Optional[Path] = None) -> Settings:
    """读设置。文件不存在是部署没做完，报错而不是创建它。"""
    path = env_file(home)
    try:
        text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        raise SettingsError(
            f"{path} 不存在 —— 这台机器还没部署完，"
            "先跑 bash scripts/deployment/x1pro_master.sh <master-ssh>") from None
    except OSError as e:
        raise SettingsError(f"读不了 {path}：{e}") from e
    return parse(text, path, home=home)


# ----------------------------------------------------------------------
# 校验与派生
# ----------------------------------------------------------------------
def validate_robot_ssh(target: str) -> str:
    """从臂机地址：``用户名@IP``，或 ``~/.ssh/config`` 里的别名。

    别名也接受——现场每台机器的 ``RB_ROBOT_SSH`` 都是别名。它不是 DNS 名，
    所以 ``RB_ROBOT_URL`` 里的 host 由 ``ssh -G`` 解析出来（见 ``robot_url_from_ssh``）。
    """
    target = (target or "").strip()
    if not _SSH_TARGET_RE.match(target):
        raise SettingsError(
            f"从臂机地址格式不对：{target!r}，要写成 用户名@IP，如 xr@172.16.12.118")
    return target


def validate_policy_url(url: str) -> str:
    url = (url or "").strip()
    parsed = urlparse(url)
    if parsed.scheme != "ws" or not parsed.hostname or not parsed.port:
        raise SettingsError(
            f"推理服务地址格式不对：{url!r}，要写成 ws://IP:端口，如 ws://172.16.12.22:8946")
    return f"ws://{parsed.hostname}:{parsed.port}"


def robot_url_from_ssh(target: str, resolver: Optional[Callable[[str], str]] = None
                       ) -> str:
    """``xr@172.16.12.118`` / ``jx-x1pro-369`` → ``ws://172.16.12.118:9946``。"""
    target = validate_robot_ssh(target)
    host = (resolver or _default_resolver)(target)
    if not host or not _HOST_RE.match(host):
        raise SettingsError(f"从 {target!r} 解析不出可用的地址（得到 {host!r}）")
    return f"ws://{host}:{ROBOT_PORT}"


def _default_resolver(target: str) -> str:
    from robot_bridge.launcher import ssh as ssh_mod
    return ssh_mod.resolve_host(target)


def derive(robot_ssh: str, policy_url: str,
           resolver: Optional[Callable[[str], str]] = None) -> Dict[str, str]:
    """页面上的两个输入 → 四个键的值。"""
    robot_ssh = validate_robot_ssh(robot_ssh)
    return {
        "RB_ROBOT_SSH": robot_ssh,
        "RB_POLICY_URL": validate_policy_url(policy_url),
        "RB_ROBOT_URL": robot_url_from_ssh(robot_ssh, resolver),
        "RB_MASTER_URL": MASTER_URL,
    }


def _enabled(value) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in ("1", "true", "yes", "on"):
        return True
    if text in ("0", "false", "no", "off", "", "none"):
        return False
    raise SettingsError(f"初始姿态开关只能是 0/1，收到：{value!r}")


def derive_robot_pose(enabled, lift, head_yaw, head_pitch) -> Dict[str, str]:
    """页面输入 → 可安全写入 shell 环境文件的四个初始姿态键。"""
    try:
        pose = validate_pose(lift, head_yaw, head_pitch)
    except ValueError as e:
        raise SettingsError(str(e)) from e
    return {
        "RB_ROBOT_INIT_POSE_ENABLED": "1" if _enabled(enabled) else "0",
        "RB_ROBOT_LIFT_POSITION": format(pose.lift, ".8g"),
        "RB_ROBOT_HEAD_YAW": format(pose.head_yaw, ".8g"),
        "RB_ROBOT_HEAD_PITCH": format(pose.head_pitch, ".8g"),
    }


def robot_pose(settings: Settings) -> tuple[bool, X1ProPose]:
    """从设置读取初始姿态；旧环境文件默认关闭并使用无惊跳的推荐值。"""
    enabled = _enabled(settings.value("RB_ROBOT_INIT_POSE_ENABLED") or "0")
    values = (
        settings.value("RB_ROBOT_LIFT_POSITION") or DEFAULT_LIFT,
        settings.value("RB_ROBOT_HEAD_YAW") or DEFAULT_HEAD_YAW,
        settings.value("RB_ROBOT_HEAD_PITCH") or DEFAULT_HEAD_PITCH,
    )
    try:
        return enabled, validate_pose(*values)
    except ValueError as e:
        raise SettingsError(f"初始姿态配置无效：{e}") from e


# ----------------------------------------------------------------------
# 写入
# ----------------------------------------------------------------------
def write(updates: Dict[str, str], home: Optional[Path] = None) -> Settings:
    """逐键 upsert，其余行一个字节不动。返回写入后的状态。"""
    path = env_file(home)
    settings = read(home)

    for key, value in updates.items():
        if key not in MANAGED_KEYS:
            raise SettingsError(f"启动器不管理 {key}")
        if not _SAFE_VALUE_RE.match(str(value)):
            raise SettingsError(f"{key} 的值含特殊字符，不写入：{value!r}")
        entry = settings.entries[key]
        if not entry.editable:
            raise SettingsError(entry.reason or f"{key} 不可编辑")

    original = path.read_text(encoding="utf-8")
    lines = original.splitlines()
    appended: List[str] = []

    for key, value in updates.items():
        entry = settings.entries[key]
        line = f"export {key}={value}"
        if entry.lines:
            lines[entry.lines[0] - 1] = line
        else:
            appended.append(line)

    if appended:
        if MARKER not in lines:
            if lines and lines[-1].strip():
                lines.append("")
            lines.append(MARKER)
        lines.extend(appended)

    shutil.copyfile(path, path.with_suffix(path.suffix + ".bak"))
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("\n".join(lines).rstrip("\n") + "\n", encoding="utf-8")
    tmp.replace(path)
    logger.info("设置已写入 %s（%s）", path, "、".join(sorted(updates)))
    return read(home)
