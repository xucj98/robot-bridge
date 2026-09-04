"""三个服务的描述符 —— 会话名、启动脚本、就绪端口。

启动器**不自己拼服务命令**，直接调 ``scripts/remote_server/run_*.sh``，
把设置里的值作为环境变量传进去。于是服务命令定义只有一份，启动器路径与手工
tmux 路径逐字相同。

主臂 server 与 scheduler 也走 ssh 到本机（``$USER@127.0.0.1``），不做"本机直接
跑"的分支：三个服务一套代码路径。
"""

import getpass
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from robot_bridge.launcher import settings as settings_mod

LOCAL_TARGET_HOST = "127.0.0.1"
CONTROL_PORT = 8088          # 操作界面端口，定死（控制 UI 在这个场景里必开）
SCHEDULER_CONFIG = "configs/scheduler/openpi_takeover.yaml"


def local_target(user: Optional[str] = None) -> str:
    return f"{user or getpass.getuser()}@{LOCAL_TARGET_HOST}"


@dataclass(frozen=True)
class Service:
    name: str            # master | robot | scheduler
    label: str           # 页面上的名字
    session: str         # tmux 会话名
    script: str          # scripts/remote_server/ 下的启动脚本
    port: int            # 就绪判定用的端口
    ssh_var: str         # run_*.sh 从哪个变量取 ssh 目标
    remote: bool         # False = 本机（ssh 到 127.0.0.1）
    args: Tuple[str, ...] = ()

    @property
    def script_path(self) -> str:
        return f"scripts/remote_server/{self.script}"


MASTER = Service(
    name="master", label="主臂", session="rb_master",
    script="run_x1pro_master_server.sh", port=settings_mod.MASTER_PORT,
    ssh_var="RB_MASTER_SSH", remote=False,
)
ROBOT = Service(
    name="robot", label="从臂", session="rb_robot",
    script="run_x1pro_server.sh", port=settings_mod.ROBOT_PORT,
    ssh_var="RB_ROBOT_SSH", remote=True,
)
SCHEDULER = Service(
    name="scheduler", label="调度", session="rb_scheduler",
    script="run_scheduler.sh", port=CONTROL_PORT,
    ssh_var="RB_SCHEDULER_SSH", remote=False, args=(SCHEDULER_CONFIG,),
)

# 顺序即启动顺序的依据：主臂/从臂先起，scheduler 最后（它构造时要连上前两个）
SERVICES: Tuple[Service, ...] = (MASTER, ROBOT, SCHEDULER)
BY_NAME: Dict[str, Service] = {s.name: s for s in SERVICES}
# scheduler 要连上主臂/从臂才起得来
FIRST_WAVE: Tuple[Service, ...] = (MASTER, ROBOT)
LAST: Service = SCHEDULER


def get(name: str) -> Service:
    try:
        return BY_NAME[name]
    except KeyError:
        raise KeyError(f"没有这个服务：{name}") from None


def ssh_target(service: Service, robot_ssh: Optional[str],
               user: Optional[str] = None) -> str:
    """服务跑在哪台机器上（run_*.sh 的 ssh 目标）。"""
    if not service.remote:
        return local_target(user)
    if not robot_ssh:
        raise ValueError("还没设置从臂机地址")
    return robot_ssh


def launch_env(robot_ssh: str, policy_url: str, robot_url: str,
               master_url: str, user: Optional[str] = None) -> Dict[str, str]:
    """传给 run_*.sh 的环境变量（页面上显示的值就是这里用的值）。"""
    return {
        "RB_ROBOT_SSH": robot_ssh,
        "RB_MASTER_SSH": local_target(user),
        "RB_SCHEDULER_SSH": local_target(user),
        "RB_POLICY_URL": policy_url,
        "RB_ROBOT_URL": robot_url,
        "RB_MASTER_URL": master_url,
        "RB_CONTROL_PORT": str(CONTROL_PORT),
    }


def launch_env_from_settings(s: "settings_mod.Settings",
                            user: Optional[str] = None) -> Dict[str, str]:
    missing = [k for k in settings_mod.REQUIRED_KEYS if not s.value(k)]
    if missing:
        raise ValueError("设置还不完整，缺：" + "、".join(missing))
    return launch_env(
        robot_ssh=s.value("RB_ROBOT_SSH"),
        policy_url=s.value("RB_POLICY_URL"),
        robot_url=s.value("RB_ROBOT_URL"),
        master_url=s.value("RB_MASTER_URL"),
        user=user,
    )
