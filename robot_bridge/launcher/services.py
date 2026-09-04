"""三个服务的描述符 —— 会话名、启动脚本、就绪端口。

启动器**不自己拼服务命令**，直接调 ``scripts/remote_server/run_*.sh``，
把设置里的值作为环境变量传进去。于是服务命令定义只有一份，启动器路径与手工
tmux 路径逐字相同。

三个服务各自使用页面配置的 SSH 目标；即使目标是本机，也走同一套 ssh + tmux
路径，不做特殊分支。
"""

import getpass
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

from robot_bridge.launcher import settings as settings_mod

LOCAL_TARGET_HOST = "127.0.0.1"
CONTROL_PORT = 8088          # 操作界面端口，定死（控制 UI 在这个场景里必开）
POLICY_MANAGER_PORT = 8100   # 模型管理入口；实际值可由机器环境覆盖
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
    remote: bool         # Kept in the status schema; targets are all configurable.
    args: Tuple[str, ...] = ()

    @property
    def script_path(self) -> str:
        return f"scripts/remote_server/{self.script}"


MASTER = Service(
    name="master", label="主臂", session="rb_master",
    script="run_x1pro_master_server.sh", port=settings_mod.MASTER_PORT,
    ssh_var="RB_MASTER_SSH", remote=True,
)
ROBOT = Service(
    name="robot", label="从臂", session="rb_robot",
    script="run_x1pro_server.sh", port=settings_mod.ROBOT_PORT,
    ssh_var="RB_ROBOT_SSH", remote=True,
)
SCHEDULER = Service(
    name="scheduler", label="调度", session="rb_scheduler",
    script="run_scheduler.sh", port=CONTROL_PORT,
    ssh_var="RB_SCHEDULER_SSH", remote=True, args=(SCHEDULER_CONFIG,),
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


def ssh_target(service: Service, master_ssh: Optional[str], robot_ssh: Optional[str],
               scheduler_ssh: Optional[str]) -> str:
    """服务跑在哪台机器上（run_*.sh 的 ssh 目标）。"""
    targets = {
        "master": master_ssh,
        "robot": robot_ssh,
        "scheduler": scheduler_ssh,
    }
    target = targets.get(service.name)
    if not target:
        raise ValueError(f"还没设置{service.label}机地址")
    return target


def launch_env(master_ssh: str, robot_ssh: str, scheduler_ssh: str,
               policy_url: str, robot_url: str, master_url: str) -> Dict[str, str]:
    """传给 run_*.sh 的环境变量（页面上显示的值就是这里用的值）。"""
    return {
        "RB_ROBOT_SSH": robot_ssh,
        "RB_MASTER_SSH": master_ssh,
        "RB_SCHEDULER_SSH": scheduler_ssh,
        "RB_POLICY_URL": policy_url,
        "RB_ROBOT_URL": robot_url,
        "RB_MASTER_URL": master_url,
        "RB_CONTROL_PORT": str(CONTROL_PORT),
    }


def launch_env_from_settings(s: "settings_mod.Settings",
                            user: Optional[str] = None) -> Dict[str, str]:
    # Old launcher deployments did not persist these two keys because both
    # services were fixed to localhost. Keep that environment working until
    # the operator saves the new fields once.
    master_ssh = s.value("RB_MASTER_SSH") or local_target(user)
    scheduler_ssh = s.value("RB_SCHEDULER_SSH") or local_target(user)
    required = ("RB_ROBOT_SSH", "RB_POLICY_URL", "RB_ROBOT_URL", "RB_MASTER_URL")
    missing = [k for k in required if not s.value(k)]
    if missing:
        raise ValueError("设置还不完整，缺：" + "、".join(missing))
    return launch_env(
        master_ssh=master_ssh,
        robot_ssh=s.value("RB_ROBOT_SSH"),
        scheduler_ssh=scheduler_ssh,
        policy_url=s.value("RB_POLICY_URL"),
        robot_url=s.value("RB_ROBOT_URL"),
        master_url=s.value("RB_MASTER_URL"),
    )
