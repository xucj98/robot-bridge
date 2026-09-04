"""在从臂服务启动前，通过 SSH 应用 X1 Pro 初始姿态。"""

import json
import shlex
from pathlib import Path
from typing import Any

from robot_bridge.launcher import ssh as ssh_mod
from robot_bridge.robot.x1pro_pose import X1ProPose


def apply_remote(pose: X1ProPose, target: str, home: Path | None = None,
                 timeout: float = 35.0) -> dict[str, Any]:
    """在从臂机仓库中运行一次性姿态脚本，并返回实际到位值。"""
    inner = (
        "cd ${RB_REPO:-$HOME/Projects/robot-bridge} && "
        "exec ${RB_PY:-$HOME/Projects/sdk_robot/.venv/bin/python} "
        "scripts/set_x1pro_robot_pose.py "
        f"--lift {pose.lift:.8g} "
        f"--head-yaw {pose.head_yaw:.8g} "
        f"--head-pitch {pose.head_pitch:.8g}"
    )
    proc = ssh_mod.run(target, "bash -lc " + shlex.quote(inner), home=home,
                       timeout=timeout)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout or "远端命令失败").strip().splitlines()[-1]
        raise RuntimeError(f"设置机器人初始姿态失败：{detail}")
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as e:
        raise RuntimeError(
            "机器人已执行姿态命令，但返回结果无法解析：" + proc.stdout.strip()
        ) from e
