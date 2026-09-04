"""X1 Pro 腰高与头部姿态的校验、读取和 SDK 下发。

这个模块刻意不在 import 阶段加载 ``x2robot``，因此启动器和测试机即使没有
安装机器人 SDK，也可以复用同一套范围校验。真正下发时才需要 SDK。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any

LIFT_MIN = 0.0
LIFT_MAX = 0.78
HEAD_YAW_MIN = -1.20
HEAD_YAW_MAX = 1.20
HEAD_PITCH_MIN = -0.06
HEAD_PITCH_MAX = 0.90

DEFAULT_LIFT = 0.40
DEFAULT_HEAD_YAW = 0.0
DEFAULT_HEAD_PITCH = 0.30


@dataclass(frozen=True)
class X1ProPose:
    lift: float
    head_yaw: float
    head_pitch: float

    def as_dict(self) -> dict[str, float]:
        return {
            "lift": self.lift,
            "head_yaw": self.head_yaw,
            "head_pitch": self.head_pitch,
        }


def _finite_float(value: Any, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} 必须是数字")  # noqa: TRY004
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} 必须是数字") from None
    if not math.isfinite(number):
        raise ValueError(f"{label} 必须是有限数字")
    return number


def validate_pose(lift: Any, head_yaw: Any, head_pitch: Any) -> X1ProPose:
    """校验并规范化 X1 Pro 姿态值；角度单位是弧度。"""
    lift_f = _finite_float(lift, "腰高")
    yaw_f = _finite_float(head_yaw, "头部 yaw")
    pitch_f = _finite_float(head_pitch, "头部 pitch")
    if not LIFT_MIN <= lift_f <= LIFT_MAX:
        raise ValueError(f"腰高超出范围 [{LIFT_MIN}, {LIFT_MAX}] m：{lift_f}")
    if not HEAD_YAW_MIN <= yaw_f <= HEAD_YAW_MAX:
        raise ValueError(
            f"头部 yaw 超出范围 [{HEAD_YAW_MIN}, {HEAD_YAW_MAX}] rad：{yaw_f}"
        )
    if not HEAD_PITCH_MIN <= pitch_f <= HEAD_PITCH_MAX:
        raise ValueError(
            f"头部 pitch 超出范围 [{HEAD_PITCH_MIN}, {HEAD_PITCH_MAX}] rad：{pitch_f}"
        )
    return X1ProPose(lift=lift_f, head_yaw=yaw_f, head_pitch=pitch_f)


def read_pose(robot) -> X1ProPose:
    """通过 x2robot SDK 读取当前腰高与头部姿态。"""
    lift = robot.lift.get_lift_position()
    head = robot.head.get_pose()
    return validate_pose(lift.position, head.yaw, head.pitch)


def apply_pose(robot, pose: X1ProPose, timeout: float = 20.0,
               poll_interval: float = 0.1) -> X1ProPose:
    """下发姿态并等待到位，最后恢复机械臂末端位姿控制模式。

    X1 的绝对腰高命令要求 ``MANIPULATOR_JOINT_POSITIONS``。无论成功失败都恢复
    ``MANIPULATOR_END_POSE``，避免一次姿态调整改变后续 robot-bridge 的控制模式。
    """
    from x2robot.sdk import (
        HeadPose,
        LiftPosition,
        ManipulatorControlMode,
        ManipulatorControlModeParam,
        RobotModeParam,
        RobotWorkMode,
    )

    pose = validate_pose(pose.lift, pose.head_yaw, pose.head_pitch)
    robot.system.set_work_mode(RobotModeParam(mode=RobotWorkMode.SDK))
    robot.head.set_pose(HeadPose(pitch=pose.head_pitch, yaw=pose.head_yaw))

    end_pose_mode = ManipulatorControlModeParam(
        mode=ManipulatorControlMode.MANIPULATOR_END_POSE
    )
    joint_mode = ManipulatorControlModeParam(
        mode=ManipulatorControlMode.MANIPULATOR_JOINT_POSITIONS
    )
    robot.robot_control.set_manipulator_control_mode(joint_mode)
    try:
        robot.lift.set_lift_position(LiftPosition(position=pose.lift))
        deadline = time.monotonic() + timeout
        current = read_pose(robot)
        while time.monotonic() < deadline:
            if (
                abs(current.lift - pose.lift) <= 0.01
                and abs(current.head_yaw - pose.head_yaw) <= 0.02
                and abs(current.head_pitch - pose.head_pitch) <= 0.02
            ):
                return current
            time.sleep(poll_interval)
            current = read_pose(robot)
        raise RuntimeError(
            f"机器人姿态在 {timeout:.0f}s 内没有到位"
            f"（目标={pose.as_dict()}，当前={current.as_dict()}）"
        )
    finally:
        robot.robot_control.set_manipulator_control_mode(end_pose_mode)
