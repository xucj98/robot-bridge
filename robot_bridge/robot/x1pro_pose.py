"""X1 Pro lift and head-pose validation and SDK helpers.

The x2robot SDK is imported lazily so schedulers and test hosts can reuse the
range validation without installing the robot runtime.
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

# The SDK reports measured positions as float32-like values.  At a mechanical
# limit, readback can therefore land a few micrometres / microradians outside
# the configured command range (for example 0.7800059 m for a 0.78 m lift
# target).  Keep command validation strict, but tolerate this small readback
# noise and clamp it back to the advertised limit.
LIFT_READBACK_TOLERANCE = 1e-3
HEAD_READBACK_TOLERANCE = 1e-3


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
        raise ValueError(f"{label} must be a number")  # noqa: TRY004
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{label} must be a number") from None
    if not math.isfinite(number):
        raise ValueError(f"{label} must be finite")
    return number


def validate_pose(lift: Any, head_yaw: Any, head_pitch: Any) -> X1ProPose:
    """Validate and normalize an X1 Pro pose; angles are in radians."""
    lift_f = _finite_float(lift, "lift")
    yaw_f = _finite_float(head_yaw, "head yaw")
    pitch_f = _finite_float(head_pitch, "head pitch")
    if not LIFT_MIN <= lift_f <= LIFT_MAX:
        raise ValueError(f"lift outside [{LIFT_MIN}, {LIFT_MAX}] m: {lift_f}")
    if not HEAD_YAW_MIN <= yaw_f <= HEAD_YAW_MAX:
        raise ValueError(
            f"head yaw outside [{HEAD_YAW_MIN}, {HEAD_YAW_MAX}] rad: {yaw_f}"
        )
    if not HEAD_PITCH_MIN <= pitch_f <= HEAD_PITCH_MAX:
        raise ValueError(
            f"head pitch outside [{HEAD_PITCH_MIN}, {HEAD_PITCH_MAX}] rad: {pitch_f}"
        )
    return X1ProPose(lift=lift_f, head_yaw=yaw_f, head_pitch=pitch_f)


def _normalize_readback(
    value: Any,
    label: str,
    lower: float,
    upper: float,
    tolerance: float,
) -> float:
    """Validate an SDK measurement and clamp only small boundary noise."""
    number = _finite_float(value, label)
    if number < lower - tolerance or number > upper + tolerance:
        raise ValueError(f"{label} outside [{lower}, {upper}]: {number}")
    return min(max(number, lower), upper)


def read_pose(robot) -> X1ProPose:
    """Read the current lift and head pose through the x2robot SDK."""
    lift = robot.lift.get_lift_position()
    head = robot.head.get_pose()
    return X1ProPose(
        lift=_normalize_readback(
            lift.position, "lift", LIFT_MIN, LIFT_MAX, LIFT_READBACK_TOLERANCE
        ),
        head_yaw=_normalize_readback(
            head.yaw,
            "head yaw",
            HEAD_YAW_MIN,
            HEAD_YAW_MAX,
            HEAD_READBACK_TOLERANCE,
        ),
        head_pitch=_normalize_readback(
            head.pitch,
            "head pitch",
            HEAD_PITCH_MIN,
            HEAD_PITCH_MAX,
            HEAD_READBACK_TOLERANCE,
        ),
    )


def apply_pose(
    robot,
    pose: X1ProPose,
    timeout: float = 20.0,
    poll_interval: float = 0.1,
) -> X1ProPose:
    """Apply a pose, wait for arrival, and restore end-pose arm control."""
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
            f"robot pose did not arrive within {timeout:.0f}s "
            f"(target={pose.as_dict()}, current={current.as_dict()})"
        )
    finally:
        robot.robot_control.set_manipulator_control_mode(end_pose_mode)
