"""X2Robot controller — wraps the x2robot SDK for the X1 Pro robot.

Requires the ``x2robot`` package (installed from whl in the robot's
Python environment).  All x2robot imports are lazy so this module can
be imported without the SDK installed.
"""


import logging
from typing import Any, Dict

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

from robot_bridge.robot.controllers.base import RobotControllerBase

logger = logging.getLogger(__name__)


def _pose_stamped_to_array(pose_stamped, gripper: float) -> np.ndarray:
    """Convert x2robot PoseStamped + gripper → [x, y, z, r, p, y, gripper]."""
    if hasattr(pose_stamped, "pose"):
        pose = pose_stamped.pose
    else:
        pose = pose_stamped

    pos = [pose.position.x, pose.position.y, pose.position.z]
    quat = [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]

    norm = np.linalg.norm(quat)
    if norm < 1e-6 or np.any(np.isnan(quat)) or np.any(np.isinf(quat)):
        quat = [0.0, 0.0, 0.0, 1.0]
    else:
        quat = (np.array(quat) / norm).tolist()

    euler = R.from_quat(quat).as_euler("xyz").tolist()
    return np.array(pos + euler + [gripper], dtype=np.float32)


def _array_to_pose_msg(arr: np.ndarray):
    """Convert [x, y, z, r, p, y] → x2robot Pose (position + quaternion)."""
    from x2robot.geometry_msgs import Pose, Point, Quaternion

    pos = arr[:3]
    euler = arr[3:6]
    quat = R.from_euler("xyz", euler).as_quat().tolist()
    return Pose(
        position=Point(x=float(pos[0]), y=float(pos[1]), z=float(pos[2])),
        orientation=Quaternion(
            x=float(quat[0]), y=float(quat[1]), z=float(quat[2]), w=float(quat[3])
        ),
    )


def _clip_gripper(value: float, lo: float = 0.0, hi: float = 4.5) -> float:
    return float(max(lo, min(hi, value)))


class X2RobotController(RobotControllerBase):
    """Controller for the X1 Pro robot via x2robot SDK.

    Config params:
        sdk_url: x2robot connection URL, e.g. ``x2://192.168.31.174:50051``.
    """

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        sdk_url = config.get("sdk_url", "x2://192.168.31.174:50051")

        from x2robot import connect
        from x2robot.sdk import (
            RobotModeParam,
            RobotWorkMode,
            ManipulatorControlMode,
            ManipulatorControlModeParam,
        )

        self._robot = connect(sdk_url)
        logger.info("Connected to robot at %s", sdk_url)
        logger.info("Robot model: %s", self._robot.get_robot_model())

        self._robot.system.set_work_mode(RobotModeParam(mode=RobotWorkMode.SDK))
        self._robot.robot_control.set_manipulator_control_mode(
            ManipulatorControlModeParam(mode=ManipulatorControlMode.MANIPULATOR_END_POSE)
        )
        logger.info("Robot in SDK mode, END_POSE control")

    def get_obs(self) -> Dict[str, Any]:
        """Collect a single observation snapshot."""
        l_pose = self._robot.left_arm.get_end_pose()
        r_pose = self._robot.right_arm.get_end_pose()
        l_gripper = self._robot.left_gripper.get_position().position
        r_gripper = self._robot.right_gripper.get_position().position

        slave_state = np.concatenate([
            _pose_stamped_to_array(l_pose, l_gripper),
            _pose_stamped_to_array(r_pose, r_gripper),
        ])

        def _decode(img_msg) -> np.ndarray:
            np_arr = np.frombuffer(bytes(img_msg.data), np.uint8)
            img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
            return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

        face_img = _decode(self._robot.head_camera.get_rgb_image())
        left_img = _decode(self._robot.left_arm_camera.get_raw_image())
        right_img = _decode(self._robot.right_arm_camera.get_raw_image())

        return {
            "images": {
                "face_view": face_img,
                "left_wrist_view": left_img,
                "right_wrist_view": right_img,
            },
            "slave_state": slave_state,
            "grippers": np.array([l_gripper, r_gripper], dtype=np.float32),
        }

    def execute_one_step(self, action: Dict[str, np.ndarray]):
        """Execute one control step.

        Args:
            action: dict with key "arms" → (14,) [left(7), right(7)].
        """
        from x2robot.sdk import GripperPosition

        arms = action["arms"]
        left = arms[:7]
        right = arms[7:14]

        self._robot.left_arm.set_end_pose(_array_to_pose_msg(left[:6]))
        self._robot.right_arm.set_end_pose(_array_to_pose_msg(right[:6]))
        self._robot.left_gripper.set_position(
            GripperPosition(position=_clip_gripper(left[6]))
        )
        self._robot.right_gripper.set_position(
            GripperPosition(position=_clip_gripper(right[6]))
        )

    def homing(self):
        self._robot.robot_control.homing()
