"""Conversion helpers for x2robot SDK messages."""

from typing import Optional

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R


def pose_to_array(pose) -> np.ndarray:
    """Convert x2robot Pose -> [x, y, z, r, p, y] (6,)."""
    pos = [pose.position.x, pose.position.y, pose.position.z]
    quat = [pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w]

    norm = np.linalg.norm(quat)
    if norm < 1e-6 or np.any(np.isnan(quat)) or np.any(np.isinf(quat)):
        quat = [0.0, 0.0, 0.0, 1.0]
    else:
        quat = (np.array(quat) / norm).tolist()

    euler = R.from_quat(quat).as_euler("xyz").tolist()
    return np.array(pos + euler, dtype=np.float32)


def pose_stamped_to_array(pose_stamped) -> np.ndarray:
    """Convert x2robot PoseStamped -> [x, y, z, r, p, y] (6,)."""
    pose = pose_stamped.pose if hasattr(pose_stamped, "pose") else pose_stamped
    return pose_to_array(pose)


def extract_ts(msg) -> Optional[float]:
    """Extract SDK timestamp from header.stamp."""
    if hasattr(msg, "header") and msg.header is not None:
        if hasattr(msg.header, "stamp") and msg.header.stamp is not None:
            return float(msg.header.stamp.sec) + float(msg.header.stamp.nanosec) / 1e9
    return None


def decode_jpeg_bytes(data: bytes) -> np.ndarray:
    """Decode JPEG bytes -> (H, W, 3) uint8 RGB."""
    np_arr = np.frombuffer(data, np.uint8)
    img = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img is None:
        raise RuntimeError("JPEG decode failed")
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def array_to_pose_msg(arr: np.ndarray):
    """Convert [x, y, z, r, p, y] -> x2robot Pose."""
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


def clip_gripper(value: float, lo: float = 0.0, hi: float = 4.5) -> float:
    return float(max(lo, min(hi, value)))


def quat_to_euler_xyz(quat) -> list:
    """Convert quaternion [x, y, z, w] to euler angles (intrinsic xyz)."""
    q = np.array(quat, dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm < 1e-6:
        return [0.0, 0.0, 0.0]
    return R.from_quat(q / norm).as_euler("xyz").tolist()


def pack_arms(left_pose, left_gripper, right_pose, right_gripper):
    """Pack one or many pairs of xyz, Euler xyz and native gripper readings."""
    return np.concatenate((
        left_pose, np.expand_dims(left_gripper, -1),
        right_pose, np.expand_dims(right_gripper, -1),
    ), axis=-1).astype(np.float32)


def split_arms(action):
    return action[..., :7], action[..., 7:14]


def state_from_transforms(pose, gripper):
    """Convert a batch of zero-relative link transforms to SDK states."""
    rotations = pose[:, :, :3, :3].reshape(-1, 3, 3)
    good = np.isfinite(rotations).all(axis=(1, 2))
    angles = np.full((len(rotations), 3), np.nan)
    if good.any():
        angles[good] = R.from_matrix(rotations[good]).as_euler("xyz")
    arms = np.concatenate((pose[:, :, :3, 3], angles.reshape(-1, 2, 3)), axis=-1)
    return pack_arms(arms[:, 0], gripper[:, 0], arms[:, 1], gripper[:, 1])


def transforms_from_action(action):
    arms = np.stack(split_arms(action), axis=1)
    pose = np.broadcast_to(np.eye(4), (*arms.shape[:2], 4, 4)).copy()
    pose[:, :, :3, 3] = arms[:, :, :3]
    pose[:, :, :3, :3] = R.from_euler("xyz", arms[:, :, 3:6].reshape(-1, 3)).as_matrix().reshape(-1, 2, 3, 3)
    return pose, arms[:, :, 6]
