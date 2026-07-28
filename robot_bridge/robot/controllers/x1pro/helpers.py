"""Conversion helpers for x2robot SDK messages."""

import logging
import os
from datetime import datetime
from typing import Optional

import cv2
import numpy as np
from scipy.spatial.transform import Rotation as R

logger = logging.getLogger(__name__)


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


def save_grip_plot(grip_records: list, output_dir: str) -> str:
    """Save a gripper-position-over-time plot as PNG.

    Args:
        grip_records: list of ``(t, left_grip, right_grip)`` tuples.
        output_dir: directory to write the PNG into (created if needed).

    Returns:
        Path to the saved PNG file, or ``None`` on failure.
    """
    if not grip_records:
        return None
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        times, left_grip, right_grip = zip(*grip_records)

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.plot(times, left_grip,  label="left  gripper", linewidth=0.8, alpha=0.85)
        ax.plot(times, right_grip, label="right gripper", linewidth=0.8, alpha=0.85)
        ax.axhline(y=0.0, color="gray", linestyle="--", linewidth=0.5)
        ax.axhline(y=4.5, color="gray", linestyle="--", linewidth=0.5)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("grip position (0=closed, 4.5=open)")
        ax.set_title("Gripper Position Over Time")
        ax.legend()
        ax.grid(True, alpha=0.3)

        os.makedirs(output_dir, exist_ok=True)
        path = os.path.join(
            output_dir,
            f"right_grip_plot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png",
        )
        fig.savefig(path, dpi=150, bbox_inches="tight")
        plt.close(fig)
        logger.info("Grip plot saved → %s (%d points)", path, len(grip_records))
        return path
    except Exception:
        logger.exception("Grip plot failed")
        return None
