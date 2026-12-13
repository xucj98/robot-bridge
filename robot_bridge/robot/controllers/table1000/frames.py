"""Convert the X1Pro SDK's zero-relative link6 convention to simulator poses."""

import numpy as np
from scipy.spatial.transform import Rotation

# Native motor radians convert to metres of travel for each of two fingers.
GAP_PER_RADIAN = 2 * 0.00852694


def sdk_state(world_zero, world_link, gap):
    pose = np.linalg.solve(world_zero, world_link)
    return np.r_[pose[:3, 3], Rotation.from_matrix(pose[:3, :3]).as_euler("xyz"), gap / GAP_PER_RADIAN]


def tcp_delta(command, world_zero, link_to_tcp, current_tcp):
    pose = np.eye(4)
    pose[:3, :3] = Rotation.from_euler("xyz", command[3:6]).as_matrix()
    pose[:3, 3] = command[:3]
    target = world_zero @ pose @ link_to_tcp
    translation = target[:3, 3] - current_tcp[:3, 3]
    rotation = Rotation.from_matrix(target[:3, :3] @ current_tcp[:3, :3].T).as_rotvec()
    return np.r_[translation, rotation]


def gripper_gap(command, max_gap):
    return np.clip(command * GAP_PER_RADIAN, 0, max_gap)
