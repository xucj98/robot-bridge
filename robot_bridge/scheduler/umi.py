"""Real-robot scheduler for UMI (XRZero-G0) pick_and_place checkpoints.

Trained checkpoint: ``pi05_umi_pick_place`` (config cwy-dev). State is a
single-frame 12D rot6d relative to the episode's first pose; actions are
relative-to-current (pos+rotvec+gripper), output as (H, 14)
[left pos3+rotvec3+gripper1, right pos3+rotvec3+gripper1].

Why this is simpler than the sm2sm scheduler:
  - The relative-rot6d conversion happens inside UmiInputs (part of the
    trained policy's input transform). The scheduler only feeds RAW
    fields (follow_*_pos/rotvec/gripper + demo_start) and the policy
    converts internally.
  - No master/slave split, no history/future, no phase; single-frame state.

Pose format conventions (x1pro controller):
  - Controller slave_state / execute arms use 14D rows:
        [pos_l(3) euler_l(3) grip_l(1) pos_r(3) euler_r(3) grip_r(1)]
    where euler is intrinsic 'xyz' (roll, pitch, yaw).
  - The trained policy expects/outputs ROTVEC (not euler). So the scheduler
    converts euler<->rotvec at the boundary.

Deployment transform (the non-trivial part):
  The model outputs RELATIVE actions (Δ = inv(T_cur) @ T_target). To send
  to the robot we compose back to absolute base-frame poses:
      T_target_base = T_current_base @ Δ_relative
  then convert back to pos+euler+gripper for the controller.

EE-frame alignment (TODO, only fixable on real robot):
  If the UMI data's end-effector frame convention differs from the robot
  SDK's get_end_pose frame, a fixed rotation R_align must be applied:
      T_target = T_cur @ R_align @ Δ @ R_align^-1   (rotation only)
  Set EE_ALIGN_QUAT to the calibration quaternion once known; identity
  (None) means "frames already aligned". Test on robot first.

Keyboard:
    r      — toggle recording
    s      — toggle single-step (Enter releases next step)
    h      — homing (reset demo_start to current pose)
    [ / ]  — decrease / increase latency_step
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, Optional

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from robot_bridge.scheduler.base import SchedulerBase
from robot_bridge.utils.keyboard import KeyboardListener

logger = logging.getLogger(__name__)


# TODO(real-robot): set to a fixed [qx,qy,qz,qw] if EE frames are misaligned.
# Identity (None) assumes UMI data EE frame == robot SDK EE frame.
EE_ALIGN_QUAT: Optional[np.ndarray] = None


# ------------------------------------------------------------------
# Pose helpers (scipy, self-contained)
# ------------------------------------------------------------------
def _pose6_euler_to_mat(pose6: np.ndarray) -> np.ndarray:
    """[x,y,z, r,p,y] (euler xyz) -> 4x4."""
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = pose6[:3]
    T[:3, :3] = Rot.from_euler("xyz", pose6[3:6]).as_matrix()
    return T


def _mat_to_pose6_euler(T: np.ndarray) -> np.ndarray:
    """4x4 -> [x,y,z, r,p,y] (euler xyz)."""
    return np.concatenate([T[:3, 3], Rot.from_matrix(T[:3, :3]).as_euler("xyz")])


def _euler_to_rotvec(euler: np.ndarray) -> np.ndarray:
    return Rot.from_euler("xyz", euler).as_rotvec()


def _align_mat() -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    if EE_ALIGN_QUAT is not None:
        T[:3, :3] = Rot.from_quat(EE_ALIGN_QUAT).as_matrix()
    return T


def _apply_relative(current_pose6_euler: np.ndarray, rel_pose6_rotvec: np.ndarray) -> np.ndarray:
    """Absolute target (euler) = T_current @ Δ_relative.

    current_pose6_euler: [x,y,z, r,p,y] (base frame, from robot SDK).
    rel_pose6_rotvec: [dx,dy,dz, rx,ry,rz] (relative translation + rotvec).
    Returns absolute [x,y,z, r,p,y] (euler) for the controller.
    """
    T_cur = _pose6_euler_to_mat(current_pose6_euler)
    d_rel = np.eye(4, dtype=np.float64)
    d_rel[:3, 3] = rel_pose6_rotvec[:3]
    d_rel[:3, :3] = Rot.from_rotvec(rel_pose6_rotvec[3:6]).as_matrix()
    R = _align_mat()
    T_target = T_cur @ R @ d_rel @ np.linalg.inv(R)
    return _mat_to_pose6_euler(T_target)


# ------------------------------------------------------------------
# Action interpolation (pos linear, rotation SLERP, gripper linear)
# ------------------------------------------------------------------
def interpolate_actions(actions: np.ndarray, factor: int) -> np.ndarray:
    """Interpolate (N, 14) action trajectory by `factor`.

    Row layout (controller convention): [pos_l(3) euler_l(3) grip_l(1)
    pos_r(3) euler_r(3) grip_r(1)].
    Position + gripper: linear. Rotation: euler->quat->SLERP->euler.
    """
    if factor <= 1 or len(actions) < 2:
        return actions
    n = len(actions)
    target_n = (n - 1) * factor + 1
    out = np.zeros((target_n, 14), dtype=np.float32)
    orig_idx = np.arange(n)
    target_idx = np.linspace(0, n - 1, target_n)
    for arm in (0, 1):
        off = arm * 7
        # position (0,1,2) + gripper (6): linear
        for col in (0, 1, 2, 6):
            out[:, off + col] = np.interp(target_idx, orig_idx, actions[:, off + col])
        # rotation (3,4,5 = euler xyz): SLERP via quaternion
        quats = Rot.from_euler("xyz", actions[:, off + 3:off + 6]).as_quat()  # (n,4)
        interp_quats = np.zeros((target_n, 4))
        for i in range(4):
            interp_quats[:, i] = np.interp(target_idx, orig_idx, quats[:, i])
        interp_quats /= np.linalg.norm(interp_quats, axis=1, keepdims=True)
        out[:, off + 3:off + 6] = Rot.from_quat(interp_quats).as_euler("xyz")
    return out


class UmiScheduler(SchedulerBase):
    """Scheduler for UMI pick_and_place checkpoints (relative rot6d).

    Config params:
        latency_step: pipeline latency in policy steps (0 = synchronous).
        move_steps: predicted steps executed per inference.
        control_hz: robot control loop frequency (default 100).
        prompt: task prompt string (default "pick and place").
    """

    def __init__(
        self,
        policy_url: str,
        robot_url: str,
        *,
        latency_step: int = 4,
        move_steps: int = 10,
        control_hz: float = 100.0,
        prompt: str = "pick and place",
        image_format: Optional[Dict[str, Any]] = None,
        single_step: bool = False,
        debug_iterations: int = 0,
        control_port: Optional[int] = None,
        cli_overrides=frozenset(),
        **kwargs,
    ):
        if latency_step < 0:
            raise ValueError(f"Invalid latency_step: {latency_step}")
        # Defaults MUST be set BEFORE super().__init__(): the 147 SchedulerBase
        # calls self.init_state() at the end of __init__, and init_state reads
        # these attributes.
        self._latency_step = latency_step
        self._move_steps = move_steps
        self._control_hz = float(control_hz)
        self._prompt_config = prompt
        self._single_step = single_step
        self._step_event = threading.Event()

        self._policy_hz: float = 10.0
        self._action_horizon: int = 10
        self._interpolate_factor: int = 10
        self._prompt: str = prompt
        self._demo_start_left: Optional[np.ndarray] = None
        self._demo_start_right: Optional[np.ndarray] = None
        self._auto_starting = True
        self._iter_latency = self._latency_step
        self._image_format = image_format

        # NOTE: this scheduler targets the older SchedulerBase on the
        # deployment host (no control_hz/initial_phase/single_step kwargs).
        super().__init__(
            policy_url=policy_url,
            robot_url=robot_url,
            debug_iterations=debug_iterations,
            control_port=control_port,
            cli_overrides=cli_overrides,
        )

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------
    def init_state(self):
        # policy_hz / action_horizon come from checkpoint metadata;
        # resolve_image_format exists on this SchedulerBase version.
        self._policy_hz = float(self._policy_meta.get("policy_hz", self._policy_hz))
        self._action_horizon = int(self._policy_meta.get("action_horizon", self._action_horizon))
        self._interpolate_factor = max(1, int(round(self._control_hz / self._policy_hz)))
        if hasattr(self, "resolve_image_format"):
            self._image_format = self.resolve_image_format(self._image_format)
        self._prompt = self._prompt_config or (self._policy_meta.get("prompts") or [""])[0]
        logger.info(
            "UmiScheduler: latency_step=%d move_steps=%d horizon=%d "
            "policy_hz=%.1f control_hz=%.1f interpolate_factor=%d",
            self._latency_step, self._move_steps, self._action_horizon,
            self._policy_hz, self._control_hz, self._interpolate_factor,
        )
        if EE_ALIGN_QUAT is None:
            logger.warning(
                "EE_ALIGN_QUAT is None — assuming UMI EE frame == robot SDK EE frame. "
                "If the robot's rotation is wrong on first run, calibrate and set EE_ALIGN_QUAT."
            )

    def setup_keyboard_handlers(self, kl: KeyboardListener):
        kl.register("s", self._on_key_s)
        kl.register("h", self._homing)
        kl.register("[", lambda: self._adjust_latency(-1))
        kl.register("]", lambda: self._adjust_latency(+1))

    def _on_key_s(self):
        self._single_step = not self._single_step
        logger.info("single_step=%s", self._single_step)

    def _adjust_latency(self, delta: int):
        self._latency_step = max(0, self._latency_step + delta)
        logger.info("latency_step=%d", self._latency_step)

    def _homing(self):
        """Reset demo_start to the current pose (re-anchor the episode)."""
        self._demo_start_left = None
        self._demo_start_right = None
        self._auto_starting = True
        logger.info("Homing: demo_start reset; will re-anchor on next observation.")

    # ------------------------------------------------------------------
    # Observation request -> policy obs
    # ------------------------------------------------------------------
    def build_obs_request(self) -> Dict[str, Any]:
        """Request latest images + current slave_state (single frame).

        UmiInputs needs single-frame state (no history/future), so ask
        the controller for just the latest pose+gripper.
        """
        return {
            "cmd": "get_obs",
            "slave_state_ts": [0.0],   # single latest sample
            "image_ts": [0.0],         # single latest frame per camera
        }

    def _slave_row_to_fields(self, row: np.ndarray) -> Dict[str, np.ndarray]:
        """Split 14D slave_state row -> per-arm fields + rotvec.

        row = [pos_l(3) euler_l(3) grip_l(1) pos_r(3) euler_r(3) grip_r(1)]
        """
        pos_l = np.asarray(row[0:3], dtype=np.float32)
        euler_l = np.asarray(row[3:6], dtype=np.float64)
        grip_l = np.float32(row[6])
        pos_r = np.asarray(row[7:10], dtype=np.float32)
        euler_r = np.asarray(row[10:13], dtype=np.float64)
        grip_r = np.float32(row[13])
        return {
            "follow_left_pos": pos_l,
            "follow_left_rotvec": _euler_to_rotvec(euler_l).astype(np.float32),
            "follow_left_gripper": np.array([grip_l], dtype=np.float32),
            "follow_right_pos": pos_r,
            "follow_right_rotvec": _euler_to_rotvec(euler_r).astype(np.float32),
            "follow_right_gripper": np.array([grip_r], dtype=np.float32),
            "_pose6_left_euler": np.concatenate([pos_l, euler_l]),   # for action compose
            "_pose6_right_euler": np.concatenate([pos_r, euler_r]),
            "_gripper_left": grip_l,
            "_gripper_right": grip_r,
        }

    def build_policy_obs(self, robot_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Build the obs dict the trained policy's UmiInputs expects.

        Single-frame: images + current follow_* + demo_start (first frame).
        """
        slave = np.asarray(robot_obs["slave_state"], dtype=np.float32)
        if slave.ndim == 2:
            slave = slave[-1]   # take latest
        fields = self._slave_row_to_fields(slave)

        # Record demo_start on first autonomous observation
        if self._demo_start_left is None:
            self._demo_start_left = np.concatenate(
                [fields["follow_left_pos"], fields["follow_left_rotvec"]]).astype(np.float32)
            self._demo_start_right = np.concatenate(
                [fields["follow_right_pos"], fields["follow_right_rotvec"]]).astype(np.float32)
            logger.info("demo_start recorded (left=%s right=%s)",
                        self._demo_start_left, self._demo_start_right)

        images = robot_obs["images"]
        if self._image_format is not None and self._image_format.get("encoding") == "jpeg":
            from robot_bridge.utils.image import decode_jpeg
            images = {name: decode_jpeg(data) for name, data in images.items()}

        return {
            "images": {
                "left_wrist_view": np.asarray(images["left_wrist_view"][-1], dtype=np.uint8),
                "face_view": np.asarray(images["face_view"][-1], dtype=np.uint8),
                "right_wrist_view": np.asarray(images["right_wrist_view"][-1], dtype=np.uint8),
            },
            "follow_left_pos": fields["follow_left_pos"],
            "follow_left_rotvec": fields["follow_left_rotvec"],
            "follow_left_gripper": fields["follow_left_gripper"],
            "follow_right_pos": fields["follow_right_pos"],
            "follow_right_rotvec": fields["follow_right_rotvec"],
            "follow_right_gripper": fields["follow_right_gripper"],
            "demo_start_pose_left": self._demo_start_left,
            "demo_start_pose_right": self._demo_start_right,
            "prompt": self._prompt,
        }

    # ------------------------------------------------------------------
    # Policy result -> robot execute
    # ------------------------------------------------------------------
    def build_act_request(self, policy_result: Dict[str, Any], robot_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Apply relative actions: T_target = T_current @ Δ. Interpolate. Execute.

        policy_result["actions"]: (H, 14) relative =
            [left pos3+rotvec3+gripper1, right pos3+rotvec3+gripper1].
        Output (for controller): (M, 14) absolute =
            [pos_l(3) euler_l(3) grip_l(1) pos_r(3) euler_r(3) grip_r(1)].
        """
        actions = np.asarray(policy_result["actions"], dtype=np.float32)
        if actions.ndim == 1:
            actions = actions[None, :]
        if actions.shape[-1] != 14:
            logger.warning("Expected actions last-dim=14, got %s; slicing first 14", actions.shape)
            actions = actions[..., :14]

        start = self._iter_latency
        end = start + self._move_steps
        chunk = actions[start:end]   # (move_steps, 14) relative, rotvec

        # Current absolute poses (euler) from robot_obs slave_state latest
        slave = np.asarray(robot_obs["slave_state"], dtype=np.float32)
        if slave.ndim == 2:
            slave = slave[-1]
        cur_left_euler = np.concatenate([slave[0:3], slave[3:6]])    # pos+euler (6,)
        cur_right_euler = np.concatenate([slave[7:10], slave[10:13]])
        cur_grip_l = float(slave[6])
        cur_grip_r = float(slave[13])

        # Compose each relative step -> absolute pos+euler+gripper (14)
        # NOTE: open-loop chunk — each step's Δ is applied to the SAME current
        # pose. For receding-horizon (re-infer each step) set move_steps=1.
        exec_actions = np.zeros((len(chunk), 14), dtype=np.float32)
        for i, row in enumerate(chunk):
            # left: rel pos+rotvec (row[0:6]) + gripper (row[6])
            target_left = _apply_relative(cur_left_euler, row[0:6])  # pos+euler (6,)
            exec_actions[i, 0:3] = target_left[:3]
            exec_actions[i, 3:6] = target_left[3:6]
            exec_actions[i, 6] = row[6]
            # right: rel pos+rotvec (row[7:13]) + gripper (row[13])
            target_right = _apply_relative(cur_right_euler, row[7:13])
            exec_actions[i, 7:10] = target_right[:3]
            exec_actions[i, 10:13] = target_right[3:6]
            exec_actions[i, 13] = row[13]

        # Prepend current pose as interpolation anchor, then interpolate
        anchor = np.empty(14, dtype=np.float32)
        anchor[0:6] = cur_left_euler
        anchor[6] = cur_grip_l
        anchor[7:13] = cur_right_euler
        anchor[13] = cur_grip_r

        interp_input = np.concatenate([anchor[None, :], exec_actions], axis=0)
        if self._interpolate_factor > 1:
            exec_actions = interpolate_actions(interp_input, self._interpolate_factor)[1:]

        self._auto_starting = False
        return {"cmd": "execute", "actions": {"arms": exec_actions}, "blocking": False}

    # ------------------------------------------------------------------
    # Status (optional, for UI)
    # ------------------------------------------------------------------
    def get_status(self) -> Dict[str, Any]:
        return {
            "latency_step": self._latency_step,
            "move_steps": self._move_steps,
            "policy_hz": self._policy_hz,
            "interpolate_factor": self._interpolate_factor,
            "demo_start_left": self._demo_start_left.tolist() if self._demo_start_left is not None else None,
            "prompt": self._prompt,
        }

    def control_actions(self) -> Dict[str, Any]:
        return {}
