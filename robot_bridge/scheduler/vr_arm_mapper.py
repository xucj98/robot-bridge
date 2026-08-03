"""Shared VR arm mapping logic for teleop and takeover schedulers.

Both ``vr_x1pro_teleop.py`` (pure teleop) and
``openpi_sm2sm_async_vr_takeover.py`` (autonomous <-> teleop switching)
inherit this mixin so that VR-to-robot-arm mapping, filtering, suppression,
and limiting are maintained in one place.
"""

import logging
import math
import threading
from typing import Any, Dict, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as Rot


logger = logging.getLogger(__name__)


# PICO headset -> robot world (X-forward, Y-left, Z-up).
R_HEADSET_TO_WORLD = Rot.from_matrix(
    np.array([
        [0, 0, 1],
        [1, 0, 0],
        [0, 1, 0],
    ])
)

CONTROLLER_ON_THRESHOLD = 0.9
CONTROLLER_OFF_THRESHOLD = 0.7
GRIPPER_OPEN_POS = 4.5
GRIPPER_CLOSE_POS = 0.0
CONTROL_RATE_HZ = 100.0

POS_DEAD_ZONE = 0.003
ROT_DEAD_ZONE = 0.008

ROT_SCALE = 1.0

ROT_SUPPRESS_THRESH = 0.02
ROT_SUPPRESS_RANGE = 0.15
ROT_ACTIVE_THRESH = 0.5

POS_SUPPRESS_THRESH = 1.0
POS_SUPPRESS_RANGE = 2.0

POS_MIN_CUTOFF = 1.0
POS_BETA = 0.05
ROT_MIN_CUTOFF = 1.0
ROT_BETA = 0.05

MAX_POS_SPEED = 5.0
MAX_ROT_SPEED = 6.0
MAX_POS_ACCEL = 20.0
MAX_ROT_ACCEL = 60.0

_ARM_SIDES = ("left", "right")


def calc_gripper_position(trigger: float) -> float:
    t = float(np.clip(trigger, 0.0, 1.0))
    return GRIPPER_CLOSE_POS + (GRIPPER_OPEN_POS - GRIPPER_CLOSE_POS) * t


def _apply_deadzone(v: np.ndarray, d: float) -> np.ndarray:
    out = np.zeros_like(v, dtype=float)
    mag = np.abs(v)
    mask = mag > d
    out[mask] = v[mask] - np.sign(v[mask]) * d
    return out


def _apply_rotation_deadzone(rotvec: np.ndarray, d: float) -> np.ndarray:
    angle = float(np.linalg.norm(rotvec))
    if angle <= d:
        return np.zeros(3, dtype=float)
    return np.asarray(rotvec, dtype=float) * ((angle - d) / angle)


def _controller_local_rotvec(reference: Rot, current: Rot) -> np.ndarray:
    return _apply_rotation_deadzone(
        (reference.inv() * current).as_rotvec(), ROT_DEAD_ZONE
    )


def _compose_local_rotation(reference: Rot, rotvec: np.ndarray, gain: float) -> Rot:
    return reference * Rot.from_rotvec(np.asarray(rotvec, dtype=float) * gain)


def _limit_rotation_step(origin: Rot, target: Rot, max_angle: float) -> Rot:
    step = (origin.inv() * target).as_rotvec()
    angle = float(np.linalg.norm(step))
    if angle <= max_angle or angle == 0.0:
        return target
    return origin * Rot.from_rotvec(step * (max_angle / angle))


def _limit_angular_acceleration(
    origin: Rot,
    target: Rot,
    previous_omega: np.ndarray,
    dt: float,
    max_speed: float,
    max_accel: float,
) -> Tuple[Rot, np.ndarray]:
    desired_omega = (origin.inv() * target).as_rotvec() / dt
    omega_delta = desired_omega - previous_omega
    delta_norm = float(np.linalg.norm(omega_delta))
    max_delta = max_accel * dt
    if delta_norm > max_delta:
        omega_delta = omega_delta * (max_delta / delta_norm)
    omega = previous_omega + omega_delta
    speed = float(np.linalg.norm(omega))
    if speed > max_speed:
        omega = omega * (max_speed / speed)
    return origin * Rot.from_rotvec(omega * dt), omega


def _smoothing_factor(dt: float, cutoff: float) -> float:
    r = 2.0 * math.pi * cutoff * dt
    return r / (r + 1.0)


class _OneEuroFilter1D:
    def __init__(self, x0, dt, min_cutoff, beta, d_cutoff=1.0):
        self._dt = float(dt)
        self._min_cutoff = float(min_cutoff)
        self._beta = float(beta)
        self._d_cutoff = float(d_cutoff)
        self._x_prev = float(x0)
        self._dx_prev = 0.0

    def __call__(self, x):
        a_d = _smoothing_factor(self._dt, self._d_cutoff)
        dx = (x - self._x_prev) / self._dt
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self._min_cutoff + self._beta * abs(dx_hat)
        a = _smoothing_factor(self._dt, cutoff)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


class _VectorOneEuro:
    def __init__(self, x0_vec, dt, **kw):
        self._f = [_OneEuroFilter1D(float(x0_vec[i]), dt, **kw)
                   for i in range(len(x0_vec))]

    def __call__(self, x_vec):
        return np.array(
            [self._f[i](float(x_vec[i])) for i in range(len(self._f))],
            dtype=float,
        )


class _RotationOneEuro:
    def __init__(self, rot0: Rot, dt: float, min_cutoff: float, beta: float,
                 d_cutoff: float = 1.0):
        self._rot_prev = rot0
        self._dt = float(dt)
        self._min_cutoff = float(min_cutoff)
        self._beta = float(beta)
        self._d_cutoff = float(d_cutoff)
        self._omega_prev = np.zeros(3, dtype=float)

    def __call__(self, target: Rot) -> Rot:
        error = (self._rot_prev.inv() * target).as_rotvec()
        omega = error / self._dt
        a_d = _smoothing_factor(self._dt, self._d_cutoff)
        omega_hat = a_d * omega + (1.0 - a_d) * self._omega_prev
        cutoff = self._min_cutoff + self._beta * float(np.linalg.norm(omega_hat))
        alpha = _smoothing_factor(self._dt, cutoff)
        self._rot_prev = self._rot_prev * Rot.from_rotvec(alpha * error)
        self._omega_prev = omega_hat
        return self._rot_prev


class VrArmMapper:
    """Mixin: VR controller -> robot arm mapping with filtering + limits.

    Provides ``_vr_controller_world``, ``_update_arm``, ``_build_action``,
    and ``_init_arm_state`` — shared by both teleop and takeover schedulers.

    Subclasses must call ``_init_arm_state()`` in their ``__init__`` and
    must set ``self._scale``, ``self._rot_scale``, ``self._dt``, and
    ``self._flip_xy`` (bool) before using the mapping methods.
    """

    _FLIP_XY = Rot.from_matrix(np.diag([-1.0, -1.0, 1.0]))

    def _init_arm_state(self):
        self._active = {s: False for s in _ARM_SIDES}
        self._ref_end_pos = {s: None for s in _ARM_SIDES}
        self._ref_end_rot = {s: None for s in _ARM_SIDES}
        self._ref_ctrl_pos = {s: None for s in _ARM_SIDES}
        self._ref_ctrl_rot = {s: None for s in _ARM_SIDES}
        self._prev_ctrl_pos = {s: None for s in _ARM_SIDES}
        self._prev_ctrl_rot = {s: None for s in _ARM_SIDES}
        self._ema_pos_speed = {s: 0.0 for s in _ARM_SIDES}
        self._ema_rot_speed = {s: 0.0 for s in _ARM_SIDES}
        self._one_euro_pos = {s: None for s in _ARM_SIDES}
        self._one_euro_rot = {s: None for s in _ARM_SIDES}
        self._recenter_requested = {s: False for s in _ARM_SIDES}
        self._prev_target_pos = {s: None for s in _ARM_SIDES}
        self._prev_target_rot = {s: None for s in _ARM_SIDES}
        self._prev_target_omega = {s: np.zeros(3, dtype=float) for s in _ARM_SIDES}
        self._hold_pos = {s: None for s in _ARM_SIDES}
        self._hold_rot = {s: None for s in _ARM_SIDES}
        # Per-axis direction flips (keyboard 1-6).
        # 1=X(left/right) 2=Y(fwd/back) 3=Z(up/down)
        # 4=roll 5=pitch 6=yaw
        self._flip_x = False
        self._flip_y = False
        self._flip_z = False
        self._flip_roll = True   # J4 reversed
        self._flip_pitch = True  # J5 reversed
        self._flip_yaw = False   # J6
        self._lock = threading.Lock()
        self._dbg = 0
        self._vr_lost = False

    def _reset_arm(self, side: str):
        self._ref_end_pos[side] = None
        self._ref_end_rot[side] = None
        self._ref_ctrl_pos[side] = None
        self._ref_ctrl_rot[side] = None
        self._prev_ctrl_pos[side] = None
        self._prev_ctrl_rot[side] = None
        self._ema_pos_speed[side] = 0.0
        self._ema_rot_speed[side] = 0.0
        self._one_euro_pos[side] = None
        self._one_euro_rot[side] = None
        self._prev_target_pos[side] = None
        self._prev_target_rot[side] = None
        self._prev_target_omega[side].fill(0.0)

    def _vr_controller_world(self, vr: Dict[str, Any], side: str) -> Tuple[np.ndarray, Rot]:
        pose = np.asarray(vr[f"{side}_controller_pose"], dtype=float)
        pos = pose[:3]
        rot = Rot.from_quat(pose[3:7])
        pos_w = R_HEADSET_TO_WORLD.apply(pos)
        rot_w = R_HEADSET_TO_WORLD * rot * R_HEADSET_TO_WORLD.inv()
        # Independent axis flips: x=left/right, y=forward/back, z=up/down
        # Can't use Rot.from_matrix for flips — single-axis flip is a
        # reflection (det<0), not a rotation.  Apply directly to position
        # (negate) and rotation matrix (conjugate: flip @ R @ flip).
        fx = -1.0 if getattr(self, '_flip_x', False) else 1.0
        fy = -1.0 if getattr(self, '_flip_y', False) else 1.0
        fz = -1.0 if getattr(self, '_flip_z', False) else 1.0
        if fx != 1.0 or fy != 1.0 or fz != 1.0:
            flip = np.diag([fx, fy, fz])
            pos_w = pos_w * np.array([fx, fy, fz])
            rot_w = Rot.from_matrix(flip @ rot_w.as_matrix() @ flip)
        return pos_w, rot_w

    def _request_recenter(self):
        with self._lock:
            for s in _ARM_SIDES:
                self._recenter_requested[s] = True

    def _toggle_flip_x(self):
        with self._lock:
            self._flip_x = not getattr(self, '_flip_x', False)
            for s in _ARM_SIDES:
                self._recenter_requested[s] = True
        logger.warning("X flip (left/right) -> %s", "ON" if self._flip_x else "off")

    def _toggle_flip_y(self):
        with self._lock:
            self._flip_y = not getattr(self, '_flip_y', False)
            for s in _ARM_SIDES:
                self._recenter_requested[s] = True
        logger.warning("Y flip (forward/back) -> %s", "ON" if self._flip_y else "off")

    def _toggle_flip_z(self):
        with self._lock:
            self._flip_z = not getattr(self, '_flip_z', False)
            for s in _ARM_SIDES:
                self._recenter_requested[s] = True
        logger.warning("Z flip (up/down) -> %s", "ON" if self._flip_z else "off")

    def _toggle_flip_roll(self):
        with self._lock:
            self._flip_roll = not getattr(self, '_flip_roll', False)
        logger.warning("Roll flip -> %s", "ON" if self._flip_roll else "off")

    def _toggle_flip_pitch(self):
        with self._lock:
            self._flip_pitch = not getattr(self, '_flip_pitch', False)
        logger.warning("Pitch flip -> %s", "ON" if self._flip_pitch else "off")

    def _toggle_flip_yaw(self):
        with self._lock:
            self._flip_yaw = not getattr(self, '_flip_yaw', False)
        logger.warning("Yaw flip -> %s", "ON" if self._flip_yaw else "off")

    def _toggle_flip(self):
        """Flip X+Y together (shortcut for 180° rotation around Z)."""
        with self._lock:
            self._flip_x = not getattr(self, '_flip_x', False)
            self._flip_y = not getattr(self, '_flip_y', False)
            for s in _ARM_SIDES:
                self._recenter_requested[s] = True
        logger.warning("X+Y flip -> x=%s y=%s", self._flip_x, self._flip_y)

    def _update_arm(self, vr: Dict[str, Any], slave_row: np.ndarray, side: str) -> np.ndarray:
        offset = 0 if side == "left" else 7
        cur_pos = np.asarray(slave_row[offset:offset + 3], dtype=float).copy()
        cur_rpy = np.asarray(slave_row[offset + 3:offset + 6], dtype=float).copy()
        cur_rot = Rot.from_euler("xyz", cur_rpy)

        if self._recenter_requested[side] and self._active[side]:
            ctrl_pos, ctrl_rot = self._vr_controller_world(vr, side)
            self._ref_ctrl_pos[side] = ctrl_pos
            self._ref_ctrl_rot[side] = ctrl_rot
            self._ref_end_pos[side] = cur_pos.copy()
            self._ref_end_rot[side] = cur_rot
            self._reset_arm(side)
            self._ref_end_pos[side] = cur_pos.copy()
            self._ref_end_rot[side] = cur_rot
            self._ref_ctrl_pos[side] = ctrl_pos
            self._ref_ctrl_rot[side] = ctrl_rot
            logger.info("%s arm recentered (drift absorbed).", side)
        self._recenter_requested[side] = False

        grip = float(vr[f"{side}_grip"])
        trigger = float(vr[f"{side}_trigger"])

        if self._active[side]:
            active = grip > CONTROLLER_OFF_THRESHOLD
        else:
            active = grip > CONTROLLER_ON_THRESHOLD

        if active and not self._active[side]:
            self._ref_end_pos[side] = cur_pos.copy()
            self._ref_end_rot[side] = cur_rot
            ctrl_pos, ctrl_rot = self._vr_controller_world(vr, side)
            self._ref_ctrl_pos[side] = ctrl_pos
            self._ref_ctrl_rot[side] = ctrl_rot
            self._reset_arm(side)
            self._ref_end_pos[side] = cur_pos.copy()
            self._ref_end_rot[side] = cur_rot
            self._ref_ctrl_pos[side] = ctrl_pos
            self._ref_ctrl_rot[side] = ctrl_rot
            self._active[side] = True
            logger.info("%s arm activated. end_pos=%s", side, cur_pos.round(4))
        elif not active and self._active[side]:
            self._hold_pos[side] = cur_pos.copy()
            self._hold_rot[side] = cur_rot
            self._reset_arm(side)
            self._active[side] = False
            logger.info("%s arm deactivated. holding at %s", side, self._hold_pos[side].round(4))

        if active:
            ctrl_pos, ctrl_rot = self._vr_controller_world(vr, side)
            delta_pos = (ctrl_pos - self._ref_ctrl_pos[side]) * self._scale
            delta_rotvec = _controller_local_rotvec(self._ref_ctrl_rot[side], ctrl_rot)

            # Per-axis rotation flips (keyboard 4=roll 5=pitch 6=yaw).
            if getattr(self, '_flip_roll', False):
                delta_rotvec[0] = -delta_rotvec[0]
            if getattr(self, '_flip_pitch', False):
                delta_rotvec[1] = -delta_rotvec[1]
            if getattr(self, '_flip_yaw', False):
                delta_rotvec[2] = -delta_rotvec[2]

            delta_pos = _apply_deadzone(delta_pos, POS_DEAD_ZONE)

            if self._prev_ctrl_pos[side] is not None:
                inst_pos = ctrl_pos - self._prev_ctrl_pos[side]
                inst_rotvec = (self._prev_ctrl_rot[side].inv() * ctrl_rot).as_rotvec()
            else:
                inst_pos = np.zeros(3)
                inst_rotvec = np.zeros(3)
            self._prev_ctrl_pos[side] = ctrl_pos.copy()
            self._prev_ctrl_rot[side] = ctrl_rot
            inst_pos_speed = float(np.linalg.norm(inst_pos)) / self._dt
            inst_rot_speed = float(np.linalg.norm(inst_rotvec)) / self._dt
            self._ema_pos_speed[side] = 0.7 * self._ema_pos_speed[side] + 0.3 * inst_pos_speed
            self._ema_rot_speed[side] = 0.7 * self._ema_rot_speed[side] + 0.3 * inst_rot_speed
            inst_pos_speed = self._ema_pos_speed[side]
            inst_rot_speed = self._ema_rot_speed[side]

            if inst_rot_speed > POS_SUPPRESS_THRESH:
                pos_gain = max(0.0, 1.0 - (inst_rot_speed - POS_SUPPRESS_THRESH) / POS_SUPPRESS_RANGE)
                delta_pos = delta_pos * pos_gain

            if inst_pos_speed > ROT_SUPPRESS_THRESH and inst_rot_speed < ROT_ACTIVE_THRESH:
                rot_gain = max(0.0, 1.0 - (inst_pos_speed - ROT_SUPPRESS_THRESH) / ROT_SUPPRESS_RANGE)
                delta_rotvec = delta_rotvec * rot_gain

            target_pos = self._ref_end_pos[side] + delta_pos
            target_rot = _compose_local_rotation(self._ref_end_rot[side], delta_rotvec, self._rot_scale)

            if self._one_euro_pos[side] is None:
                self._one_euro_pos[side] = _VectorOneEuro(target_pos, self._dt, min_cutoff=POS_MIN_CUTOFF, beta=POS_BETA)
            else:
                target_pos = self._one_euro_pos[side](target_pos)

            if self._one_euro_rot[side] is None:
                self._one_euro_rot[side] = _RotationOneEuro(target_rot, self._dt, min_cutoff=ROT_MIN_CUTOFF, beta=ROT_BETA)
            else:
                target_rot = self._one_euro_rot[side](target_rot)

            pos_speed_cap = MAX_POS_SPEED / CONTROL_RATE_HZ
            rot_speed_cap = MAX_ROT_SPEED / CONTROL_RATE_HZ
            pos_err = target_pos - cur_pos
            pos_err_norm = float(np.linalg.norm(pos_err))
            if pos_err_norm > pos_speed_cap:
                target_pos = cur_pos + pos_err * (pos_speed_cap / pos_err_norm)
            target_rot = _limit_rotation_step(cur_rot, target_rot, rot_speed_cap)

            pos_accel_cap = MAX_POS_ACCEL / (CONTROL_RATE_HZ ** 2)
            if self._prev_target_pos[side] is not None:
                pos_step = target_pos - self._prev_target_pos[side]
                pos_step_norm = float(np.linalg.norm(pos_step))
                if pos_step_norm > pos_accel_cap:
                    target_pos = self._prev_target_pos[side] + pos_step * (pos_accel_cap / pos_step_norm)
            if self._prev_target_rot[side] is not None:
                target_rot, self._prev_target_omega[side] = _limit_angular_acceleration(
                    self._prev_target_rot[side], target_rot, self._prev_target_omega[side],
                    self._dt, MAX_ROT_SPEED, MAX_ROT_ACCEL,
                )
            else:
                self._prev_target_omega[side].fill(0.0)
            self._prev_target_pos[side] = target_pos.copy()
            self._prev_target_rot[side] = target_rot
            target_rpy = target_rot.as_euler("xyz")

            self._dbg += 1
            if self._dbg % 10 == 0:
                raw = float(np.linalg.norm(ctrl_pos - self._ref_ctrl_pos[side]))
                err = float(np.linalg.norm(target_pos - cur_pos))
                logger.info(
                    "[teleop-dbg] %s grip=%.2f trig=%.2f |rawΔ|=%.4f |scaledΔ|=%.4f target=%s cur=%s |tgt-cur|=%.4f",
                    side, grip, trigger, raw, float(np.linalg.norm(delta_pos)),
                    target_pos.round(4), cur_pos.round(4), err,
                )
                logger.info(
                    "[teleop-rot] %s local_delta=%s target_rpy=%s cur_rpy=%s angle_err=%.4f",
                    side, delta_rotvec.round(4), target_rpy.round(4),
                    cur_rpy.round(4), float((cur_rot.inv() * target_rot).magnitude()),
                )
        else:
            if self._hold_pos[side] is not None:
                target_pos = self._hold_pos[side]
                target_rpy = self._hold_rot[side].as_euler("xyz")
            else:
                target_pos = cur_pos
                target_rpy = cur_rpy

        gripper = calc_gripper_position(trigger)
        return np.concatenate([target_pos, target_rpy, [gripper]]).astype(np.float32)

    def _build_action(self, vr: Dict[str, Any], slave_row: np.ndarray) -> np.ndarray:
        left = self._update_arm(vr, slave_row, "left")
        right = self._update_arm(vr, slave_row, "right")
        return np.concatenate([left, right])[np.newaxis, :]
