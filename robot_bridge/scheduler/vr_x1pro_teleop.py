"""VR teleop scheduler for X1 Pro over the robot_bridge transport layer.

A sibling of ``scheduler/openpi_sm2sm_sync.py``.  Instead of a policy server
providing the "brain", the human (via PICO VR) is the policy.  The loop:

  1. pull VR observations from the VR server (``vr/server.py``) via ``get_obs``
  2. pull the robot's current end pose from the robot server via ``get_obs``
  3. map VR controller deltas to robot end-pose + gripper targets
  4. push master actions to the robot server via ``execute``
  5. toggle data recording on the robot server via ``start/stop_recording``

It speaks ONLY the transport protocol — no direct ``xrt`` or ``x2robot``
usage, so it can run on any machine that can reach the two servers (it does
not need the PC-Service / xrt environment).

Control scheme (mirrors XRoboToolkit-Teleop/teleop_x1.py):
  - Hold GRIP (per side)     -> that arm follows the matching VR controller
  - Release GRIP             -> that arm holds its current pose
  - TRIGGER (per side, 0..1) -> matching gripper opens 0..4.5 (analog)
  - Right/Left AXIS click (hold) -> pause: robot holds; release to resume
  - Keyboard ``r``           -> toggle ROS2 bag recording on the robot server
  - Ctrl+C                   -> stop, leave arms in place

Note on pause vs e-stop: the robot server protocol has no ``emergency_stop``
command, so AXIS click pauses *this loop* (no new actions are pushed; the
robot's exec worker drains its queue and then holds) rather than triggering a
hardware e-stop.  Pausing clears arm references so resuming re-captures a
fresh pose (no jump).  A true hardware e-stop would require extending
``robot/server.py`` (intentionally out of scope here).

Pose convention: robot end pose is stored as ``[x,y,z, r,p,y, gripper]`` with
xyz Euler at the transport boundary (see ``x1pro/helpers.py``).  VR poses are
``[x,y,z, qx,qy,qz, qw]``.  Rotation deltas, filtering, and limits stay in
SO(3); Euler is used only when building the legacy 14-dim action array.  The
headset->world frame transform is the conjugation
``R_hw * R_ctrl * R_hw.inv()`` (matches teleop_x1.py).
"""

import argparse
import logging
import math
import signal
import threading
import time
from typing import Any, Dict, Tuple

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from urllib.parse import urlparse

from robot_bridge.transport.udp import UDPClient
from robot_bridge.transport.websocket import WebSocketClient
from robot_bridge.utils.keyboard import KeyboardListener

logger = logging.getLogger(__name__)


# PICO headset -> robot world (X-forward, Y-left, Z-up).
# Calibrated on x1pro-3: with the textbook headset(X-right,Y-up,Z-back)
# basis the world X (forward/back) and Y (left/right) axes came out mirrored
# (push forward -> arm moved back, move left -> arm moved right) while Z
# (up/down) was correct.  Flip world X and Y (= left-multiply diag(-1,-1,1),
# equivalently Rz(180) about world Z) so all three axes agree with the hand.
# Shared with openpi_sm2sm_async_vr_takeover.py (imports this constant).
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

# Dead zone + EMA smoothing for VR controller jitter.
# VR controllers have ~1-3mm optical tracking noise even when held still;
# without filtering this passes straight through to the arm as "tremor".
# - Dead zone: zero out sub-threshold deltas so a still hand stays still.
# - EMA: smooth high-frequency noise during motion (adds ~10ms lag at 100Hz).
POS_DEAD_ZONE = 0.003        # 3mm per-axis (continuous dead zone)
ROT_DEAD_ZONE = 0.008         # ~0.46deg per-axis — small rotations still move

# Rotation gain.  Apply one uniform gain to the controller's local rotation
# delta.  Per-world-axis gains distort the rotation axis and were the source
# of the bilateral outward wrist bias (the old value was [3, 3, 5]).
ROT_SCALE = 1.0

# Translate-suppress: when the hand is translating (moving the arm in
# space), suppress the wrist rotation delta.  A human hand can't translate
# without the wrist carrying a small accompanying rotation; amplified by
# ROT_SCALE that makes the gripper flail while you just want to move.
# Below ROT_SUPPRESS_THRESH (m/s of end-effector speed) rotation is full
# gain; above it the gain linearly ramps down to 0 by THRESH+RANGE, so a
# deliberate translation freezes the wrist, while a still hand or a pure
# rotation (pos speed ~0) keeps full wrist sensitivity.
ROT_SUPPRESS_THRESH = 0.02   # m/s — below this, no suppression (was 0.05)
ROT_SUPPRESS_RANGE = 0.15    # m/s — gain ramps 1 -> 0 over this range (was 0.30)
ROT_ACTIVE_THRESH = 0.5      # rad/s — don't suppress deliberate wrist rotation

# Rotate-suppress (mirror of the above): when the hand is rotating the
# wrist, suppress the position delta.  Rotating the wrist carries a small
# unintended translation; amplified by the end-effector it makes the arm
# drift while you just want to turn the gripper.  Below POS_SUPPRESS_THRESH
# (rad/s of end-effector angular speed) position is full gain; above it the
# gain ramps down to 0 by THRESH+RANGE, so a deliberate wrist rotation
# freezes the arm position, while a still hand or pure translation keeps
# full position sensitivity.
POS_SUPPRESS_THRESH = 1.0    # rad/s — below this, no suppression (lowered 2.0 -> 1.0: wrist rotation freezes translation sooner)
POS_SUPPRESS_RANGE = 2.0    # rad/s — gain ramps 1 -> 0 over this range (was 3.0, tightened)

# 1€ filter params (replaces fixed EMA).  min_cutoff = resting cutoff (Hz,
# lower = smoother, more lag); beta = speed gain (higher = faster response,
# more jitter at speed).  VR teleop typical: min_cutoff 1-2, beta 0.01-0.1.
POS_MIN_CUTOFF = 1.0
POS_BETA = 0.05
ROT_MIN_CUTOFF = 1.0
ROT_BETA = 0.05

# Velocity / acceleration limits (applied per frame at CONTROL_RATE_HZ).
# Prevents the arm from snapping to a far target when the operator flicks
# the controller — the arm ramps up smoothly instead of jumping.
# Per-frame caps = max_speed / CONTROL_RATE_HZ.
MAX_POS_SPEED = 5.0           # 5.0 m/s — max end-effector linear speed
MAX_ROT_SPEED = 6.0           # 6.0 rad/s — max end-effector angular speed
MAX_POS_ACCEL = 20.0          # 20.0 m/s^2 — max linear acceleration
MAX_ROT_ACCEL = 60.0          # 60.0 rad/s^2 — max angular acceleration

_ARM_SIDES = ("left", "right")


def calc_gripper_position(trigger: float) -> float:
    """Map trigger [0,1] -> gripper opening [close, open]. trigger=1 -> max open."""
    t = float(np.clip(trigger, 0.0, 1.0))
    return GRIPPER_CLOSE_POS + (GRIPPER_OPEN_POS - GRIPPER_CLOSE_POS) * t


def _apply_deadzone(v: np.ndarray, d: float) -> np.ndarray:
    """Per-axis continuous dead zone: 0 inside +/-d, v - sign(v)*d outside.

    A norm-based dead zone (zero the whole vector when |v|<d) is discontinuous
    at the boundary: during slow motion |v| hovers around d, so each frame the
    output flips between 0 and the full delta, producing low-amplitude jitter.
    Per-axis with a linear transition is continuous at the boundary — a slowly
    moving hand ramps the output smoothly instead of stepping on/off.
    """
    out = np.zeros_like(v, dtype=float)
    mag = np.abs(v)
    mask = mag > d
    out[mask] = v[mask] - np.sign(v[mask]) * d
    return out


def _apply_rotation_deadzone(rotvec: np.ndarray, d: float) -> np.ndarray:
    """Continuous radial dead zone that preserves the rotation axis."""
    angle = float(np.linalg.norm(rotvec))
    if angle <= d:
        return np.zeros(3, dtype=float)
    return np.asarray(rotvec, dtype=float) * ((angle - d) / angle)


def _controller_local_rotvec(reference: Rot, current: Rot) -> np.ndarray:
    """Return the controller's dead-zoned body-frame rotation delta."""
    return _apply_rotation_deadzone(
        (reference.inv() * current).as_rotvec(), ROT_DEAD_ZONE
    )


def _compose_local_rotation(reference: Rot, rotvec: np.ndarray, gain: float) -> Rot:
    """Apply a controller-local rotation delta in end-effector local axes."""
    rv = np.asarray(rotvec, dtype=float).copy()
    rv[1] = -rv[1]  # flip pitch (wrist up/down) direction
    return reference * Rot.from_rotvec(rv * gain)


def _limit_rotation_step(origin: Rot, target: Rot, max_angle: float) -> Rot:
    """Move from origin toward target by at most max_angle on SO(3)."""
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
    """Limit angular velocity change, then integrate one SO(3) step."""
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
    """1€ filter smoothing factor (= alpha of the inner EMA)."""
    r = 2.0 * math.pi * cutoff * dt
    return r / (r + 1.0)


class _OneEuroFilter1D:
    """1€ filter for one scalar channel.

    Adaptive low-pass: strong smoothing at low speed (kills jitter), weak
    smoothing at high speed (tracks fast motion).  Reference:
    jaantollander/OneEuroFilter.  Uses a fixed dt (loop is rate-limited)
    instead of wall-clock t so time.time() jitter doesn't pollute the filter.
    """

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
    """Per-axis 1€ filter for an n-D vector (independent channels)."""

    def __init__(self, x0_vec, dt, **kw):
        self._f = [_OneEuroFilter1D(float(x0_vec[i]), dt, **kw)
                   for i in range(len(x0_vec))]

    def __call__(self, x_vec):
        return np.array(
            [self._f[i](float(x_vec[i])) for i in range(len(self._f))],
            dtype=float,
        )


class _RotationOneEuro:
    """1-euro-style adaptive smoothing using geodesic SO(3) error."""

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


class VrX1ProTeleop:
    """VR teleop loop driving an X1 Pro via two transport servers.

    Args:
        vr_url: WebSocket URL of the VR server (``robot_bridge.vr.server``).
        robot_url: WebSocket URL of the robot server.
        scale: PICO position delta -> robot position delta scale factor.
        rot_scale: uniform gain applied to the controller's local rotation
            delta (CLI --rot-scale; 0 disables orientation changes).
        rate: Control loop frequency (Hz).
    """

    def __init__(
        self,
        vr_url: str,
        robot_url: str,
        scale: float = 1.0,
        rot_scale: float = ROT_SCALE,
        rate: float = CONTROL_RATE_HZ,
    ):
        self._vr = WebSocketClient(url=vr_url)
        self._robot = WebSocketClient(url=robot_url)
        # UDP fire-and-forget for execute: cuts per-iteration latency from
        # ~3×WebSocket RTT (15-50ms) to ~1×UDP send (~1ms).  Robot server
        # listens on robot_url's port + 1 (see run_robot_server.py).
        _parsed = urlparse(robot_url)
        self._robot_host = _parsed.hostname or "127.0.0.1"
        self._robot_udp_port = (_parsed.port or 9946) + 1
        self._udp = UDPClient()
        self._scale = float(scale)
        self._rot_scale = float(rot_scale)
        self._dt = 1.0 / float(rate)

        # Per-arm teleop state (reference pose captured on grip activation)
        self._active = {s: False for s in _ARM_SIDES}
        self._ref_end_pos = {s: None for s in _ARM_SIDES}
        self._ref_end_rot: Dict[str, Any] = {s: None for s in _ARM_SIDES}
        self._ref_ctrl_pos = {s: None for s in _ARM_SIDES}
        self._ref_ctrl_rot: Dict[str, Any] = {s: None for s in _ARM_SIDES}

        # Previous-frame controller pose (per arm) for INSTANTANEOUS speed
        # estimation.  The translate/rotate-suppress factors must use the
        # per-frame delta (ctrl - prev_ctrl), NOT the accumulated delta
        # (ctrl - ref): dividing the accumulated delta by dt reports the
        # distance-from-activation as a fake "speed", so once the hand drifts
        # a little from the activation point the suppressors falsely saturate
        # and freeze the arm (perceived as the arm "not moving / lagging").
        # Reset to None on (re)activation so the first frame's speed is 0.
        self._prev_ctrl_pos = {s: None for s in _ARM_SIDES}
        self._prev_ctrl_rot: Dict[str, Any] = {s: None for s in _ARM_SIDES}
        self._ema_pos_speed = {s: 0.0 for s in _ARM_SIDES}
        self._ema_rot_speed = {s: 0.0 for s in _ARM_SIDES}

        # 1€ filter state (per arm).  None = uninitialized; reset on
        # (re)activation so the first frame passes through unfiltered.
        self._one_euro_pos = {s: None for s in _ARM_SIDES}
        self._one_euro_rot = {s: None for s in _ARM_SIDES}

        # User-requested recenter: re-capture the controller reference to
        # absorb accumulated headset drift.  Flag set by _request_recenter,
        # consumed in _update_arm where VR + robot pose is available.
        self._recenter_requested = {s: False for s in _ARM_SIDES}

        # Previous frame's delivered target (for acceleration limiting).
        # Reset on (re)activation so the first frame after activation is
        # delivered as-is (no ramp from a stale previous target).
        self._prev_target_pos = {s: None for s in _ARM_SIDES}
        self._prev_target_rot: Dict[str, Any] = {s: None for s in _ARM_SIDES}
        self._prev_target_omega = {
            s: np.zeros(3, dtype=float) for s in _ARM_SIDES
        }

        # Hold pose: when grip is released, the arm should freeze at the
        # last commanded position, not follow the sagging cur_pos from
        # get_obs (which drifts down as the arm falls under gravity).
        # Captured once on deactivation and reused every frame until grip
        # is pressed again.
        self._hold_pos = {s: None for s in _ARM_SIDES}
        self._hold_rot: Dict[str, Any] = {s: None for s in _ARM_SIDES}

        self._lock = threading.Lock()

        self._dbg = 0  # debug print throttle counter
        self._homing_active = False

        # Pause state: axis click held = freeze (no actions pushed); release to resume.
        self._paused = False

        # VR data-lost state (edge-triggered).  When PICO data drops to
        # time_stamp_ns==0 (headset blacked out, sleep, or xrt reconnecting),
        # the headset re-initializes its world frame on resume.  Any
        # per-arm controller reference captured before the drop is now in a
        # *stale* world frame, so delta = ctrl_now - ref_old is meaningless
        # and the arm can suddenly run the wrong direction.  Deactivate all
        # arms once on the drop so the operator re-grips to capture a fresh
        # reference in the post-reconnect world frame.
        self._vr_lost = False

        # Runtime X/Y direction flip (keyboard 'f').  PICO's world-frame
        # heading depends on the headset's orientation at startup, so the
        # same R_HEADSET_TO_WORLD can map forward/left to the wrong world
        # axis on a different session.  Rather than edit the matrix each
        # time, 'f' toggles a left-multiply by diag(-1,-1,1) (= Rz(180))
        # so the operator flips forward/back + left/right live.  Z (up)
        # is never flipped.
        self._flip_xy = False
        self._FLIP_XY = Rot.from_matrix(np.diag([-1.0, -1.0, 1.0]))

        # Recording state (stop_recording can take ~10s, so run in a thread)
        self._recording = False
        self._recording_lock = threading.Lock()
        self._keyboard: KeyboardListener | None = None

        # VR button edge-detection state (for logging + X-button recording).
        # A/B/Y are logged but have no effect in teleop mode; X toggles
        # recording (same as keyboard 'r').
        self._prev_buttons: Dict[str, bool] = {
            "a_button": False, "b_button": False,
            "x_button": False, "y_button": False,
        }

    # ------------------------------------------------------------------
    # VR frame transform
    # ------------------------------------------------------------------
    def _vr_controller_world(self, vr: Dict[str, Any], side: str) -> Tuple[np.ndarray, Rot]:
        """Return (pos_world, rot_world) for one VR controller.

        VR pose is [x,y,z, qx,qy,qz, qw] (scalar-last quaternion), given
        in the PICO headset frame (X-right, Y-up, Z-back).  BOTH position
        and orientation must be transformed into the robot world frame
        (X-forward, Y-left, Z-up) by R_HEADSET_TO_WORLD: the position via
        R.apply(pos) — a pure frame change, NOT a rotation about the origin
        that would cause drift — and the orientation via the conjugation
        R_hw * rot * R_hw.inv().

        Skipping the position transform (an earlier version did, on the
        mistaken belief that "rotating a position is a bug") leaves hand
        deltas interpreted along the headset axes while the arm follows
        the world axes: every axis maps to the wrong world axis, so
        pushing the hand forward moved the arm upward, etc.  This matches
        the sibling implementation in openpi_sm2sm_async_vr_takeover.py.
        """
        pose = np.asarray(vr[f"{side}_controller_pose"], dtype=float)
        pos = pose[:3]
        rot = Rot.from_quat(pose[3:7])  # [qx,qy,qz,qw]
        pos_w = R_HEADSET_TO_WORLD.apply(pos)
        rot_w = R_HEADSET_TO_WORLD * rot * R_HEADSET_TO_WORLD.inv()
        # Runtime X/Y flip (keyboard 'f'): PICO's world heading varies per
        # session, so the fixed R_HEADSET_TO_WORLD can map forward/left to
        # the wrong world axis.  Left-multiply diag(-1,-1,1) flips world X
        # and Y together (= Rz(180)), leaving Z (up) untouched.  Applied to
        # both position (M.apply) and orientation (conjugation) so the whole
        # pose flips consistently.
        if self._flip_xy:
            pos_w = self._FLIP_XY.apply(pos_w)
            rot_w = self._FLIP_XY * rot_w * self._FLIP_XY.inv()
        return pos_w, rot_w

    # ------------------------------------------------------------------
    # Per-arm mapping
    # ------------------------------------------------------------------
    def _update_arm(self, vr: Dict[str, Any], slave_row: np.ndarray, side: str) -> np.ndarray:
        """Return the 7-dim [x,y,z,r,p,y,gripper] target for one arm."""
        offset = 0 if side == "left" else 7
        cur_pos = np.asarray(slave_row[offset:offset + 3], dtype=float).copy()
        cur_rpy = np.asarray(slave_row[offset + 3:offset + 6], dtype=float).copy()
        cur_rot = Rot.from_euler("xyz", cur_rpy)

        # User-requested recenter: re-capture the controller + end-effector
        # reference so accumulated headset drift is absorbed.  Must run before
        # the activation/delta logic below.  Only acts on an already-active
        # arm (a freshly activated arm captures its own reference anyway).
        if self._recenter_requested[side] and self._active[side]:
            ctrl_pos, ctrl_rot = self._vr_controller_world(vr, side)
            self._ref_ctrl_pos[side] = ctrl_pos
            self._ref_ctrl_rot[side] = ctrl_rot
            self._ref_end_pos[side] = cur_pos.copy()
            self._ref_end_rot[side] = cur_rot
            self._prev_ctrl_pos[side] = None
            self._prev_ctrl_rot[side] = None
            self._ema_pos_speed[side] = 0.0
            self._ema_rot_speed[side] = 0.0
            self._one_euro_pos[side] = None
            self._one_euro_rot[side] = None
            self._prev_target_pos[side] = None
            self._prev_target_rot[side] = None
            self._prev_target_omega[side].fill(0.0)
            logger.info("%s arm recentered (drift absorbed).", side)
        self._recenter_requested[side] = False

        grip = float(vr[f"{side}_grip"])
        trigger = float(vr[f"{side}_trigger"])

        # Hysteresis to avoid on/off jitter at the threshold.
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
            # Reset prev-frame controller pose so the instantaneous speed
            # estimate is 0 on the first frame (no false suppression spike).
            self._prev_ctrl_pos[side] = None
            self._prev_ctrl_rot[side] = None
            self._ema_pos_speed[side] = 0.0
            self._ema_rot_speed[side] = 0.0
            # Reset 1€ filter + accel-limiter state so the first target is
            # delivered as-is (no ramp from stale state).
            self._one_euro_pos[side] = None
            self._one_euro_rot[side] = None
            self._prev_target_pos[side] = None
            self._prev_target_rot[side] = None
            self._prev_target_omega[side].fill(0.0)
            self._active[side] = True
            logger.info("%s arm activated. end_pos=%s", side, cur_pos.round(4))
        elif not active and self._active[side]:
            # Capture the arm's CURRENT pose as the hold target so the arm
            # stops dead on grip release.  Locking the last commanded
            # target (_prev_target) instead lets the arm keep sliding toward
            # a target it hadn't physically reached yet — the 1€ filter +
            # velocity/accel limits keep the commanded target ahead of the
            # actual position, so the arm would overrun on release.
            # Trade-off: if the X1 Pro sags under gravity when not actively
            # driven, cur_pos drifts down and the hold follows it; revisit
            # (lock _prev_target or add sag compensation) if that shows up.
            self._hold_pos[side] = cur_pos.copy()
            self._hold_rot[side] = cur_rot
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
            self._active[side] = False
            logger.info("%s arm deactivated. holding at %s", side, self._hold_pos[side].round(4))

        if active:
            ctrl_pos, ctrl_rot = self._vr_controller_world(vr, side)
            delta_pos = (ctrl_pos - self._ref_ctrl_pos[side]) * self._scale
            # Body-frame delta: controller-local axes are mapped to the
            # end-effector's local axes captured at activation.  The previous
            # world-frame composition amplified mirrored yaw into an outward
            # bias on both arms.
            delta_rotvec = _controller_local_rotvec(
                self._ref_ctrl_rot[side], ctrl_rot
            )

            # Per-axis continuous dead zone (see _apply_deadzone).  A norm
            # dead zone steps at the boundary during slow motion -> jitter;
            # the per-axis linear transition is continuous, so a slowly moving
            # hand ramps smoothly.  Only the delta is shaped; the reference is
            # preserved, so motion beyond the dead zone picks up correctly.
            delta_pos = _apply_deadzone(delta_pos, POS_DEAD_ZONE)
            # Instantaneous per-frame speed (ctrl - prev_ctrl), used for the
            # suppressors below.  MUST be the per-frame delta, NOT the
            # accumulated delta (ctrl - ref): dividing the accumulated delta
            # by dt reports distance-from-activation as a fake "speed", so
            # once the hand drifts a little from activation the suppressors
            # falsely saturate and freeze the arm (perceived as "lag / not
            # moving").  First frame after (re)activation has prev=None ->
            # speed 0 (no suppression), then prev is cached.
            if self._prev_ctrl_pos[side] is not None:
                inst_pos = ctrl_pos - self._prev_ctrl_pos[side]
                inst_rotvec = (
                    self._prev_ctrl_rot[side].inv() * ctrl_rot
                ).as_rotvec()
            else:
                inst_pos = np.zeros(3)
                inst_rotvec = np.zeros(3)
            self._prev_ctrl_pos[side] = ctrl_pos.copy()
            self._prev_ctrl_rot[side] = ctrl_rot
            inst_pos_speed = float(np.linalg.norm(inst_pos)) / self._dt      # m/s
            inst_rot_speed = float(np.linalg.norm(inst_rotvec)) / self._dt   # rad/s
            # Smooth only the suppressor signal so threshold crossings cannot
            # flip the position/rotation gain on alternating frames.
            self._ema_pos_speed[side] = (
                0.7 * self._ema_pos_speed[side] + 0.3 * inst_pos_speed
            )
            self._ema_rot_speed[side] = (
                0.7 * self._ema_rot_speed[side] + 0.3 * inst_rot_speed
            )
            inst_pos_speed = self._ema_pos_speed[side]
            inst_rot_speed = self._ema_rot_speed[side]
            # Rotate-suppress (mirror of translate-suppress below): if the
            # hand is rotating the wrist, the arm carries an unintended small
            # translation that would drift the end-effector while you just
            # want to turn the gripper.  Ramp the position gain 1 -> 0 as the
            # end-effector angular speed crosses the threshold, so a deliberate
            # wrist rotation freezes the arm, while a still hand or pure
            # translation keeps full position sensitivity.
            if inst_rot_speed > POS_SUPPRESS_THRESH:
                pos_gain = max(
                    0.0,
                    1.0 - (inst_rot_speed - POS_SUPPRESS_THRESH) / POS_SUPPRESS_RANGE,
                )
                delta_pos = delta_pos * pos_gain
            # Translate-suppress: if the hand is translating, the wrist
            # carries an unintended small rotation that the gain would
            # amplify into gripper flail.  Ramp the rotation gain 1 -> 0 as
            # the end-effector translation speed crosses the threshold, so
            # translating freezes the wrist while a still hand / pure
            # rotation keeps full wrist sensitivity.
            if (
                inst_pos_speed > ROT_SUPPRESS_THRESH
                and inst_rot_speed < ROT_ACTIVE_THRESH
            ):
                rot_gain = max(
                    0.0,
                    1.0 - (inst_pos_speed - ROT_SUPPRESS_THRESH) / ROT_SUPPRESS_RANGE,
                )
                delta_rotvec = delta_rotvec * rot_gain
            target_pos = self._ref_end_pos[side] + delta_pos
            # Uniform angle gain preserves the controller's rotation axis.
            target_rot = _compose_local_rotation(
                self._ref_end_rot[side], delta_rotvec, self._rot_scale
            )

            # 1€ filter: adaptive low-pass on the geodesic rotation error.
            # Filtering Euler components here would create artificial motion
            # at angle wraps and near Euler singularities.
            if self._one_euro_pos[side] is None:
                self._one_euro_pos[side] = _VectorOneEuro(
                    target_pos, self._dt,
                    min_cutoff=POS_MIN_CUTOFF, beta=POS_BETA,
                )
            else:
                target_pos = self._one_euro_pos[side](target_pos)

            if self._one_euro_rot[side] is None:
                self._one_euro_rot[side] = _RotationOneEuro(
                    target_rot, self._dt,
                    min_cutoff=ROT_MIN_CUTOFF, beta=ROT_BETA,
                )
            else:
                target_rot = self._one_euro_rot[side](target_rot)

            # Velocity limit on the shortest SO(3) error.
            pos_speed_cap = MAX_POS_SPEED / CONTROL_RATE_HZ
            rot_speed_cap = MAX_ROT_SPEED / CONTROL_RATE_HZ
            pos_err = target_pos - cur_pos
            pos_err_norm = float(np.linalg.norm(pos_err))
            if pos_err_norm > pos_speed_cap:
                target_pos = cur_pos + pos_err * (pos_speed_cap / pos_err_norm)
            target_rot = _limit_rotation_step(cur_rot, target_rot, rot_speed_cap)

            # Acceleration limit on the change in commanded angular velocity.
            pos_accel_cap = MAX_POS_ACCEL / (CONTROL_RATE_HZ ** 2)
            if self._prev_target_pos[side] is not None:
                pos_step = target_pos - self._prev_target_pos[side]
                pos_step_norm = float(np.linalg.norm(pos_step))
                if pos_step_norm > pos_accel_cap:
                    target_pos = self._prev_target_pos[side] + pos_step * (pos_accel_cap / pos_step_norm)
            if self._prev_target_rot[side] is not None:
                target_rot, self._prev_target_omega[side] = (
                    _limit_angular_acceleration(
                        self._prev_target_rot[side],
                        target_rot,
                        self._prev_target_omega[side],
                        self._dt,
                        MAX_ROT_SPEED,
                        MAX_ROT_ACCEL,
                    )
                )
            else:
                self._prev_target_omega[side].fill(0.0)
            self._prev_target_pos[side] = target_pos.copy()
            self._prev_target_rot[side] = target_rot
            target_rpy = target_rot.as_euler("xyz")

            self._dbg += 1
            if self._dbg % 10 == 0:
                raw = float(np.linalg.norm(ctrl_pos - self._ref_ctrl_pos[side]))
                # target = commanded end pose, cur_pos = actual end pose (from
                # robot get_obs).  |target-cur| is the tracking error; if it
                # stays large while moving and only closes after the hand
                # stops, the arm is lagging the target (mech-arm SDK /
                # firmware smoothing), not the teleop->exec link.
                err = float(np.linalg.norm(target_pos - cur_pos))
                logger.info(
                    "[teleop-dbg] %s grip=%.2f trig=%.2f |rawΔ|=%.4f |scaledΔ|=%.4f "
                    "target=%s cur=%s |tgt-cur|=%.4f",
                    side, grip, trigger, raw, float(np.linalg.norm(delta_pos)),
                    target_pos.round(4), cur_pos.round(4), err,
                )
                logger.info(
                    "[teleop-rot] %s local_delta=%s target_rpy=%s cur_rpy=%s "
                    "angle_err=%.4f",
                    side, delta_rotvec.round(4), target_rpy.round(4),
                    cur_rpy.round(4),
                    float((cur_rot.inv() * target_rot).magnitude()),
                )
        else:
            # Hold: re-send the frozen pose captured at deactivation.
            # Using cur_pos here would follow the arm as it sags under
            # gravity (cur_pos drifts down between commands).
            if self._hold_pos[side] is not None:
                target_pos = self._hold_pos[side]
                target_rpy = self._hold_rot[side].as_euler("xyz")
            else:
                target_pos = cur_pos
                target_rpy = cur_rpy

        gripper = calc_gripper_position(trigger)
        return np.concatenate([target_pos, target_rpy, [gripper]]).astype(np.float32)

    def _build_action(self, vr: Dict[str, Any], slave_row: np.ndarray) -> np.ndarray:
        """Build a single (1, 14) master action = [left(7), right(7)]."""
        left = self._update_arm(vr, slave_row, "left")
        right = self._update_arm(vr, slave_row, "right")
        row = np.concatenate([left, right])  # (14,)
        return row[np.newaxis, :]           # (1, 14)

    def _deactivate_all(self):
        """Clear both arms' activation state and references.

        Called on pause so that, on resume, arms re-capture a fresh reference
        pose (current robot + controller) instead of jumping on a stale delta.
        """
        with self._lock:
            for s in _ARM_SIDES:
                self._active[s] = False
                self._ref_end_pos[s] = None
                self._ref_end_rot[s] = None
                self._ref_ctrl_pos[s] = None
                self._ref_ctrl_rot[s] = None

    def _request_recenter(self):
        """Re-capture the controller reference to absorb headset drift.

        Set on user request (keyboard 'c'); consumed in _update_arm where the
        current VR + robot pose is available.  Resets the active arms' refs so
        delta = 0 — the arm holds its current pose and subsequent motion picks
        up from the fresh reference.  Mirrors the recenter pattern used in
        TeleMoMa / Open-TeleVision for headset tracking drift.
        """
        with self._lock:
            for s in _ARM_SIDES:
                self._recenter_requested[s] = True

    def _toggle_flip(self):
        """Flip the world X/Y mapping (keyboard 'f').

        PICO's world-frame heading varies per session (depends on headset
        orientation at startup), so the fixed R_HEADSET_TO_WORLD can map
        forward/left to the wrong world axis on a new session.  Toggling
        left-multiplies diag(-1,-1,1) (= Rz(180)) so forward/back and
        left/right flip together while up/down stays.  Also re-centres
        the references so the arm doesn't jump on the flip.
        """
        with self._lock:
            self._flip_xy = not self._flip_xy
            for s in _ARM_SIDES:
                self._recenter_requested[s] = True
        logger.warning("Direction X/Y flip -> %s", "ON" if self._flip_xy else "off")

    # ------------------------------------------------------------------
    # Recording (delegated to the robot server, toggled from keyboard)
    # ------------------------------------------------------------------
    def _toggle_recording(self):
        with self._recording_lock:
            if not self._recording:
                self._recording = True
                logger.info("[REC] start requested (key 'r')")
                threading.Thread(target=self._do_start_recording, daemon=True).start()
            else:
                self._recording = False
                logger.info("[REC] stop requested (key 'r')")
                threading.Thread(target=self._do_stop_recording, daemon=True).start()

    def _do_start_recording(self):
        try:
            resp = self._robot.call({"cmd": "start_recording"})
            if resp.get("status") == "ok":
                logger.info("[REC OK] recording started — episode_dir=%s", resp.get("episode_dir"))
                # Verify the robot server actually started recording.
                try:
                    chk = self._robot.call({"cmd": "is_recording"})
                    logger.info("[REC] is_recording check: %s", chk.get("recording"))
                except Exception:
                    pass
            else:
                logger.error("[REC FAIL] start_recording failed: %s", resp)
                with self._recording_lock:
                    self._recording = False
        except Exception:
            logger.exception("[REC FAIL] start_recording error")
            with self._recording_lock:
                self._recording = False

    def _do_stop_recording(self):
        try:
            resp = self._robot.call({"cmd": "stop_recording"})
            if resp.get("status") == "ok":
                logger.info(
                    "[REC OK] recording stopped — dir=%s duration=%.1fs",
                    resp.get("episode_dir"), resp.get("duration", 0),
                )
            else:
                logger.error("[REC FAIL] stop_recording failed: %s", resp)
        except Exception:
            logger.exception("[REC FAIL] stop_recording error")

    def _stop_recording_on_exit(self):
        with self._recording_lock:
            was = self._recording
            self._recording = False
        if not was:
            return
        try:
            resp = self._robot.call({"cmd": "stop_recording"})
            logger.info("Recording stopped on exit: %s", resp.get("episode_dir"))
        except Exception:
            logger.exception("stop_recording on exit error")

    # ------------------------------------------------------------------
    # Homing (keyboard 'h')
    # ------------------------------------------------------------------
    def _homing(self):
        """Home the slave arm in a background thread (blocking ~3s).

        Sets _homing_active so the main loop pauses (no teleop actions pushed
        while the homing trajectory is executing).
        """
        if self._homing_active:
            return
        self._homing_active = True
        logger.info("Homing started (slave)...")

        def _do():
            try:
                resp = self._robot_client.call({"cmd": "homing"})
                if resp.get("status") != "ok":
                    logger.error("Homing failed: %s", resp)
            except Exception as e:
                logger.error("Homing error: %s", e)
            finally:
                self._homing_active = False
                logger.info("Homing done.")

        threading.Thread(target=_do, name="homing", daemon=True).start()

    # ------------------------------------------------------------------
    # Main loop
    # ------------------------------------------------------------------
    def run(self):
        # DIAG: write per-frame timing to a file so the lag source can be
        # read without chasing teleop's stdout.
        import os as _os
        _diag = _os.environ.get("X1PRO_TELEOP_DIAG_LOG", "/tmp/x1pro_teleop_diag.log")
        try:
            _fh = logging.FileHandler(_diag)
            _fh.setFormatter(logging.Formatter(
                "%(asctime)s.%(msecs)03d %(message)s", datefmt="%H:%M:%S"))
            logging.getLogger().addHandler(_fh)
            logger.info("[DIAG] teleop timing log -> %s", _diag)
        except Exception:
            logger.exception("[DIAG] teleop diag log open failed")

        self._keyboard = KeyboardListener()
        self._keyboard.register("r", self._toggle_recording)
        self._keyboard.register("h", self._homing)
        self._keyboard.register("c", self._request_recenter)
        self._keyboard.register("f", self._toggle_flip)
        self._keyboard.start()
        logger.info("Keyboard: r=toggle recording  h=homing  c=recenter  f=flip X/Y direction")

        stop_event = threading.Event()

        def on_sigint(sig, frame):
            logger.info("Interrupted by user.")
            stop_event.set()

        signal.signal(signal.SIGINT, on_sigint)

        logger.info("Waiting for VR data (time_stamp_ns != 0)...")
        while not stop_event.is_set():
            try:
                resp = self._vr.call({"cmd": "get_obs", "fields": ["controller"]})
            except Exception:
                logger.exception("VR get_obs failed during wait")
                time.sleep(0.2)
                continue
            if resp.get("status") != "ok":
                time.sleep(0.2)
                continue
            if int(resp["vr"].get("time_stamp_ns", 0)) != 0:
                logger.info("VR data received, starting teleop loop.")
                break
            time.sleep(0.1)

        if stop_event.is_set():
            self._shutdown()
            return

        logger.info("Teleop running!")
        cmd_count = 0
        start_time = time.time()

        try:
            while not stop_event.is_set():
                if self._homing_active:
                    time.sleep(0.05)
                    continue
                t0 = time.time()

                # 1. VR get_obs
                try:
                    vr_resp = self._vr.call({"cmd": "get_obs", "fields": ["controller"]})
                except Exception:
                    logger.exception("VR get_obs failed")
                    time.sleep(self._dt)
                    continue
                if vr_resp.get("status") != "ok":
                    logger.warning("VR get_obs error: %s", vr_resp)
                    time.sleep(self._dt)
                    continue
                vr = vr_resp["vr"]
                t_vr_done = time.time()

                # No PICO data (Send off / blacked out / xrt reconnecting)
                # -> pause; robot holds last action.  On the *first* frame of
                # the drop, deactivate all arms: the headset re-initializes
                # its world frame on resume, so any controller reference
                # captured before the drop is now in a stale world frame and
                # delta would point the wrong way.  Deactivating forces the
                # operator to re-grip after reconnect, capturing a fresh
                # reference in the new world frame.
                if int(vr.get("time_stamp_ns", 0)) == 0:
                    if not self._vr_lost:
                        self._vr_lost = True
                        if any(self._active[s] for s in _ARM_SIDES):
                            self._deactivate_all()
                            logger.warning(
                                "VR data lost — deactivated arms (stale world "
                                "frame on reconnect). Re-grip to resume.")
                    time.sleep(self._dt)
                    continue
                # Data back: clear the lost flag so the next drop re-fires.
                self._vr_lost = False

                # 1b. Edge-detect VR buttons: log all, X toggles recording.
                #     A/B/Y have no effect in teleop mode (no mode switching),
                #     but timestamping them is useful for latency measurement.
                for btn in ("a_button", "b_button", "y_button"):
                    pressed = bool(vr.get(btn, False))
                    if pressed and not self._prev_buttons[btn]:
                        logger.info("[latency] button %s pressed at %.6f", btn, time.time())
                    self._prev_buttons[btn] = pressed

                x_pressed = bool(vr.get("x_button", False))
                if x_pressed and not self._prev_buttons["x_button"]:
                    logger.info("[latency] button x_button pressed at %.6f", time.time())
                    self._toggle_recording()
                self._prev_buttons["x_button"] = x_pressed

                # 2. Axis click (hold) = pause: stop pushing actions so the
                #    robot holds; release the stick to resume.  References are
                #    cleared on pause so resume re-captures a fresh pose.
                axis_clicked = bool(vr.get("left_axis_click")) or bool(vr.get("right_axis_click"))
                if axis_clicked:
                    if not self._paused:
                        self._deactivate_all()
                        self._paused = True
                        logger.warning("PAUSED (axis click held) — robot holds. Release stick to resume.")
                    time.sleep(self._dt)
                    continue
                elif self._paused:
                    self._paused = False
                    logger.info("RESUMED — hold GRIP to re-activate arms.")

                # 3. Robot get_obs: current end pose (slave_state, 1x14)
                t_rob_start = time.time()
                try:
                    rob_resp = self._robot.call({
                        "cmd": "get_obs",
                        "slave_state_ts": [0.0],
                    })
                except Exception:
                    logger.exception("robot get_obs failed")
                    time.sleep(self._dt)
                    continue
                if rob_resp.get("status") != "ok":
                    logger.warning("robot get_obs error: %s", rob_resp)
                    time.sleep(self._dt)
                    continue
                slave = np.asarray(rob_resp["obs"]["slave_state"], dtype=np.float32)
                slave_row = slave[0]  # (14,)
                t_rob_done = time.time()

                # 4. Map + execute
                with self._lock:
                    actions = self._build_action(vr, slave_row)  # (1, 14)
                try:
                    # UDP fire-and-forget: no response, no ack, ~1ms.
                    # Robot server's on_udp pushes actions into the exec
                    # queue tagged with master_ts for delay compensation.
                    self._udp.send(
                        self._robot_host, self._robot_udp_port,
                        {"cmd": "execute", "ts": time.time(),
                         "action": actions[0].tolist()},
                    )
                except Exception:
                    logger.exception("execute failed")

                cmd_count += 1
                t_send_done = time.time()
                # DIAG: per-stage frame timing to locate the 1s lag.  If
                # total >> 10ms, the loop is blocking on a WebSocket call;
                # if vr or rob ms is large, that server is the bottleneck.
                # If total is ~10ms but the arm still lags, the lag is
                # downstream (mech-arm SDK / firmware), not in teleop.
                if cmd_count % 50 == 0:
                    logger.info(
                        "[DIAG frame] total=%.0fms vr=%.1fms rob=%.1fms "
                        "build+send=%.1fms | trig(L:%.2f R:%.2f) grip(L:%.2f R:%.2f)",
                        (t_send_done - t0) * 1000,
                        (t_vr_done - t0) * 1000,
                        (t_rob_done - t_rob_start) * 1000,
                        (t_send_done - t_rob_done) * 1000,
                        float(vr.get("left_trigger", 0)),
                        float(vr.get("right_trigger", 0)),
                        float(vr.get("left_grip", 0)),
                        float(vr.get("right_grip", 0)),
                    )
                if cmd_count % 200 == 0:
                    elapsed = time.time() - start_time
                    left_state = "ON" if self._active["left"] else "off"
                    right_state = "ON" if self._active["right"] else "off"
                    logger.info(
                        "[%4.1fs] %d cmds | L:%s R:%s | grip(L:%.2f R:%.2f) trig(L:%.2f R:%.2f)",
                        elapsed, cmd_count, left_state, right_state,
                        float(vr.get("left_grip", 0)), float(vr.get("right_grip", 0)),
                        float(vr.get("left_trigger", 0)), float(vr.get("right_trigger", 0)),
                    )

                # 5. Rate limit
                elapsed = time.time() - t0
                if elapsed < self._dt:
                    time.sleep(self._dt - elapsed)

        except Exception:
            logger.exception("Teleop loop error")
        finally:
            self._shutdown(cmd_count=cmd_count)

    def _shutdown(self, cmd_count: int = 0):
        self._stop_recording_on_exit()
        if self._keyboard is not None:
            self._keyboard.stop()
        self._vr.close()
        self._robot.close()
        self._udp.close()
        logger.info("Teleop stopped after %d commands.", cmd_count)


def main():
    p = argparse.ArgumentParser(description="VR teleop (PICO -> X1 Pro) over transport")
    p.add_argument("--vr-url", default="ws://localhost:9100", help="VR server WebSocket URL")
    p.add_argument("--robot-url", default="ws://localhost:9946", help="Robot server WebSocket URL")
    p.add_argument("--scale", type=float, default=1.0, help="Position delta scale factor")
    p.add_argument("--rot-scale", type=float, default=ROT_SCALE,
                   help="Uniform local rotation gain (0 disables orientation changes)")
    p.add_argument("--rate", type=float, default=CONTROL_RATE_HZ, help="Control loop rate (Hz)")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        force=True,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    print("=" * 60)
    print("VR Teleop -> X1 Pro (over robot_bridge transport)")
    print("=" * 60)
    print(f"  VR URL : {args.vr_url}")
    print(f"  Robot  : {args.robot_url}")
    print(f"  Scale  : {args.scale}")
    print(f"  RotScale: {args.rot_scale}")
    print(f"  Rate   : {args.rate} Hz")
    print("=" * 60)
    print("  Hold GRIP (per side)  -> arm follows")
    print("  TRIGGER (per side)    -> gripper opens 0..4.5 (analog)")
    print("  Release GRIP          -> arm holds position")
    print("  AXIS click (hold L/R) -> pause (release to resume)")
    print("  X button              -> toggle recording (or keyboard r)")
    print("  keyboard c            -> recenter (absorb headset drift)")
    print("  keyboard f            -> flip X/Y direction (if forward/left reversed)")
    print("  Ctrl+C                -> stop")
    print("=" * 60)

    teleop = VrX1ProTeleop(
        vr_url=args.vr_url,
        robot_url=args.robot_url,
        scale=args.scale,
        rot_scale=args.rot_scale,
        rate=args.rate,
    )
    teleop.run()


if __name__ == "__main__":
    main()
