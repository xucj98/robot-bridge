"""VR takeover scheduler — autonomous ↔ VR-teleop switching via PICO buttons.

Extends ``OpenPiSm2SmAsyncScheduler``.  Three modes, switched by PICO
controller buttons (NO keyboard):

  - **autonomous** (A button): async policy loop (parent) — policy server
    infers actions that drive the slave arm.
  - **vr_teleop**  (B button): read PICO VR (via the VR server) → map to
    master actions → execute on the slave.  Human is the policy.
  - **idle**       (Y button): no commands to the slave.
  - X button: toggle recording (works in any mode).

Mode switches are edge-detected (trigger on press, not while held) and take
effect at iteration boundaries (pending flag checked at the top of each loop,
never mid-inference / mid-get_obs).

Smooth handoff: exiting autonomous drains the slave's action queue first
(``wait_condition``) so queued policy actions finish before VR commands take
over.  Entering vr_teleop needs no master-arm alignment (unlike the physical
master takeover): grip activation captures the current slave + controller pose
as reference, so the first VR delta is relative to where the arm currently is.

VR buttons are polled each iteration via a lightweight ``get_obs`` on the VR
server.  In vr_teleop mode the same poll also feeds the VR→master mapping (no
double fetch).  If PICO data is absent (``time_stamp_ns == 0``, Send off),
button checks and teleop are skipped — so VR must be on to switch modes.

Pose convention and VR→master math are shared with
``robot_bridge.scheduler.vr_x1pro_teleop`` (imported constants + copied
per-arm mapping).
"""

import argparse
import logging
import threading
import time
from typing import Any, Dict, Optional

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from robot_bridge.scheduler.openpi_sm2sm_async import OpenPiSm2SmAsyncScheduler
from robot_bridge.scheduler.vr_x1pro_teleop import (
    CONTROLLER_OFF_THRESHOLD,
    CONTROLLER_ON_THRESHOLD,
    R_HEADSET_TO_WORLD,
    calc_gripper_position,
)
from robot_bridge.transport.websocket import WebSocketClient
from robot_bridge.utils.keyboard import KeyboardListener

logger = logging.getLogger(__name__)

_ARM_SIDES = ("left", "right")

# PICO button -> mode (edge-detected on press).
BUTTON_MODES = {
    "a_button": "autonomous",
    "b_button": "vr_teleop",
    "y_button": "idle",
}
RECORD_BUTTON = "x_button"

# Policy input image format (openpi Pi0 expects 224x224 RGB, JPEG-encoded
# over the wire to cut latency).  Mirrors configs/scheduler/openpi_sm2sm_async.yaml.
IMAGE_FORMAT = {"size": [224, 224], "encoding": "jpeg", "quality": 90}


class OpenPiSm2SmAsyncVrTakeoverScheduler(OpenPiSm2SmAsyncScheduler):
    """Async scheduler with autonomous ↔ VR-teleop mode switching.

    Args:
        policy_url: WebSocket URL of the policy server (autonomous mode).
        robot_url: WebSocket URL of the slave robot server.
        vr_url: WebSocket URL of the VR server (``robot_bridge.vr.server``).
        teleop_rate: VR teleop loop rate (Hz).
        scale: PICO position delta -> robot position delta scale factor.
        **kwargs: forwarded to ``OpenPiSm2SmAsyncScheduler``
            (state_history_size, state_future_size, move_steps, latency_step,
            policy_hz, control_hz, image_format, debug_iterations).
    """

    def __init__(
        self,
        policy_url: str,
        robot_url: str,
        vr_url: str,
        teleop_rate: float = 50.0,
        scale: float = 1.0,
        **kwargs,
    ):
        # OpenPiTakeoverScheduler (the new parent after the sm2sm->openpi
        # rename) requires a master_url for the physical master arm.  VR
        # takeover replaces the physical master with the PICO VR server,
        # so we pass a placeholder — _master_client is created but never
        # used: every mode-switch / teleop path is overridden below to
        # talk to the VR server instead.
        kwargs.setdefault("master_url", "ws://localhost:0")
        super().__init__(policy_url=policy_url, robot_url=robot_url, **kwargs)

        self._vr = WebSocketClient(url=vr_url)
        self._teleop_dt = 1.0 / float(teleop_rate)
        self._scale = float(scale)

        self._mode: str = "idle"
        self._pending_mode: Optional[str] = None

        # VR button edge detection
        self._prev_buttons: Dict[str, bool] = {b: False for b in list(BUTTON_MODES) + [RECORD_BUTTON]}

        # VR teleop per-arm state (reference pose captured on grip activation)
        self._active = {s: False for s in _ARM_SIDES}
        self._ref_end_pos = {s: None for s in _ARM_SIDES}
        self._ref_end_rot: Dict[str, Any] = {s: None for s in _ARM_SIDES}
        self._ref_ctrl_pos = {s: None for s in _ARM_SIDES}
        self._ref_ctrl_rot: Dict[str, Any] = {s: None for s in _ARM_SIDES}

        self._dbg = 0  # debug print throttle counter

        self._homing_active = False
        self._keyboard: Optional[KeyboardListener] = None

        logger.info(
            "VR takeover scheduler: vr=%s, teleop_rate=%.0fHz, scale=%.2f",
            vr_url, teleop_rate, self._scale,
        )

    # ------------------------------------------------------------------
    # VR button -> mode (replaces keyboard)
    # ------------------------------------------------------------------
    def _check_buttons(self, vr: Dict[str, Any]):
        """Edge-detect PICO buttons; set pending mode / toggle recording."""
        for btn, mode in BUTTON_MODES.items():
            pressed = bool(vr.get(btn, False))
            if pressed and not self._prev_buttons[btn]:
                logger.info("[latency] button %s pressed at %.6f", btn, time.time())
                self._set_pending(mode)
            self._prev_buttons[btn] = pressed

        pressed = bool(vr.get(RECORD_BUTTON, False))
        if pressed and not self._prev_buttons[RECORD_BUTTON]:
            logger.info("[latency] button %s pressed at %.6f", RECORD_BUTTON, time.time())
            self._toggle_recording()
        self._prev_buttons[RECORD_BUTTON] = pressed

    def _set_pending(self, mode: str):
        if self._pending_mode != mode:
            self._pending_mode = mode
            logger.info("Pending mode: %s → %s (next iteration)", self._mode, mode)
            # Immediate transition: don't wait for the next iteration boundary.
            # This lets the operator cut off a long autonomous_step (policy
            # inference can take 50-100ms) the instant a button is pressed.
            if self._pending_mode != self._mode:
                self._transition_to(self._pending_mode)
                self._pending_mode = None

    # ------------------------------------------------------------------
    # Mode transitions
    # ------------------------------------------------------------------
    def _transition_to(self, mode: str):
        old = self._mode
        t_start = time.time()
        logger.info("[latency] _transition_to start at %.6f (from %s → %s)", t_start, old, mode)
        if old == "vr_teleop":
            self._deactivate_all()
        if old == "autonomous":
            t_drain_start = time.time()
            self._drain_action_queue()
            t_drain_end = time.time()
            logger.info("[latency] _drain_action_queue took %.4fs", t_drain_end - t_drain_start)
        self._mode = mode
        if mode == "autonomous":
            self.init_state()  # reset async state (_first_iter=True, etc.)
        t_end = time.time()
        logger.info("[latency] _transition_to done at %.6f (total %.4fs)", t_end, t_end - t_start)
        logger.info("Mode: %s → %s", old, mode)

    def _drain_action_queue(self):
        """Clear the slave's action queue immediately (no wait).

        Previously waited for queued policy actions to drain naturally
        (``wait_condition action_queue_remaining=0``), which added
        ~chunk_size/control_hz latency on autonomous→vr_teleop switch
        (typically ~200ms for a 20-action chunk at 100Hz).  Now we drop
        them in one shot: the robot holds its current pose (last
        commanded target) and VR commands take over instantly.
        """
        logger.info("Clearing slave action queue (autonomous → %s)...", self._pending_mode)
        try:
            self._robot_client.call({"cmd": "clear_actions"})
            logger.info("Action queue cleared.")
        except Exception as e:
            logger.warning("Clear failed (continuing anyway): %s", e)

    # ------------------------------------------------------------------
    # VR → master mapping (shared with vr_x1pro_teleop)
    # ------------------------------------------------------------------
    def _vr_controller_world(self, vr: Dict[str, Any], side: str):
        """Return (pos_world, rot_world) for one VR controller.

        VR pose is [x,y,z, qx,qy,qz, qw]; headset→world via conjugation.
        """
        pose = np.asarray(vr[f"{side}_controller_pose"], dtype=float)
        pos = pose[:3]
        rot = Rot.from_quat(pose[3:7])
        pos_w = R_HEADSET_TO_WORLD.apply(pos)
        rot_w = R_HEADSET_TO_WORLD * rot * R_HEADSET_TO_WORLD.inv()
        return pos_w, rot_w

    def _update_arm(self, vr: Dict[str, Any], slave_row: np.ndarray, side: str) -> np.ndarray:
        """Return 7-dim [x,y,z,r,p,y,gripper] target for one arm."""
        offset = 0 if side == "left" else 7
        cur_pos = np.asarray(slave_row[offset:offset + 3], dtype=float).copy()
        cur_rpy = np.asarray(slave_row[offset + 3:offset + 6], dtype=float).copy()
        cur_rot = Rot.from_euler("xyz", cur_rpy)

        grip = float(vr[f"{side}_grip"])
        trigger = float(vr[f"{side}_trigger"])

        if self._active[side]:
            active = grip > CONTROLLER_OFF_THRESHOLD
        else:
            active = grip > CONTROLLER_ON_THRESHOLD

        if active and not self._active[side]:
            self._ref_end_pos[side] = cur_pos.copy()
            self._ref_end_rot[side] = cur_rot
            cpos, crot = self._vr_controller_world(vr, side)
            self._ref_ctrl_pos[side] = cpos
            self._ref_ctrl_rot[side] = crot
            self._active[side] = True
            logger.info("%s arm activated. end_pos=%s", side, cur_pos.round(4))
        elif not active and self._active[side]:
            self._ref_end_pos[side] = None
            self._ref_end_rot[side] = None
            self._ref_ctrl_pos[side] = None
            self._ref_ctrl_rot[side] = None
            self._active[side] = False
            logger.info("%s arm deactivated.", side)

        if active:
            cpos, crot = self._vr_controller_world(vr, side)
            delta_pos = (cpos - self._ref_ctrl_pos[side]) * self._scale
            delta_rot = crot * self._ref_ctrl_rot[side].inv()
            target_pos = self._ref_end_pos[side] + delta_pos
            target_rot = delta_rot * self._ref_end_rot[side]
            target_rpy = target_rot.as_euler("xyz")
            self._dbg += 1
            if self._dbg % 20 == 0:
                raw = float(np.linalg.norm(cpos - self._ref_ctrl_pos[side]))
                logger.info(
                    "[teleop-dbg] %s grip=%.2f trig=%.2f act=%s |rawΔ|=%.4f |scaledΔ|=%.4f target=%s cpos=%s",
                    side, grip, trigger, self._active[side], raw,
                    float(np.linalg.norm(delta_pos)), target_pos.round(4),
                    cpos.round(4),
                )
        else:
            target_pos = cur_pos
            target_rpy = cur_rpy

        gripper = calc_gripper_position(trigger)
        return np.concatenate([target_pos, target_rpy, [gripper]]).astype(np.float32)

    def _build_vr_action(self, vr: Dict[str, Any], slave_row: np.ndarray) -> np.ndarray:
        """Build a single (1, 14) master action = [left(7), right(7)]."""
        left = self._update_arm(vr, slave_row, "left")
        right = self._update_arm(vr, slave_row, "right")
        return np.concatenate([left, right])[np.newaxis, :]

    def _deactivate_all(self):
        for s in _ARM_SIDES:
            self._active[s] = False
            self._ref_end_pos[s] = None
            self._ref_end_rot[s] = None
            self._ref_ctrl_pos[s] = None
            self._ref_ctrl_rot[s] = None

    # ------------------------------------------------------------------
    # Recording (override SchedulerBase to add [REC] confirmation logs)
    # ------------------------------------------------------------------
    def _do_start_recording(self):
        try:
            resp = self._robot_client.call({"cmd": "start_recording"})
            if resp.get("status") == "ok":
                logger.info("[REC OK] recording started — episode_dir=%s", resp.get("episode_dir"))
                # Verify the robot server actually started recording.
                try:
                    chk = self._robot_client.call({"cmd": "is_recording"})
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
            resp = self._robot_client.call({"cmd": "stop_recording"})
            if resp.get("status") == "ok":
                logger.info(
                    "[REC OK] recording stopped — dir=%s duration=%.1fs",
                    resp.get("episode_dir"), resp.get("duration", 0),
                )
            else:
                logger.error("[REC FAIL] stop_recording failed: %s", resp)
        except Exception:
            logger.exception("[REC FAIL] stop_recording error")

    # ------------------------------------------------------------------
    # Homing (keyboard 'h')
    # ------------------------------------------------------------------
    def _homing(self):
        """Home the slave arm in a background thread (blocking ~3s).

        Sets _homing_active so the main loop pauses (no teleop/autonomous
        actions pushed while the homing trajectory executes).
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
    # Mode steps
    # ------------------------------------------------------------------
    def _poll_vr(self) -> Optional[Dict[str, Any]]:
        """Fetch the controller group from the VR server (buttons + poses)."""
        try:
            resp = self._vr.call({"cmd": "get_obs", "fields": ["controller"]})
        except Exception:
            return None
        if resp.get("status") != "ok":
            return None
        return resp["vr"]

    def _vr_teleop_step(self, vr: Dict[str, Any]):
        """One VR teleop iteration: get slave pose → map VR → execute."""
        try:
            resp = self._robot_client.call({"cmd": "get_obs", "slave_state_ts": [0.0]})
        except Exception:
            logger.exception("robot get_obs failed in teleop")
            return
        if resp.get("status") != "ok":
            logger.warning("robot get_obs error: %s", resp)
            return
        slave = np.asarray(resp["obs"]["slave_state"], dtype=np.float32)
        action = self._build_vr_action(vr, slave[0])  # (1, 14)
        try:
            self._robot_client.call({
                "cmd": "execute",
                "actions": {"arms": action},
                "blocking": False,
            })
        except Exception:
            logger.exception("execute failed in teleop")

    def _autonomous_step(self) -> bool:
        """One async policy iteration (mirrors the parent loop body)."""
        obs_req = self.build_obs_request()
        resp = self._robot_client.call(obs_req)
        if resp.get("status") != "ok":
            logger.error("get_obs failed: %s", resp)
            time.sleep(0.1)
            return False
        robot_obs = resp["obs"]

        policy_obs = self.build_policy_obs(robot_obs)
        policy_result = self._policy_client.call(policy_obs)
        if policy_result.get("status") != "ok":
            logger.error("Policy inference failed: %s", policy_result.get("message", policy_result))
            time.sleep(0.1)
            return False

        act_req = self.build_act_request(policy_result, robot_obs)
        resp = self._robot_client.call(act_req)
        if resp.get("status") != "ok":
            logger.error("execute failed: %s", resp)
            time.sleep(0.1)
            return False
        return True

    # ------------------------------------------------------------------
    # Main loop (overrides parent)
    # ------------------------------------------------------------------
    def run(self):
        iteration = 0
        logger.info("VR takeover scheduler started. Mode: %s", self._mode)
        logger.info("Buttons: A=autonomous  B=vr_teleop  Y=idle  X=record  keyboard h=homing")

        # Keyboard listener for homing (mode switching is via PICO buttons).
        self._keyboard = KeyboardListener()
        self._keyboard.register("h", self._homing)
        self._keyboard.start()

        try:
            while True:
                if self._homing_active:
                    time.sleep(0.05)
                    continue
                # 1. Poll VR (buttons +, in teleop, poses). Skipped if VR down.
                vr = self._poll_vr()
                vr_live = vr is not None and int(vr.get("time_stamp_ns", 0)) != 0
                if vr_live:
                    self._check_buttons(vr)

                # 2. Process pending mode transition (iteration boundary)
                if self._pending_mode is not None and self._pending_mode != self._mode:
                    self._transition_to(self._pending_mode)
                    self._pending_mode = None

                # 3. Branch by mode
                if self._mode == "autonomous":
                    ok = self._autonomous_step()
                    if ok:
                        iteration += 1
                        if self._debug_iterations > 0 and iteration >= self._debug_iterations:
                            logger.info("Reached %d iterations, stopping.", iteration)
                            break
                elif self._mode == "vr_teleop":
                    if vr_live:
                        self._vr_teleop_step(vr)
                    time.sleep(self._teleop_dt)
                else:  # idle
                    time.sleep(0.1)

        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
        finally:
            if self._mode == "vr_teleop":
                self._deactivate_all()
            if self._is_recording():
                logger.info("Stopping recording before shutdown...")
                try:
                    self._robot_client.call({"cmd": "stop_recording"})
                except Exception:
                    pass
            if self._keyboard is not None:
                self._keyboard.stop()
            self._vr.close()
            self._robot_client.close()
            self._policy_client.close()
            logger.info("Scheduler stopped.")


def main():
    p = argparse.ArgumentParser(description="VR takeover scheduler (autonomous ↔ VR-teleop)")
    p.add_argument("--policy-url", default="ws://192.168.31.51:8946", help="Policy server URL")
    p.add_argument("--robot-url", default="ws://localhost:9946", help="Slave robot server URL")
    p.add_argument("--vr-url", default="ws://localhost:9100", help="VR server URL")
    p.add_argument("--scale", type=float, default=1.0, help="PICO->robot position scale")
    p.add_argument("--teleop-rate", type=float, default=50.0, help="VR teleop loop rate (Hz)")
    # Async policy params (forwarded to parent). Defaults match the working
    # openpi sm2sm config (configs/scheduler/openpi_sm2sm_async.yaml).
    p.add_argument("--state-history-size", type=int, default=3)
    p.add_argument("--state-future-size", type=int, default=4)
    p.add_argument("--move-steps", type=int, default=15)
    p.add_argument("--latency-step", type=int, default=4, help="Pipeline latency steps (0=no overlap)")
    p.add_argument("--policy-hz", type=float, default=20.0)
    p.add_argument("--control-hz", type=float, default=100.0)
    p.add_argument("--debug-iterations", type=int, default=0, help="Stop after N autonomous iters (0=forever)")
    args = p.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        force=True,
        format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    )

    print("=" * 60)
    print("VR Takeover Scheduler (autonomous <-> VR teleop)")
    print("=" * 60)
    print(f"  Policy : {args.policy_url}")
    print(f"  Robot  : {args.robot_url}")
    print(f"  VR     : {args.vr_url}")
    print(f"  Scale  : {args.scale}   Teleop rate: {args.teleop_rate} Hz")
    print(f"  Async  : hist={args.state_history_size} fut={args.state_future_size} "
          f"move={args.move_steps} latency={args.latency_step} img=224x224jpeg")
    print("=" * 60)
    print("  A button = autonomous   B button = vr_teleop")
    print("  Y button = idle         X button = toggle record")
    print("  (in vr_teleop: hold GRIP=arm follow, TRIGGER=gripper)")
    print("  Ctrl+C = quit")
    print("=" * 60)

    sched = OpenPiSm2SmAsyncVrTakeoverScheduler(
        policy_url=args.policy_url,
        robot_url=args.robot_url,
        vr_url=args.vr_url,
        teleop_rate=args.teleop_rate,
        scale=args.scale,
        state_history_size=args.state_history_size,
        state_future_size=args.state_future_size,
        move_steps=args.move_steps,
        latency_step=args.latency_step,
        policy_hz=args.policy_hz,
        control_hz=args.control_hz,
        image_format=IMAGE_FORMAT,
        debug_iterations=args.debug_iterations,
    )
    sched.run()


if __name__ == "__main__":
    main()
