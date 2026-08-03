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
import signal
import threading
import time
from typing import Any, Dict

import numpy as np
from scipy.spatial.transform import Rotation as Rot

from urllib.parse import urlparse

from robot_bridge.transport.udp import UDPClient
from robot_bridge.transport.websocket import WebSocketClient
from robot_bridge.utils.keyboard import KeyboardListener
from robot_bridge.scheduler.vr_arm_mapper import (
    VrArmMapper,
    calc_gripper_position,
    R_HEADSET_TO_WORLD,
    CONTROL_RATE_HZ,
    CONTROLLER_ON_THRESHOLD,
    CONTROLLER_OFF_THRESHOLD,
    GRIPPER_OPEN_POS,
    GRIPPER_CLOSE_POS,
    ROT_SCALE,
    _ARM_SIDES,
)

logger = logging.getLogger(__name__)


# Constants, helper functions, and filter classes are imported from
# vr_arm_mapper — see that file for documentation and tuning parameters.


class VrX1ProTeleop(VrArmMapper):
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
        _parsed = urlparse(robot_url)
        self._robot_host = _parsed.hostname or "127.0.0.1"
        self._robot_udp_port = (_parsed.port or 9946) + 1
        self._udp = UDPClient()
        self._scale = float(scale)
        self._rot_scale = float(rot_scale)
        self._dt = 1.0 / float(rate)
        self._flip_xy = True

        self._init_arm_state()

        self._lock = threading.Lock()
        self._homing_active = False
        self._paused = False

        self._recording = False
        self._recording_lock = threading.Lock()
        self._keyboard: KeyboardListener | None = None

        self._prev_buttons: Dict[str, bool] = {
            "a_button": False, "b_button": False,
            "x_button": False, "y_button": False,
        }

    # ------------------------------------------------------------------
    # VR frame transform
    # ------------------------------------------------------------------
    # _vr_controller_world, _update_arm, _build_action are inherited
    # from VrArmMapper — all filtering / suppression / limiting lives there.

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
        self._keyboard.register("1", self._toggle_flip_x)      # flip left/right
        self._keyboard.register("2", self._toggle_flip_y)      # flip forward/back
        self._keyboard.register("3", self._toggle_flip_z)      # flip up/down
        self._keyboard.register("4", self._toggle_flip_roll)   # flip roll
        self._keyboard.register("5", self._toggle_flip_pitch)  # flip pitch
        self._keyboard.register("6", self._toggle_flip_yaw)    # flip yaw
        self._keyboard.register("f", self._toggle_flip)        # flip X+Y (180°)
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
    print("  keyboard x            -> flip left/right")
    print("  keyboard y            -> flip forward/back")
    print("  keyboard z            -> flip up/down")
    print("  keyboard f            -> flip X+Y together (shortcut)")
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
