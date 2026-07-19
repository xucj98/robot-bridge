"""Takeover scheduler for smp2smp — autonomous ↔ teleop mode switching.

Extends :class:`OpenPiSmp2SmpScheduler` (phase + prompt + homing reset)
with three modes:

  - **idle** (key i): master arm idle, no commands to the slave.
  - **teleop** (key t): master aligns to the slave, enters gravity
    comp, then pushes state via UDP.  The scheduler relays each packet
    (master → scheduler → slave), applying only the task-level gripper
    map ``slave = scale * master + offset`` (UI-settable; the master
    reports raw 0-1 button travel).  No policy calls.
  - **autonomous** (key a): runs the parent's policy loop.

Entering autonomous is a pipeline re-entry (``_reset_pipeline``):

  - the **phase is kept** — the phase from before the takeover (or a
    manual 0-9 override made in any mode) seeds the fresh tracker;
  - the **master history needs no reset** — teleop actions entered the
    robot's action queue via ``push_action``, so the model sees the
    trajectory the human actually produced;
  - execution starts immediately — switching to autonomous *is* the
    operator's go signal (no pause).

Homing works in any mode (in teleop the scheduler drops to idle
first); it homes the slave and master in parallel and resets the
phase to initial (task reset, parent semantics).

Mode transitions happen at iteration boundaries.  A switch away from
autonomous invalidates the chunk being computed (same drop mechanism
as homing), so no stale action reaches the robot.

Keyboard: parent shortcuts plus  i=idle  t=teleop  a=autonomous.
"""

import logging
import socket
import threading
import time
from typing import Any, Dict, Optional
from urllib.parse import urlparse

import numpy as np

from robot_bridge.scheduler.openpi_smp2smp import OpenPiSmp2SmpScheduler
from robot_bridge.transport import UDPClient, UDPServer, WebSocketClient
from robot_bridge.utils.keyboard import KeyboardListener

logger = logging.getLogger(__name__)

MODES = ["idle", "teleop", "autonomous"]


class OpenPiSmp2SmpTakeoverScheduler(OpenPiSmp2SmpScheduler):
    """smp2smp scheduler with autonomous ↔ teleop mode switching.

    Teleop UDP ports:
        slave_udp_port = robot_url port + 1 — the slave *server's* own
            UDP listener (each server owns TCP port P and UDP P+1).
        master-state listener — an ephemeral port picked by *this*
            process and told to the master via ``start_state_push``;
            it is the scheduler's port, not derived from the master's
            port space (deriving it as master TCP+1 would steal the
            master server's UDP port when they share a machine).
    """

    def __init__(
        self,
        policy_url: str,
        robot_url: str,
        master_url: str,
        gripper_scale: float = 4.5,
        gripper_offset: float = 0.0,
        **kwargs,
    ):
        super().__init__(policy_url=policy_url, robot_url=robot_url, **kwargs)

        # Task-level gripper map, applied in the teleop relay:
        #   slave_gripper = scale * master_button(0-1) + offset
        # Settable from the control UI — some tasks are more comfortable
        # to teleop with a smaller opening range.
        self._gripper_scale = float(gripper_scale)
        self._gripper_offset = float(gripper_offset)

        self._master_client = WebSocketClient(url=master_url)
        self._slave_udp_client = UDPClient()

        parsed_robot = urlparse(robot_url)
        self._slave_udp_host = parsed_robot.hostname
        self._slave_udp_port = (parsed_robot.port or 9946) + 1

        self._master_host = urlparse(master_url).hostname

        self._mode: str = "idle"
        self._pending_mode: Optional[str] = None
        self._master_state_listener: Optional[UDPServer] = None

        logger.info(
            "Takeover scheduler: master=%s, slave_udp=%s:%d",
            master_url, self._slave_udp_host, self._slave_udp_port,
        )

    # ------------------------------------------------------------------
    # Keyboard / control plane
    # ------------------------------------------------------------------
    def setup_keyboard_handlers(self, kl: KeyboardListener):
        super().setup_keyboard_handlers(kl)
        kl.register("i", lambda: self._set_pending("idle"))
        kl.register("t", lambda: self._set_pending("teleop"))
        kl.register("a", lambda: self._set_pending("autonomous"))
        logger.info("Keyboard: i=idle  t=teleop  a=autonomous")

    def get_status(self) -> Dict[str, Any]:
        status = super().get_status()
        status.update({
            "mode": self._mode,
            "pending_mode": self._pending_mode,
            "modes": MODES,
            "gripper_map": {
                "scale": self._gripper_scale,
                "offset": self._gripper_offset,
            },
        })
        return status

    def control_actions(self) -> Dict[str, Any]:
        actions = super().control_actions()
        actions["set_mode"] = lambda args: self._set_pending(str(args["mode"]))
        actions["set_gripper_map"] = lambda args: self._set_gripper_map(args)
        return actions

    def _set_gripper_map(self, args: Dict[str, Any]):
        if "scale" in args:
            self._gripper_scale = float(args["scale"])
        if "offset" in args:
            self._gripper_offset = float(args["offset"])
        logger.info(
            "Gripper map: slave = %.3f × master + %.3f",
            self._gripper_scale, self._gripper_offset,
        )

    def _set_pending(self, mode: str):
        if mode not in MODES:
            logger.warning("Unknown mode: %s", mode)
            return
        if self._pending_mode == mode or (self._pending_mode is None and self._mode == mode):
            return
        self._pending_mode = mode
        logger.info("Pending mode switch: %s → %s (takes effect at next iteration)",
                    self._mode, mode)
        # Release a chunk waiting at the single-step gate so it gets
        # dropped and the loop reaches the transition point.
        self._step_event.set()

    def _chunk_invalidated(self) -> bool:
        # A pending switch away from autonomous invalidates the chunk
        # being computed, exactly like a pending homing.
        return (
            super()._chunk_invalidated()
            or (self._pending_mode is not None and self._pending_mode != "autonomous")
        )

    # ------------------------------------------------------------------
    # Homing (slave + master in parallel)
    # ------------------------------------------------------------------
    def _call_homing(self):
        def _call(client, name):
            try:
                resp = client.call({"cmd": "homing"})
                if resp.get("status") != "ok":
                    logger.error("%s homing failed: %s", name, resp)
            except Exception as e:
                logger.error("%s homing error: %s", name, e)

        logger.info("Homing: slave + master...")
        t_s = threading.Thread(target=_call, args=(self._robot_client, "Slave"), daemon=True)
        t_m = threading.Thread(target=_call, args=(self._master_client, "Master"), daemon=True)
        t_s.start()
        t_m.start()
        t_s.join()
        t_m.join()
        logger.info("Homing complete")

    # ------------------------------------------------------------------
    # UDP relay (master → scheduler → slave)
    # ------------------------------------------------------------------
    def _on_master_state(self, msg: dict, addr: tuple):
        """Forward master state to slave via UDP, mapping the raw
        gripper button travel (0-1) to slave gripper units."""
        if self._mode != "teleop":
            return
        action = msg["action"]
        for i in (6, 13):  # gripper_l, gripper_r
            action[i] = self._gripper_scale * action[i] + self._gripper_offset
        self._slave_udp_client.send(self._slave_udp_host, self._slave_udp_port, msg)

    def _get_local_ip(self) -> str:
        """Get the local IP that the master can reach."""
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            s.connect((self._master_host, 80))
            return s.getsockname()[0]
        finally:
            s.close()

    # ------------------------------------------------------------------
    # Mode transitions
    # ------------------------------------------------------------------
    def _transition_to(self, mode: str):
        old = self._mode

        if old == "teleop":
            self._exit_teleop()

        # Set mode before entering the new mode so that callbacks
        # (e.g. _on_master_state) see the correct mode immediately.
        self._mode = mode

        if mode == "teleop":
            self._enter_teleop()
        elif mode == "idle":
            self._enter_idle()
        elif mode == "autonomous":
            self._enter_autonomous()

        logger.info("Mode: %s → %s", old, mode)

    def _enter_teleop(self):
        """Transition into teleop: align master → gravity comp → start relay."""
        # 1. Get slave pose
        resp = self._robot_client.call({"cmd": "get_obs", "slave_state_ts": [0.0]})
        if resp.get("status") != "ok":
            logger.error("Failed to get slave pose for alignment: %s", resp)
            return
        slave_pose = resp["obs"]["slave_state"][0]
        logger.info("Aligning master to slave pose: l=%s r=%s", slave_pose[:3], slave_pose[7:10])

        # 2. Master → end_pose mode
        resp = self._master_client.call({"cmd": "set_mode", "mode": "end_pose"})
        if resp.get("status") != "ok":
            logger.error("Master set_mode(end_pose) failed: %s", resp)
            return

        # 3. TOPPRA alignment (blocking)
        actions = {"arms": slave_pose.reshape(1, 14).astype(np.float32)}
        resp = self._master_client.call({"cmd": "execute", "actions": actions, "blocking": True})
        if resp.get("status") != "ok":
            logger.error("Master alignment failed: %s", resp)
            return
        logger.info("Master aligned to slave")

        # 4. Gravity comp
        resp = self._master_client.call({"cmd": "set_mode", "mode": "teleop"})
        if resp.get("status") != "ok":
            logger.error("Master set_mode(teleop) failed: %s", resp)
            return
        logger.info("Master in gravity comp mode")

        # 5. Start UDP state push (to this scheduler's own listener)
        local_ip = self._get_local_ip()
        listen_port = self._master_state_listener.port
        resp = self._master_client.call({
            "cmd": "start_state_push",
            "addr": local_ip,
            "port": listen_port,
            "hz": 100,
        })
        if resp.get("status") != "ok":
            logger.error("Master start_state_push failed: %s", resp)
            return
        logger.info(
            "Teleop relay: master → scheduler(%s:%d) → slave(%s:%d)",
            local_ip, listen_port, self._slave_udp_host, self._slave_udp_port,
        )

    def _exit_teleop(self):
        """Exit teleop: stop relay, master to idle."""
        try:
            self._master_client.call({"cmd": "stop_state_push"})
        except Exception as e:
            logger.warning("stop_state_push failed: %s", e)

        try:
            self._master_client.call({"cmd": "set_mode", "mode": "idle"})
        except Exception as e:
            logger.warning("Master set_mode(idle) on exit failed: %s", e)

    def _enter_idle(self):
        """Enter idle: master to idle, no slave commands."""
        try:
            self._master_client.call({"cmd": "set_mode", "mode": "idle"})
        except Exception as e:
            logger.warning("Master set_mode(idle) failed: %s", e)

    def _enter_autonomous(self):
        """Entering auto = a fresh autonomous start (auto_starting): the
        first state takes training's drop-master form (master :=
        current slave, mask=1) — same as startup and post-homing.
        The phase (a plain scalar, including any manual override made
        meanwhile) and its lock survive untouched.  Switching to
        autonomous is the operator's go signal: no pause.
        """
        self._auto_starting = True
        self._last_logged_phase = None
        self._single_step = False
        self._step_event.set()
        logger.info(
            "Autonomous: starting with phase %.2f%s",
            self._phase, " (locked)" if self._phase_locked else "",
        )

    # ------------------------------------------------------------------
    # Main loop (mode machine around run_iteration)
    # ------------------------------------------------------------------
    def run(self):
        self._keyboard = KeyboardListener()
        self.setup_keyboard_handlers(self._keyboard)
        self._keyboard.start()

        self._master_state_listener = UDPServer(
            handler=self._on_master_state,
            host="0.0.0.0",
            port=0,  # ephemeral; told to the master via start_state_push
        )
        self._master_state_listener.start()

        self._start_control()

        logger.info("Scheduler started. Current mode: %s", self._mode)

        try:
            while True:
                # Process pending mode transition (snapshot to keep the
                # window for losing a concurrent keypress minimal)
                pending = self._pending_mode
                if pending is not None:
                    self._pending_mode = None
                    if pending != self._mode:
                        self._transition_to(pending)

                # Homing outside autonomous runs here (inside
                # autonomous the parent handles it at obs time).
                if self._homing_requested and self._mode != "autonomous":
                    if self._mode == "teleop":
                        self._transition_to("idle")
                    self._do_homing()

                if self._mode == "autonomous":
                    result = self.run_iteration()
                    if result == "stop":
                        break
                    if result == "retry":
                        time.sleep(0.1)
                        continue
                    if result == "skip":
                        continue
                    self._iteration += 1
                    if self._debug_iterations > 0 and self._iteration >= self._debug_iterations:
                        logger.info("Reached %d iterations, stopping.", self._debug_iterations)
                        break
                elif self._mode == "teleop":
                    time.sleep(0.01)  # UDP relay runs in the handler thread
                else:  # idle
                    time.sleep(0.1)

        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
        finally:
            self._stop_control()
            if self._mode == "teleop":
                self._exit_teleop()
            if self._mode == "idle":
                try:
                    self._master_client.call({"cmd": "set_mode", "mode": "idle"})
                except Exception:
                    pass

            if self._keyboard is not None:
                self._keyboard.stop()
            if self._master_state_listener is not None:
                self._master_state_listener.shutdown()

            if self._is_recording():
                logger.info("Stopping recording before shutdown...")
                try:
                    self._robot_client.call({"cmd": "stop_recording"})
                except Exception:
                    pass

            self._slave_udp_client.close()
            self._master_client.close()
            self._robot_client.close()
            self._policy_client.close()
            logger.info("Scheduler stopped.")
