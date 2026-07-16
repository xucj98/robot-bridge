"""Takeover scheduler — autonomous ↔ teleop mode switching.

Extends OpenPiSm2SmAsyncScheduler with three modes:

  - **idle** (key 0): master arm set to idle, no commands to slave.
  - **teleop** (key 1): master aligns to slave, enters gravity comp,
    then pushes state via UDP.  Scheduler is a dumb UDP relay
    (master → scheduler → slave).  No policy calls.
  - **autonomous** (key 2): runs the async policy loop (same as parent).

Keyboard:
  - 0: switch to idle
  - 1: switch to teleop (triggers master align → gravity comp)
  - 2: switch to autonomous
  - r: toggle recording (works in any mode)

Transition to teleop always includes master alignment:
  1. get slave pose
  2. master.set_mode("end_pose")
  3. master.execute(slave_pose, blocking=True)  — TOPPRA
  4. master.set_mode("teleop")  — gravity comp
  5. master.start_state_push(scheduler_udp_addr)  — start relay

Mode transitions happen at iteration boundaries (keyboard sets a
pending flag, main loop processes it).  This avoids concurrent state
changes during policy inference or get_obs.
"""

import logging
import socket
import threading
import time
from typing import Any, Dict, Optional
from urllib.parse import urlparse

import numpy as np

from robot_bridge.scheduler.openpi_sm2sm_async import OpenPiSm2SmAsyncScheduler
from robot_bridge.transport.udp_client import UDPClient
from robot_bridge.transport.udp_server import UDPServer
from robot_bridge.transport.websocket import WebSocketClient
from robot_bridge.utils.keyboard import KeyboardListener

logger = logging.getLogger(__name__)


class OpenPiSm2SmAsyncTakeoverScheduler(OpenPiSm2SmAsyncScheduler):
    """Async scheduler with autonomous ↔ teleop mode switching.

    UDP ports are derived as TCP port + 1:
        slave_udp_port  = robot_url port + 1
        master_udp_port = master_url port + 1
    """

    def __init__(
        self,
        policy_url: str,
        robot_url: str,
        master_url: str,
        **kwargs,
    ):
        super().__init__(policy_url=policy_url, robot_url=robot_url, **kwargs)

        self._master_client = WebSocketClient(url=master_url)
        self._slave_udp = UDPClient()

        parsed_robot = urlparse(robot_url)
        self._slave_udp_host = parsed_robot.hostname
        self._slave_udp_port = (parsed_robot.port or 9946) + 1

        parsed_master = urlparse(master_url)
        self._master_host = parsed_master.hostname
        self._master_udp_port = (parsed_master.port or 9948) + 1

        self._mode: str = "idle"
        self._pending_mode: Optional[str] = None
        self._master_udp_server: Optional[UDPServer] = None

        logger.info(
            "Takeover scheduler: master=%s, slave_udp=%s:%d, master_udp_listen=:%d",
            master_url, self._slave_udp_host, self._slave_udp_port, self._master_udp_port,
        )

    # ------------------------------------------------------------------
    # Keyboard
    # ------------------------------------------------------------------
    def setup_keyboard_handlers(self, kl: KeyboardListener):
        kl.register("0", lambda: self._set_pending("idle"))
        kl.register("1", lambda: self._set_pending("teleop"))
        kl.register("2", lambda: self._set_pending("autonomous"))
        kl.register("r", self._toggle_recording)
        kl.register("h", self._homing)
        logger.info("Keyboard: 0=idle  1=teleop  2=autonomous  r=record  h=homing")

    def _set_pending(self, mode: str):
        if self._pending_mode != mode:
            self._pending_mode = mode
            logger.info("Pending mode switch: %s → %s (takes effect at next iteration)", self._mode, mode)

    # ------------------------------------------------------------------
    # Control plane (same methods as the keyboard shortcuts)
    # ------------------------------------------------------------------
    def get_status(self) -> Dict[str, Any]:
        status = super().get_status()
        status.update({
            "mode": self._mode,
            "pending_mode": self._pending_mode,
            "modes": ["idle", "teleop", "autonomous"],
        })
        return status

    def control_actions(self) -> Dict[str, Any]:
        actions = super().control_actions()
        actions.update({
            "set_mode": lambda args: self._set_pending(str(args["mode"])),
            "homing": lambda args: self._homing(),
        })
        return actions

    def _homing(self):
        """Trigger slave + master homing in parallel (runs in a thread)."""
        def _call(client, name):
            try:
                resp = client.call({"cmd": "homing"})
                if resp.get("status") != "ok":
                    logger.error("%s homing failed: %s", name, resp)
            except Exception as e:
                logger.error("%s homing error: %s", name, e)

        def _do_homing():
            logger.info("Homing: slave + master...")
            t_s = threading.Thread(target=_call, args=(self._robot_client, "Slave"), daemon=True)
            t_m = threading.Thread(target=_call, args=(self._master_client, "Master"), daemon=True)
            t_s.start()
            t_m.start()
            t_s.join()
            t_m.join()
            logger.info("Homing complete")

        threading.Thread(target=_do_homing, name="homing", daemon=True).start()

    # ------------------------------------------------------------------
    # UDP relay (master → scheduler → slave)
    # ------------------------------------------------------------------
    def _on_master_state(self, packet: bytes, addr: tuple):
        """Forward master state to slave via UDP (dumb relay)."""
        if self._mode == "teleop":
            self._slave_udp.send(self._slave_udp_host, self._slave_udp_port, packet)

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

        # Exit old mode
        if old == "teleop":
            self._exit_teleop()

        # Set mode before entering new mode so that callbacks
        # (e.g. _on_master_state) see the correct mode immediately.
        self._mode = mode

        # Enter new mode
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

        # 5. Start UDP state push
        local_ip = self._get_local_ip()
        resp = self._master_client.call({
            "cmd": "start_state_push",
            "addr": local_ip,
            "port": self._master_udp_port,
            "hz": 100,
        })
        if resp.get("status") != "ok":
            logger.error("Master start_state_push failed: %s", resp)
            return
        logger.info(
            "Teleop relay: master → scheduler(%s:%d) → slave(%s:%d)",
            local_ip, self._master_udp_port, self._slave_udp_host, self._slave_udp_port,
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
        """Enter autonomous: re-init scheduler state."""
        self.init_state()
        logger.info("Autonomous mode: policy loop starting")

    # ------------------------------------------------------------------
    # Main loop (overrides parent)
    # ------------------------------------------------------------------
    def run(self):
        iteration = 0

        # Start keyboard listener
        self._keyboard = KeyboardListener()
        self.setup_keyboard_handlers(self._keyboard)
        self._keyboard.start()

        # Start UDP listener for master state push
        self._master_udp_server = UDPServer(
            handler=self._on_master_state,
            host="0.0.0.0",
            port=self._master_udp_port,
        )
        self._master_udp_server.start()

        self._start_control()

        logger.info("Scheduler started. Current mode: %s", self._mode)

        try:
            while True:
                # Process pending mode transition
                if self._pending_mode is not None and self._pending_mode != self._mode:
                    self._transition_to(self._pending_mode)
                    self._pending_mode = None

                if self._mode == "autonomous":
                    ok = self._autonomous_step()
                    if ok:
                        iteration += 1
                        self._iteration = iteration
                        if self._debug_iterations > 0 and iteration >= self._debug_iterations:
                            logger.info("Reached %d iterations, stopping.", iteration)
                            break
                elif self._mode == "teleop":
                    time.sleep(0.01)  # UDP relay in handler thread
                else:  # idle
                    time.sleep(0.1)

        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
        finally:
            self._stop_control()
            # Cleanup
            if self._mode == "teleop":
                self._exit_teleop()
            if self._mode == "idle":
                try:
                    self._master_client.call({"cmd": "set_mode", "mode": "idle"})
                except Exception:
                    pass

            if self._keyboard is not None:
                self._keyboard.stop()
            if self._master_udp_server is not None:
                self._master_udp_server.shutdown()

            if self._is_recording():
                logger.info("Stopping recording before shutdown...")
                try:
                    self._robot_client.call({"cmd": "stop_recording"})
                except Exception:
                    pass

            self._slave_udp.close()
            self._master_client.close()
            self._robot_client.close()
            self._policy_client.close()
            logger.info("Scheduler stopped.")

    def _autonomous_step(self) -> bool:
        """Run one iteration of the async policy loop. Returns True on success."""
        t0 = time.time()

        # 1. Get observation
        obs_req = self.build_obs_request()
        t_obs = time.time()
        resp = self._robot_client.call(obs_req)
        t_obs_end = time.time()
        if resp.get("status") != "ok":
            logger.error("get_obs failed: %s", resp)
            time.sleep(0.1)
            return False

        robot_obs = resp["obs"]

        # 2. Build policy input
        policy_obs = self.build_policy_obs(robot_obs)

        # 3. Infer
        t_infer = time.time()
        policy_result = self._policy_client.call(policy_obs)
        t_infer_end = time.time()
        if policy_result.get("status") != "ok":
            logger.error("Policy inference failed: %s", policy_result.get("error"))
            time.sleep(0.1)
            return False

        # 4. Execute
        act_req = self.build_act_request(policy_result, robot_obs)
        t_exec = time.time()
        resp = self._robot_client.call(act_req)
        t_exec_end = time.time()
        if resp.get("status") != "ok":
            logger.error("execute failed: %s", resp)
            time.sleep(0.1)
            return False

        elapsed = time.time() - t0
        logger.debug(
            "iter  obs=%.3fs  infer=%.3fs  exec=%.3fs  total=%.3fs",
            t_obs_end - t_obs, t_infer_end - t_infer, t_exec_end - t_exec, elapsed,
        )

        return True
