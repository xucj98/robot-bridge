"""Takeover scheduler for smp2smp — autonomous ↔ teleop mode switching
with master follow (design: docs/design/master-follow-takeover.md).

Extends :class:`OpenPiScheduler` (phase + prompt + homing reset)
with three modes:

  - **idle** (key i): master arm idle, no commands to the slave.
  - **teleop** (key t): master enters gravity comp and pushes state
    via UDP.  The scheduler relays each packet (master → scheduler →
    slave), applying only the task-level gripper map ``slave = scale
    * master + offset`` (UI-settable; the master reports raw 0-1
    button travel).  No policy calls.
  - **autonomous** (key a): runs the parent's policy loop, and
    **mirrors every executed chunk to the master** (follow): the
    master shadows the slave's trajectory, so a takeover needs no
    alignment — pressing t just switches the master to gravity comp
    and starts the relay.

"Follow" is purely this scheduler's orchestration (master in
end_pose mode + chunks mirrored via ``after_execute``); the master
itself only knows modes and chunk execution.  Alignment survives as
a residual-gated speed-capped trajectory sent through the same
``execute`` command — it runs only when the master is far from the
slave (cold start, arm moved by hand), never on the a↔t hot path.

Entering autonomous is a fresh autonomous start (``_enter_autonomous``):

  - the **phase and shared memory are kept** — the phase from before
    the takeover (or a manual 0-9 override made in any mode) and the
    policy's recurrent task memory seed the fresh tracker;
  - the **master history needs no reset** — teleop actions entered the
    robot's action queue via ``push_action``, so the model sees the
    trajectory the human actually produced;
  - execution starts immediately — switching to autonomous *is* the
    operator's go signal (no pause).

Homing works in any mode and **ends in idle** (the scheduler drops
to idle first — "h, then a to restart"); it homes the slave and
master in parallel and resets phase and shared memory to their initial
values (task reset, parent semantics).  The master homes through its
own chunk path and both arms end at zero, so the next autonomous stretch
resumes follow with ~zero residual.

Mode transitions happen at iteration boundaries.  A switch away from
autonomous invalidates the chunk being computed (same drop mechanism
as homing), so no stale action reaches the robot — and a dropped
chunk never reaches ``after_execute``, so the master never executes
a trajectory the slave did not.  The chunk *already queued* is
dropped too (``clear_actions`` on both arms): the switch takes effect
now rather than after ~1s of queued autonomy, and the recorded action
source (``/robot_bridge/action_source``, published by the robot and
captured in the bag) marks the boundary where behaviour actually
changed.

Keyboard: parent shortcuts plus  i=idle  t=teleop  a=autonomous.
"""

import logging
import socket
import threading
import time
from typing import Any, Dict, Optional
from urllib.parse import urlparse

import numpy as np

from robot_bridge.scheduler.openpi import OpenPiScheduler
from robot_bridge.transport import UDPClient, UDPServer, WebSocketClient
from robot_bridge.utils.keyboard import KeyboardListener
from robot_bridge.utils.trajectory import linear_trajectory

logger = logging.getLogger(__name__)

MODES = ["idle", "teleop", "autonomous"]

# Alignment is residual-gated: below this positional residual (m) the
# master already stands at the slave's pose and the trajectory is
# skipped.  Fixed behaviour, not config (conventions §1).
ALIGN_SKIP_THRESHOLD = 0.02
# Speed cap (m/s) for the alignment trajectory.
ALIGN_SPEED = 0.15


class OpenPiTakeoverScheduler(OpenPiScheduler):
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

    def log_clients(self) -> Dict[str, Any]:
        return {**super().log_clients(), "master": self._master_client}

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
        # Invalidate feedback even when the request arrives inside execute.
        # Committed phase and recurrent memory survive a temporary takeover.
        self._context_epoch += 1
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
    # Homing (slave + master in parallel; ends in idle + paused)
    # ------------------------------------------------------------------
    def _homing(self):
        """Takeover semantics: homing = task reset **ending in idle**
        + paused ("h, then a to restart").  Request the idle
        transition alongside the parent's flags — the in-flight chunk
        is dropped (pending mode + homing both invalidate it), the
        run loop transitions at the iteration boundary and homes in
        idle, so the UI never shows autonomous over a reset robot."""
        self._set_pending("idle")
        super()._homing()

    def _do_homing(self):
        """Ensure the idle transition happened before homing runs.

        The normal path (run-loop top) has already processed the
        pending idle; this covers the race where the request lands
        after the loop-top check but before the parent's homing hook
        inside build_obs_request fires — without this the reset would
        execute with the scheduler still in autonomous."""
        if self._mode != "idle":
            self._transition_to("idle")
        super()._do_homing()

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

        # Drop both arms' queued futures — after the old mode's action
        # source is shut off (relay stopped above, chunks invalidated by
        # _set_pending), so nothing refills them.  This is what makes
        # the switch immediate instead of "immediate after the in-flight
        # chunk drains", and it is what makes the recorded action-source
        # boundary exact.
        self._clear_actions()
        self._set_action_source(mode)

        if mode == "teleop":
            self._enter_teleop()
        elif mode == "idle":
            self._enter_idle()
        elif mode == "autonomous":
            self._enter_autonomous()

        logger.info("Mode: %s → %s", old, mode)

    def _clear_actions(self):
        """Drop queued-but-unexecuted actions on both arms.

        Both arms, because they run one shared trajectory: cutting only
        the slave would leave the master finishing the mirrored chunk
        and drifting ahead of the arm it is supposed to shadow.  Both
        arms then hold their last commanded target until the new mode's
        actions arrive.
        """
        for client, name in (
            (self._robot_client, "Slave"),
            (self._master_client, "Master"),
        ):
            try:
                resp = client.call({"cmd": "clear_actions"})
                if resp.get("status") != "ok":
                    logger.warning("%s clear_actions failed: %s", name, resp)
                else:
                    logger.info(
                        "%s dropped %d queued actions", name, resp.get("dropped", 0)
                    )
            except Exception as e:
                logger.warning("%s clear_actions error: %s", name, e)
        if self._memory_context is not None:
            self._memory_context.drop_pending("takeover")

    # ------------------------------------------------------------------
    # Master alignment (residual-gated) + follow mirroring
    # ------------------------------------------------------------------
    def _get_slave_pose(self) -> np.ndarray:
        resp = self._robot_client.call({"cmd": "get_obs", "slave_state_ts": [0.0]})
        if resp.get("status") != "ok":
            raise RuntimeError(f"slave get_obs failed: {resp}")
        return np.asarray(resp["obs"]["slave_state"], dtype=np.float32)[0]

    def _get_master_pose(self) -> np.ndarray:
        resp = self._master_client.call({"cmd": "get_obs", "master_state_ts": [0.0]})
        if resp.get("status") != "ok":
            raise RuntimeError(f"master get_obs failed: {resp}")
        return np.asarray(resp["obs"]["master_state"], dtype=np.float32)[0]

    def _ensure_master_aligned(self):
        """Put the master in end_pose mode at the slave's pose.

        Idempotent: with follow having tracked the slave (the normal
        a↔t path) the residual is ~0 and the alignment trajectory is
        skipped — this is what makes takeover seamless.  A large
        residual (cold start, master moved by hand) runs a
        speed-capped linear trajectory through the ordinary chunk
        path (blocking).
        """
        resp = self._master_client.call({"cmd": "set_mode", "mode": "end_pose"})
        if resp.get("status") != "ok":
            raise RuntimeError(f"master set_mode(end_pose) failed: {resp}")

        slave_pose = self._get_slave_pose()
        master_pose = self._get_master_pose()
        diff = master_pose - slave_pose
        residual = max(
            float(np.linalg.norm(diff[:3])),
            float(np.linalg.norm(diff[7:10])),
        )
        if residual <= ALIGN_SKIP_THRESHOLD:
            logger.info("Master aligned (residual %.3fm), alignment skipped", residual)
            return

        traj = linear_trajectory(master_pose, slave_pose, ALIGN_SPEED, self._control_hz)
        logger.info(
            "Aligning master to slave: residual=%.3fm, %d steps @ %.2f m/s",
            residual, len(traj), ALIGN_SPEED,
        )
        resp = self._master_client.call({
            "cmd": "execute", "actions": {"arms": traj}, "blocking": True,
        })
        if resp.get("status") != "ok":
            raise RuntimeError(f"master alignment failed: {resp}")
        logger.info("Master aligned to slave")

    def after_execute(self, act_req: Dict[str, Any]):
        """Mirror the executed chunk to the master (follow).

        The master assigns its own timestamps with the same algorithm
        as the slave, so back-to-back delivery keeps both timelines
        aligned.  A mirror failure must not stop the policy loop —
        the master is auxiliary; the residual gate re-aligns on the
        next mode transition if follow silently lagged.
        """
        if self._pending_mode is not None and self._pending_mode != "autonomous":
            if self._memory_context is not None and self._pending_memory_prediction is not None:
                self._memory_context.discard_prediction(
                    self._pending_memory_prediction[0], "takeover"
                )
                self._pending_memory_prediction = None
            self._pending_feedback = None
            return
        feedback = self._pending_feedback
        super().after_execute(act_req)
        if feedback is not None and feedback["context_epoch"] != self._context_epoch:
            return
        if self._mode != "autonomous":
            return
        try:
            resp = self._master_client.call({
                "cmd": "execute", "actions": act_req["actions"], "blocking": False,
            })
            if resp.get("status") != "ok":
                logger.warning("Follow mirror failed: %s", resp)
        except Exception as e:
            logger.warning("Follow mirror error: %s", e)

    # ------------------------------------------------------------------
    # Mode entries / exits
    # ------------------------------------------------------------------
    def _enter_teleop(self):
        """Gravity comp + relay.  No alignment on the hot path: with
        follow active the master already stands at the slave's pose
        (the residual gate re-runs the trajectory only from cold
        states, e.g. idle → teleop with the master parked elsewhere)."""
        try:
            self._ensure_master_aligned()
        except Exception as e:
            logger.error("Teleop entry: master alignment failed: %s", e)
            return

        # Gravity comp (clears the master's buffer + gate internally)
        resp = self._master_client.call({"cmd": "set_mode", "mode": "teleop"})
        if resp.get("status") != "ok":
            logger.error("Master set_mode(teleop) failed: %s", resp)
            return
        logger.info("Master in gravity comp mode")

        # Start UDP state push (to this scheduler's own listener)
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
        """Stop the relay.  The master's next mode is the incoming
        mode's business (idle sets idle, autonomous sets end_pose) —
        no idle detour in between."""
        try:
            self._master_client.call({"cmd": "stop_state_push"})
        except Exception as e:
            logger.warning("stop_state_push failed: %s", e)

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
        Phase (including any manual override), its lock, and recurrent
        shared memory survive untouched.  Only homing is a task reset.
        Switching to autonomous is the operator's go signal: no pause.

        Also starts follow: master executable (end_pose) and at the
        slave's pose, ready to shadow the mirrored chunks.  A master
        failure degrades to follow-less autonomy (logged) — the
        policy loop must not depend on the master being up.
        """
        try:
            self._ensure_master_aligned()
        except Exception as e:
            logger.error(
                "Follow setup failed: %s (autonomous continues without follow)", e
            )

        self._auto_starting = True
        self._last_logged_phase = None
        self._single_step = False
        self._step_event.set()
        logger.info(
            "Autonomous: starting with phase %.2f%s",
            self._phase, " (locked)" if self._phase_locked else "",
        )

    # ------------------------------------------------------------------
    # Main loop (mode machine around the shared lifecycle)
    # ------------------------------------------------------------------
    def _startup(self):
        super()._startup()
        # Correct the base's "autonomous": this scheduler starts in idle.
        self._set_action_source(self._mode)
        self._master_state_listener = UDPServer(
            handler=self._on_master_state,
            host="0.0.0.0",
            port=0,  # ephemeral; told to the master via start_state_push
        )
        self._master_state_listener.start()

    def _shutdown(self):
        # Stop the teleop path first so no master packets flow while
        # closing; leave the master in idle regardless of mode (it may
        # be in gravity comp or end_pose from a previous crashed run).
        if self._mode == "teleop":
            self._exit_teleop()  # stops the state push
        self._set_action_source("idle")
        try:
            self._master_client.call({"cmd": "set_mode", "mode": "idle"})
        except Exception as e:
            logger.warning("Master set_mode(idle) on shutdown failed: %s", e)

        if self._master_state_listener is not None:
            self._master_state_listener.shutdown()
        self._slave_udp_client.close()
        self._master_client.close()
        super()._shutdown()

    def run(self):
        self._startup()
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

                # Homing runs here for every mode: an autonomous h
                # sets pending idle (see _homing), the transition
                # above lands first, and this branch homes in idle.
                # _do_homing itself forces idle as a race backstop.
                if self._homing_requested and self._mode != "autonomous":
                    self._do_homing()

                if self._mode == "autonomous":
                    if not self._loop_step():
                        break
                elif self._mode == "teleop":
                    time.sleep(0.01)  # UDP relay runs in the handler thread
                else:  # idle
                    time.sleep(0.1)

        except KeyboardInterrupt:
            logger.info("Interrupted by user.")
        finally:
            self._shutdown()
