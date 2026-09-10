"""Tests for the smp2smp takeover scheduler (mode machine on top of
the phase/prompt pipeline, plus master follow).

The robot is the offline controller (real queue semantics), the policy
is the echo FakePhaseBackend, and the master server wraps a recording
stub controller — good enough for construction, the idle/autonomous
paths, and the mode-transition call sequences (teleop data flow needs
real master hardware).
"""

import re
import threading
import time

import numpy as np
import pytest

from robot_bridge.policy.server import create_policy_server
from robot_bridge.robot.controllers.mock import MockRobotController
from robot_bridge.robot.controllers.x2robot_offline import X2RobotOfflineController
from robot_bridge.robot.server import create_robot_server
from robot_bridge.scheduler.openpi_takeover import (
    ALIGN_SKIP_THRESHOLD,
    OpenPiTakeoverScheduler,
)
from robot_bridge.transport import UDPServer, WebSocketClient

from tests.scheduler.test_openpi import (  # noqa: F401
    FakeFullStateMemoryBackend, FakePhaseBackend, dataset_dir,
    H, F, MOVE, LATENCY, SOURCE_FPS,
)

PORT = 18820


class RecordingMaster(MockRobotController):
    """Master stub: records the wire calls the scheduler makes and
    serves a settable master_state (the follow/alignment contract:
    ``execute`` jumps the reported pose to the chunk's last row)."""

    def __init__(self, config=None):
        super().__init__(config or {})
        self.calls = []
        self.master_pose = np.zeros(14, dtype=np.float32)

    def get_obs(self, slave_state_ts=None, master_state_ts=None,
                image_ts=None, image_format=None, wait_condition=None):
        if master_state_ts is None:
            return {}
        return {"master_state": np.stack([self.master_pose] * len(master_state_ts))}

    def execute(self, actions, blocking=False):
        arms = np.asarray(actions["arms"], dtype=np.float32)
        self.calls.append(("execute", arms.shape, blocking))
        self.master_pose = arms[-1].copy()

    def set_mode(self, mode):
        self.calls.append(("set_mode", mode))

    def start_state_push(self, addr, port, hz=100.0):
        self.calls.append(("start_state_push", addr, port))

    def stop_state_push(self):
        self.calls.append(("stop_state_push",))

    def homing(self):
        self.calls.append(("homing",))

    def clear_actions(self):
        self.calls.append(("clear_actions",))
        return 0

    def mirror_executes(self):
        return [c for c in self.calls if c[0] == "execute" and c[2] is False]

    def align_executes(self):
        return [c for c in self.calls if c[0] == "execute" and c[2] is True]


class RecordingSlave(X2RobotOfflineController):
    """Offline controller (real queue semantics) plus a log of the
    transition-time calls the scheduler makes on the slave."""

    def __init__(self, config):
        super().__init__(config)
        self.calls = []

    def clear_actions(self):
        self.calls.append(("clear_actions",))
        return super().clear_actions()

    def set_action_source(self, source):
        self.calls.append(("set_action_source", source))
        super().set_action_source(source)

    def sources(self):
        return [c[1] for c in self.calls if c[0] == "set_action_source"]


@pytest.fixture()
def stack(dataset_dir, tmp_path):  # noqa: F811
    controller = RecordingSlave({
        "dataset_dir": str(dataset_dir),
        "output_dir": str(tmp_path),
    })
    robot_server = create_robot_server(controller, host="127.0.0.1", port=PORT)
    backend = FakePhaseBackend()
    policy_server = create_policy_server(backend, host="127.0.0.1", port=PORT + 1)
    master = RecordingMaster()
    master_server = create_robot_server(master, host="127.0.0.1", port=PORT + 2)
    for srv in (robot_server, policy_server, master_server):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.5)

    cfg_client = WebSocketClient(url=f"ws://127.0.0.1:{PORT}")
    assert cfg_client.call({"cmd": "configure", "master_source": "last_infer"})["status"] == "ok"
    cfg_client.close()

    scheduler = OpenPiTakeoverScheduler(
        policy_url=f"ws://127.0.0.1:{PORT + 1}",
        robot_url=f"ws://127.0.0.1:{PORT}",
        master_url=f"ws://127.0.0.1:{PORT + 2}",
        latency_step=LATENCY,
        move_steps=MOVE,
        control_hz=SOURCE_FPS,
        debug_iterations=3,
    )
    yield scheduler, backend, master, controller

    robot_server.shutdown()
    policy_server.shutdown()
    master_server.shutdown()


@pytest.fixture()
def memory_stack(dataset_dir, tmp_path):  # noqa: F811
    """Takeover stack backed by a full-state shared-memory policy."""
    port = PORT + 10
    controller = RecordingSlave({
        "dataset_dir": str(dataset_dir),
        "output_dir": str(tmp_path),
    })
    robot_server = create_robot_server(controller, host="127.0.0.1", port=port)
    backend = FakeFullStateMemoryBackend()
    policy_server = create_policy_server(backend, host="127.0.0.1", port=port + 1)
    master = RecordingMaster()
    master_server = create_robot_server(master, host="127.0.0.1", port=port + 2)
    for srv in (robot_server, policy_server, master_server):
        threading.Thread(target=srv.serve_forever, daemon=True).start()
    time.sleep(0.5)

    cfg_client = WebSocketClient(url=f"ws://127.0.0.1:{port}")
    assert cfg_client.call({"cmd": "configure", "master_source": "last_infer"})["status"] == "ok"
    cfg_client.close()

    scheduler = OpenPiTakeoverScheduler(
        policy_url=f"ws://127.0.0.1:{port + 1}",
        robot_url=f"ws://127.0.0.1:{port}",
        master_url=f"ws://127.0.0.1:{port + 2}",
        latency_step=LATENCY,
        move_steps=MOVE,
        control_hz=SOURCE_FPS,
        debug_iterations=1,
    )
    yield scheduler, backend, master, controller

    robot_server.shutdown()
    policy_server.shutdown()
    master_server.shutdown()


def test_mode_state_and_actions(stack):
    scheduler, _, _, _ = stack
    assert scheduler._mode == "idle"

    status = scheduler.get_status()
    assert status["mode"] == "idle"
    assert status["modes"] == ["idle", "teleop", "autonomous"]
    assert "set_mode" in status["actions"]
    assert "press_digit" in status["actions"]  # phase digits coexist with modes

    # pending switch away from autonomous invalidates in-flight chunks
    scheduler._set_pending("teleop")
    assert scheduler._pending_mode == "teleop"
    assert scheduler._chunk_invalidated() is True
    assert scheduler._step_event.is_set()  # gate released for the drop

    scheduler._pending_mode = "autonomous"
    assert scheduler._chunk_invalidated() is True  # old input stays invalid
    scheduler._iter_context_epoch = scheduler._context_epoch  # next observation
    assert scheduler._chunk_invalidated() is False
    scheduler._pending_mode = None


def test_gripper_map_action_and_relay(stack):
    """UI sets slave = a × master + b; the teleop relay applies it to
    the raw 0-1 button travel pushed by the master."""
    scheduler, _, _, _ = stack
    status = scheduler.get_status()
    assert status["gripper_map"] == {"scale": 4.5, "offset": 0.0}
    assert "set_gripper_map" in status["actions"]

    scheduler.control_actions()["set_gripper_map"]({"scale": 2.0, "offset": 0.5})
    assert scheduler.get_status()["gripper_map"] == {"scale": 2.0, "offset": 0.5}

    sent = []
    scheduler._slave_udp_client = type(
        "CaptureUDP", (), {
            "send": lambda self, host, port, msg: sent.append(msg),
            "close": lambda self: None,
        },
    )()
    action = [float(i) for i in range(14)]
    action[6], action[13] = 1.0, 0.5  # raw button travel

    def packet():
        return {"cmd": "state", "seq": 0, "ts": 1.0, "action": list(action)}

    scheduler._on_master_state(packet(), ("127.0.0.1", 0))
    assert not sent  # idle: relay off

    scheduler._mode = "teleop"
    scheduler._on_master_state(packet(), ("127.0.0.1", 0))
    out = sent[0]["action"]
    assert out[6] == pytest.approx(2.0 * 1.0 + 0.5)
    assert out[13] == pytest.approx(2.0 * 0.5 + 0.5)
    assert out[:6] == action[:6]      # poses untouched
    assert out[7:13] == action[7:13]


def test_enter_autonomous_keeps_phase_and_runs(stack):
    scheduler, _, _, _ = stack
    # operator (or a previous autonomous stretch) set phase 3
    scheduler._set_phase(3)
    scheduler._single_step = True  # e.g. leftover from a paused stretch

    scheduler._transition_to("autonomous")

    assert scheduler._mode == "autonomous"
    assert scheduler._single_step is False  # switching = go signal
    assert scheduler._auto_starting is True    # pipeline resync
    assert scheduler._phase == 3.0          # phase kept (plain member)


def test_takeover_mode_switch_keeps_memory(memory_stack):
    """A temporary idle/takeover transition is not a task reset: the
    recurrent target survives, just like phase.  Homing owns reset."""
    scheduler, _, master, _ = memory_stack
    scheduler._dense_memory = np.asarray([0.0, 1.0, 0.0], dtype=np.float32)
    master.master_pose = scheduler._get_slave_pose()

    scheduler._transition_to("autonomous")
    scheduler._transition_to("idle")
    scheduler._transition_to("autonomous")

    np.testing.assert_array_equal(scheduler._dense_memory, [0.0, 1.0, 0.0])


def test_enter_autonomous_keeps_phase_lock(stack):
    scheduler, _, _, _ = stack
    scheduler._set_phase(4)
    scheduler._toggle_phase_lock()

    scheduler._transition_to("autonomous")

    assert scheduler._phase_locked is True  # lock survives the switch
    assert scheduler._phase == 4.0
    # locked: an executed chunk does not advance the phase
    scheduler._iter_latency = LATENCY
    scheduler._iter_context_epoch = scheduler._context_epoch
    policy_result = {"actions": np.full((20, 29), 9.0, dtype=np.float32)}
    robot_obs = {
        "slave_state": np.zeros((H + 1, 14), dtype=np.float32),
        "master_state": np.zeros((H + 1 + 3, 14), dtype=np.float32),
    }
    assert scheduler.build_act_request(policy_result, robot_obs) is not None
    assert scheduler._phase == 4.0


def test_mid_inference_phase_override_drops_chunk(stack):
    """An override landing while a chunk is being inferred invalidates
    that chunk: it is dropped and it never advances the phase."""
    scheduler, _, _, _ = stack
    scheduler._transition_to("autonomous")
    scheduler._iter_latency = LATENCY
    scheduler._iter_context_epoch = scheduler._context_epoch  # obs snapshot

    policy_result = {"actions": np.full((20, 29), 2.0, dtype=np.float32)}
    robot_obs = {
        "slave_state": np.zeros((H + 1, 14), dtype=np.float32),
        "master_state": np.zeros((H + 1 + 3, 14), dtype=np.float32),
    }

    # no override: a successful chunk advances to the prediction
    req = scheduler.build_act_request(policy_result, robot_obs)
    assert req is not None
    scheduler.after_execute(req)
    assert scheduler._phase == 2.0

    # override mid-inference: chunk dropped, manual phase intact
    scheduler._iter_context_epoch = scheduler._context_epoch
    scheduler._set_phase(5)
    req = scheduler.build_act_request(policy_result, robot_obs)
    assert req is None
    assert scheduler._phase == 5.0  # not clobbered by the stale chunk


# ----------------------------------------------------------------------
# Follow (master mirroring) + seamless takeover
# ----------------------------------------------------------------------

def test_enter_autonomous_starts_follow(stack):
    """Entering autonomous puts the master in end_pose mode and aligns
    it to the slave when the residual is large (cold start)."""
    scheduler, _, master, _ = stack
    slave_pose = scheduler._get_slave_pose()
    master.master_pose = slave_pose + np.float32(
        [0.5, 0, 0, 0, 0, 0, 0] + [0] * 7  # 0.5m off on the left arm
    )

    scheduler._transition_to("autonomous")

    assert master.calls[0] == ("clear_actions",)  # queued future dropped first
    assert master.calls[1] == ("set_mode", "end_pose")
    aligns = master.align_executes()
    assert len(aligns) == 1
    assert aligns[0][1][1] == 14  # (N, 14) trajectory
    assert aligns[0][1][0] > 2    # speed-capped: many steps for 0.5m
    # alignment contract: master now reports the slave pose
    np.testing.assert_allclose(master.master_pose, slave_pose, atol=1e-5)


def test_enter_autonomous_skips_align_when_close(stack):
    scheduler, _, master, _ = stack
    slave_pose = scheduler._get_slave_pose()
    master.master_pose = slave_pose.copy()
    master.master_pose[0] += ALIGN_SKIP_THRESHOLD / 2

    scheduler._transition_to("autonomous")

    assert ("set_mode", "end_pose") in master.calls
    assert master.align_executes() == []


def test_after_execute_mirrors_only_in_autonomous(stack):
    scheduler, _, master, _ = stack
    act_req = {
        "cmd": "execute",
        "actions": {"arms": np.zeros((5, 14), dtype=np.float32)},
        "blocking": False,
    }

    scheduler._mode = "idle"
    scheduler.after_execute(act_req)
    assert master.mirror_executes() == []

    scheduler._mode = "autonomous"
    scheduler.after_execute(act_req)
    mirrors = master.mirror_executes()
    assert len(mirrors) == 1
    assert mirrors[0][1] == (5, 14)


def test_enter_teleop_seamless_after_follow(stack):
    """The a→t hot path: master already at the slave pose (follow), so
    teleop entry is set_mode(end_pose) → [no align] → set_mode(teleop)
    → start_state_push."""
    scheduler, _, master, _ = stack
    scheduler._master_state_listener = UDPServer(
        handler=lambda *a: None, host="127.0.0.1", port=0,
    )
    master.master_pose = scheduler._get_slave_pose()  # follow kept them together
    master.calls.clear()

    scheduler._transition_to("teleop")

    names = [c[0] for c in master.calls]
    assert master.align_executes() == []  # seamless: no alignment
    assert names == ["clear_actions", "set_mode", "set_mode", "start_state_push"]
    assert master.calls[1] == ("set_mode", "end_pose")
    assert master.calls[2] == ("set_mode", "teleop")

    scheduler._master_state_listener.shutdown()


def test_enter_teleop_aligns_from_cold_state(stack):
    """idle → teleop with the master parked elsewhere: the residual
    gate inserts the alignment trajectory before gravity comp."""
    scheduler, _, master, _ = stack
    scheduler._master_state_listener = UDPServer(
        handler=lambda *a: None, host="127.0.0.1", port=0,
    )
    master.master_pose = scheduler._get_slave_pose() + np.float32(
        [0, 0, 0, 0, 0, 0, 0] + [0.3, 0, 0] + [0] * 4  # right arm 0.3m off
    )
    master.calls.clear()

    scheduler._transition_to("teleop")

    kinds = [(c[0], c[2] if c[0] == "execute" else None) for c in master.calls]
    assert kinds == [
        ("clear_actions", None),
        ("set_mode", None),            # end_pose
        ("execute", True),             # blocking alignment trajectory
        ("set_mode", None),            # teleop (gravity comp)
        ("start_state_push", None),
    ]

    scheduler._master_state_listener.shutdown()


# ----------------------------------------------------------------------
# Transition = immediate cut + recorded provenance
# ----------------------------------------------------------------------

def test_transition_clears_both_queues_and_declares_the_source(stack):
    """Every transition drops the queued future on *both* arms (the
    switch takes effect now, not after the in-flight chunk drains) and
    declares the new source for the recorder."""
    scheduler, _, master, slave = stack
    scheduler._master_state_listener = UDPServer(
        handler=lambda *a: None, host="127.0.0.1", port=0,
    )
    master.master_pose = scheduler._get_slave_pose()
    slave.calls.clear()
    master.calls.clear()

    scheduler._transition_to("autonomous")
    scheduler._transition_to("teleop")
    scheduler._transition_to("idle")

    assert [c for c in slave.calls if c[0] == "clear_actions"] == [
        ("clear_actions",)
    ] * 3
    assert [c for c in master.calls if c[0] == "clear_actions"] == [
        ("clear_actions",)
    ] * 3
    assert slave.sources() == ["autonomous", "teleop", "idle"]

    # the cut precedes the new mode's own commands on the master
    names = [c[0] for c in master.calls]
    assert names.index("clear_actions") < names.index("set_mode")

    scheduler._master_state_listener.shutdown()


def test_clear_actions_failure_does_not_block_the_switch(stack):
    """Telemetry and the cut are best-effort: a dead robot server must
    not leave the operator stuck in the old mode."""
    scheduler, _, master, _ = stack

    class Broken:
        def call(self, req):
            raise ConnectionError("robot server down")

        def close(self):
            pass

    real = scheduler._robot_client
    scheduler._robot_client = Broken()
    try:
        scheduler._clear_actions()
        scheduler._set_action_source("idle")
    finally:
        scheduler._robot_client = real

    assert ("clear_actions",) in master.calls  # master still cut


def test_clear_actions_discards_pending_memory_feedback(stack):
    """A takeover cuts queued actions and their unconfirmed memory update together."""

    scheduler, _, _, _ = stack

    class MemoryContext:
        def __init__(self) -> None:
            self.calls: list[str] = []

        def drop_pending(self, reason: str) -> None:
            self.calls.append(reason)

    context = MemoryContext()
    scheduler._memory_context = context
    scheduler._clear_actions()

    assert context.calls == ["takeover"]


def test_person_episode_naming(stack):
    """Collector name + checkpoint dir stamp the recording episode
    name as <person>@<model-name>@YYYY_MM_DD_hh_mm_ss."""
    scheduler, _, _, _ = stack

    actions = scheduler.control_actions()
    assert "set_person" in actions
    # sanitized: unicode kept, path/space separators become '-'
    actions["set_person"]({"person": "  张三/zs.01  "})
    assert scheduler.get_status()["person"] == "张三-zs-01"

    # model name = last two checkpoint-dir components (<run>/<step>)
    scheduler._policy_meta["policy_dir"] = "/ckpts/jx-4090-2/pour_tea/run_v3/29000"
    assert scheduler.get_status()["model_name"] == "run_v3-29000"

    sent = []
    real_client = scheduler._robot_client
    scheduler._robot_client = type("Cap", (), {
        "call": lambda self, req: sent.append(req) or {"status": "ok", "episode_dir": "d"},
    })()
    try:
        scheduler._do_start_recording()
        scheduler._person = ""  # empty → robot-side default naming
        scheduler._do_start_recording()
    finally:
        scheduler._robot_client = real_client

    assert re.fullmatch(
        r"张三-zs-01@run_v3-29000@\d{4}_\d{2}_\d{2}_\d{2}_\d{2}_\d{2}",
        sent[0]["episode_name"],
    )
    assert "episode_name" not in sent[1]


def test_model_name_without_policy_dir(stack):
    scheduler, _, _, _ = stack
    assert "policy_dir" not in scheduler._policy_meta  # fake backend
    assert scheduler.get_status()["model_name"] == "unknown-model"


def test_homing_in_autonomous_ends_idle(stack):
    """h during autonomous = task reset ending in idle ("h then a"):
    the request queues an idle switch, invalidates the in-flight
    chunk, and homing runs after the transition — the UI must never
    show autonomous over a reset robot."""
    scheduler, _, master, _ = stack
    scheduler._transition_to("autonomous")

    scheduler._homing()  # keyboard/UI request path
    assert scheduler._pending_mode == "idle"
    assert scheduler._homing_requested is True
    assert scheduler._chunk_invalidated() is True  # in-flight chunk dropped

    # run-loop top: pending transition, then the homing branch
    scheduler._pending_mode = None
    scheduler._transition_to("idle")
    scheduler._do_homing()

    assert scheduler._mode == "idle"
    assert scheduler._homing_requested is False
    assert scheduler._single_step is True  # paused; a restarts
    assert ("homing",) in master.calls


def test_do_homing_forces_idle_as_race_backstop(stack):
    """If the homing request lands after the loop-top check, the
    parent's obs-time hook still runs _do_homing — it must force the
    idle transition itself instead of homing under autonomous."""
    scheduler, _, master, _ = stack
    scheduler._transition_to("autonomous")
    master.calls.clear()

    scheduler._homing_requested = True
    scheduler._do_homing()

    assert scheduler._mode == "idle"
    assert ("set_mode", "idle") in master.calls  # idle entry happened
    assert ("homing",) in master.calls


def test_takeover_autonomous_loop_e2e(stack):
    """idle → autonomous via the pending flag; the mode machine drives
    run_iteration for debug_iterations cycles, mirroring each executed
    chunk to the master."""
    scheduler, backend, master, slave = stack

    t = threading.Thread(target=scheduler.run, daemon=True)
    t.start()
    time.sleep(0.3)
    assert scheduler._mode == "idle"
    assert not backend.received  # idle: no policy calls
    # startup declares the real starting source (the base class's
    # "autonomous" is corrected by the mode machine)
    assert slave.sources()[-1] == "idle"

    scheduler._set_pending("autonomous")
    t.join(timeout=30)
    assert not t.is_alive()

    # ran exactly debug_iterations policy cycles, phase pipeline intact
    assert len(backend.received) == 3
    assert backend.received[0].shape == (H + 1 + F, 32)
    np.testing.assert_allclose(backend.received[0][:, 28], 0.0, atol=1e-6)

    # follow: entering auto set end_pose; every executed chunk mirrored
    assert ("set_mode", "end_pose") in master.calls
    assert len(master.mirror_executes()) == 3
    # shutdown left the master in idle
    assert master.calls[-1] == ("set_mode", "idle")
    # the recorded provenance follows the run: idle → autonomous → idle
    assert slave.sources()[-3:] == ["idle", "autonomous", "idle"]


@pytest.mark.parametrize("requested_mode", ["idle", "teleop", "cancel_idle"])
@pytest.mark.parametrize("stack_name", ["stack", "memory_stack"])
def test_mode_request_during_slave_execute_discards_feedback(request, monkeypatch, requested_mode, stack_name):
    scheduler, _, master, _ = request.getfixturevalue(stack_name)
    scheduler._transition_to("autonomous")
    # Finish the first episode frame, then seed a committed recurrent target.
    assert scheduler.run_iteration() == "ok"
    scheduler._dense_memory = np.asarray([0.2, 0.3, 0.4], dtype=np.float32)
    previous_memory = scheduler._dense_memory.copy()
    previous_phase = scheduler._phase
    previous_mirrors = len(master.mirror_executes())
    call = scheduler._robot_client.call

    def request_mode_before_execute_returns(request):
        response = call(request)
        if request["cmd"] == "execute":
            assert scheduler._pending_feedback is not None
            scheduler._set_pending("idle" if requested_mode == "cancel_idle" else requested_mode)
            if requested_mode == "cancel_idle":
                scheduler._set_pending("autonomous")
        return response

    monkeypatch.setattr(scheduler._robot_client, "call", request_mode_before_execute_returns)
    assert scheduler.run_iteration() == "ok"
    np.testing.assert_array_equal(scheduler._dense_memory, previous_memory)
    assert scheduler._phase == previous_phase
    assert len(master.mirror_executes()) == previous_mirrors
    assert scheduler._pending_feedback is None
    assert scheduler._policy_reset_pending is False
