"""Execution evidence used by memory-feedback schedulers."""

import queue
import sys
import threading
import time
import types

import numpy as np
import pytest

from robot_bridge.robot.controllers.execution_progress import ExecutionProgressTracker
from robot_bridge.robot.controllers.mock import MockRobotController
from robot_bridge.robot.controllers.x1.controller import X1Controller
from robot_bridge.robot.controllers.x1pro import exec_worker as exec_worker_mod
from robot_bridge.robot.controllers.x1pro.buffers import TimestampedBuffer
from robot_bridge.robot.controllers.x1pro.controller import X1ProController


def test_tracker_counts_only_actual_worker_handoffs_at_observation_time_base():
    tracker = ExecutionProgressTracker()
    tracker.enqueue([1.0, 2.0, 3.0])

    # Scheduling time passing is not an execution event.
    assert tracker.observe(10.0) == {"completed": 0, "queued": 3}
    assert tracker.is_pending(1.0)
    assert tracker.mark_processed(1.0, 1.5)
    assert not tracker.is_pending(1.0)
    assert tracker.mark_processed(2.0, 2.5)
    assert not tracker.mark_processed(2.0, 2.6)  # repeated interpolation tick

    assert tracker.observe(2.0) == {"completed": 1, "queued": 2}
    assert tracker.observe(3.0) == {"completed": 2, "queued": 1}

    tracker.enqueue([4.0, 5.0])
    assert tracker.drop_after(4.5) == 1
    assert tracker.mark_processed(4.0, 4.1)
    # The hand-off of position 4 confirms the executor consumed the still
    # pending prefix [3, 4]; it is not merely a fourth SDK-send count.
    assert tracker.observe(3.0) == {"completed": 2, "queued": 2}
    assert tracker.observe(5.0) == {"completed": 4, "queued": 0}


def test_tracker_snapshot_is_bound_to_each_observation_time_base():
    tracker = ExecutionProgressTracker()
    tracker.enqueue([1.0])
    assert tracker.mark_processed(1.0, 5.0)

    # A newer no-image request may see the send, but it cannot mutate the
    # result that a later image-aligned request gets for its older frame.
    assert tracker.observe(6.0) == {"completed": 1, "queued": 0}
    assert tracker.observe(4.0) == {"completed": 0, "queued": 1}


def test_tracker_clear_pending_preserves_completed_evidence():
    tracker = ExecutionProgressTracker()
    tracker.enqueue([1.0, 2.0])
    assert tracker.mark_processed(1.0, 1.0)
    assert tracker.observe(1.0) == {"completed": 1, "queued": 1}
    assert tracker.clear_pending() == 1
    assert tracker.observe(10.0) == {"completed": 1, "queued": 0}


def test_tracker_late_handoff_confirms_the_pending_trajectory_prefix():
    tracker = ExecutionProgressTracker()
    tracker.enqueue([1.0, 2.0, 3.0])

    # A delayed real-time tick skips targets 1 and 2 and hands target 3 to
    # transport. The success proves the executor advanced to position 3; it
    # must not leave the skipped prefix pending or map feedback to row 1.
    assert tracker.mark_processed(3.0, 4.0)
    assert tracker.observe(3.5) == {"completed": 0, "queued": 3}
    assert tracker.observe(4.0) == {"completed": 3, "queued": 0}
    assert not tracker.mark_processed(2.0, 4.1)


def test_tracker_partial_prefix_and_cut_do_not_create_late_progress():
    tracker = ExecutionProgressTracker()
    tracker.enqueue([1.0, 2.0, 3.0])
    assert tracker.mark_processed(2.0, 2.5)
    assert tracker.observe(3.0) == {"completed": 2, "queued": 1}

    # A takeover/reset cut removes the unconfirmed tail. A late old event
    # cannot contribute a new position after the cut.
    assert tracker.clear_pending() == 1
    assert not tracker.mark_processed(3.0, 3.5)
    assert tracker.observe(4.0) == {"completed": 2, "queued": 0}


def _bare_x1_controller() -> tuple[X1Controller, list[np.ndarray]]:
    """Use the real exec loop without bringing up ROS or hardware."""

    controller = object.__new__(X1Controller)
    controller.control_hz = 200.0
    controller._dt = 1.0 / controller.control_hz
    controller._stop = threading.Event()
    controller._action_queue = TimestampedBuffer(32)
    controller._execution_progress = ExecutionProgressTracker()
    controller._action_execution_lock = threading.Lock()
    controller._last_executed_action = None
    controller._running_mode_ok = True
    sent: list[np.ndarray] = []
    controller._publish_action = lambda action: sent.append(np.array(action, copy=True))
    return controller, sent


def _seed_x1_observation(controller: X1Controller, timestamp: float) -> None:
    """Give a bare X1 controller a stable future observation time base."""

    controller._pose_l = TimestampedBuffer(4)
    controller._pose_r = TimestampedBuffer(4)
    controller._pose_l.append(timestamp, np.zeros(7, dtype=np.float32))
    controller._pose_r.append(timestamp, np.zeros(7, dtype=np.float32))
    controller._images = {}


def _start_waiting_get_obs(controller, *, remaining: int = 0) -> tuple[threading.Thread, threading.Event, dict]:
    """Run the real single wait-condition observation call in a thread."""

    returned = threading.Event()
    result: dict = {}

    def _query() -> None:
        try:
            result["obs"] = controller.get_obs(
                slave_state_ts=[0.0],
                wait_condition={"action_queue_remaining": remaining},
            )
        except (RuntimeError, ValueError) as exc:  # surfaced by the owning test thread
            result["error"] = exc
        finally:
            returned.set()

    thread = threading.Thread(target=_query, daemon=True)
    thread.start()
    return thread, returned, result


def test_x1_exec_thread_does_not_complete_a_lone_overdue_proposal():
    controller, sent = _bare_x1_controller()
    scheduled = time.time() - 1.0
    controller._action_queue.insert(scheduled, np.zeros(14, dtype=np.float32))

    thread = threading.Thread(target=controller._exec_loop, daemon=True)
    thread.start()
    time.sleep(0.04)
    controller._stop.set()
    thread.join(timeout=1.0)

    assert not thread.is_alive()
    assert sent == []  # retained/unregistered anchors are hold poses
    assert controller._execution_progress.observe(time.time()) == {"completed": 0, "queued": 0}


@pytest.mark.parametrize(
    ("command_count", "label"),
    [(1, "single_row"), (6, "three_rows_factor_two")],
)
def test_x1_exec_thread_handoffs_the_final_accepted_command(command_count, label):
    """Accepted chunks report every real hand-off, including their endpoint."""

    del label  # keeps the parameterized test id descriptive
    controller, sent = _bare_x1_controller()
    actions = np.arange(command_count * 14, dtype=np.float32).reshape(command_count, 14)
    controller.execute({"arms": actions})

    thread = threading.Thread(target=controller._exec_loop, daemon=True)
    thread.start()
    try:
        _wait_for(
            lambda: controller._execution_progress.observe(time.time())["completed"] == command_count
        )
    finally:
        controller._stop.set()
        thread.join(timeout=1.0)

    assert not thread.is_alive()
    assert controller._execution_progress.observe(time.time()) == {
        "completed": command_count,
        "queued": 0,
    }
    # The final endpoint is sent exactly as the accepted controller command,
    # rather than being inferred from its scheduled timestamp.
    np.testing.assert_array_equal(sent[-1], actions[-1])


def test_x1_zero_wait_returns_only_after_handoff_matches_observation_time_base():
    """A synchronous get_obs must not mistake an expired timestamp for a send."""

    controller, sent = _bare_x1_controller()
    _seed_x1_observation(controller, time.time() + 1.0)
    entered = threading.Event()
    release = threading.Event()

    def delayed_publish(action):
        entered.set()
        assert release.wait(timeout=1.0)
        sent.append(np.array(action, copy=True))

    controller._publish_action = delayed_publish
    controller.execute({"arms": np.zeros((1, 14), dtype=np.float32)})
    exec_thread = threading.Thread(target=controller._exec_loop, daemon=True)
    exec_thread.start()
    obs_thread, returned, result = _start_waiting_get_obs(controller)
    try:
        assert entered.wait(timeout=1.0)
        time.sleep(0.03)
        assert not returned.is_set()

        release.set()
        assert returned.wait(timeout=1.0)
    finally:
        release.set()
        controller._stop.set()
        exec_thread.join(timeout=1.0)
        obs_thread.join(timeout=1.0)

    assert not exec_thread.is_alive()
    assert not obs_thread.is_alive()
    assert "error" not in result
    assert result["obs"]["execution_progress"] == {"completed": 1, "queued": 0}
    assert len(sent) == 1


def test_x1_nonzero_wait_does_not_block_on_a_pending_sdk_handoff():
    """Pipeline observations keep their time-queue path while SDK send is in flight."""

    controller, sent = _bare_x1_controller()
    _seed_x1_observation(controller, time.time() + 1.0)
    entered = threading.Event()
    release = threading.Event()

    def delayed_publish(action):
        entered.set()
        assert release.wait(timeout=5.0)
        sent.append(np.array(action, copy=True))

    controller._publish_action = delayed_publish
    controller.execute({"arms": np.zeros((1, 14), dtype=np.float32)})
    exec_thread = threading.Thread(target=controller._exec_loop, daemon=True)
    exec_thread.start()
    assert entered.wait(timeout=1.0)
    obs_thread, returned, result = _start_waiting_get_obs(controller, remaining=1)
    try:
        assert returned.wait(timeout=0.5)
        assert not release.is_set()
        assert sent == []
    finally:
        release.set()
        controller._stop.set()
        exec_thread.join(timeout=1.0)
        obs_thread.join(timeout=1.0)

    assert not exec_thread.is_alive()
    assert not obs_thread.is_alive()
    assert "error" not in result
    assert result["obs"]["execution_progress"] == {"completed": 0, "queued": 1}


def test_x1_late_tick_handoff_consumes_the_trajectory_prefix():
    """A late tick sends only target 3 but reports positions 1..3 consumed."""

    controller, sent = _bare_x1_controller()
    actions = np.repeat(np.arange(1, 4, dtype=np.float32)[:, None], 14, axis=1)
    controller.execute({"arms": actions})
    # Do not start the loop until all three endpoints are overdue. The real
    # interpolation loop must jump to the latest target rather than replaying
    # expired commands.
    time.sleep(0.04)
    thread = threading.Thread(target=controller._exec_loop, daemon=True)
    thread.start()
    try:
        _wait_for(lambda: controller._execution_progress.observe(time.time())["completed"] == 3)
    finally:
        controller._stop.set()
        thread.join(timeout=1.0)

    assert not thread.is_alive()
    assert len(sent) == 1
    np.testing.assert_array_equal(sent[0], actions[-1])
    assert controller._execution_progress.observe(time.time()) == {"completed": 3, "queued": 0}


def test_x1_clear_actions_keeps_only_the_real_execution_anchor():
    controller, _ = _bare_x1_controller()
    controller._last_executed_action = np.zeros(14, dtype=np.float32)
    overdue = time.time() - 1.0
    controller._action_queue.insert(overdue, np.full(14, 100.0, dtype=np.float32))
    controller._execution_progress.enqueue([overdue])

    assert controller.clear_actions() == 1
    _, anchor = controller._action_queue.latest()
    np.testing.assert_array_equal(anchor, np.zeros(14, dtype=np.float32))
    assert controller._execution_progress.observe(time.time()) == {"completed": 0, "queued": 0}


def test_x1pro_parent_ignores_an_inflight_pre_cut_worker_event():
    controller = object.__new__(X1ProController)
    controller._action_execution_lock = threading.Lock()
    controller._execution_epoch = 0
    controller._last_executed_action = np.zeros(14, dtype=np.float32)
    controller._action_queue = TimestampedBuffer(32)
    controller._execution_progress = ExecutionProgressTracker()
    controller._action_exec_queue = queue.Queue()
    controller._execution_event_queue = queue.Queue()
    overdue = time.time() - 1.0
    controller._action_queue.insert(overdue, np.full(14, 100.0, dtype=np.float32))
    controller._execution_progress.enqueue([overdue])

    assert controller.clear_actions() == 1
    _, marker, epoch = controller._action_exec_queue.get_nowait()
    assert marker is None and epoch == 1
    # An SDK hand-off already in flight when the cut was issued may report
    # late.  Its old epoch cannot revive either feedback or the old anchor.
    controller._execution_event_queue.put(
        (overdue, time.time(), np.full(14, 100.0, dtype=np.float32), 0)
    )
    with controller._action_execution_lock:
        controller._drain_execution_events_locked()
    np.testing.assert_array_equal(controller._last_executed_action, np.zeros(14, dtype=np.float32))
    assert controller._execution_progress.observe(time.time()) == {"completed": 0, "queued": 0}


def _install_fake_x1pro_sdk(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the actual worker loop run in a test thread without the SDK."""

    class Parameter:
        def __init__(self, **kwargs):
            self.kwargs = kwargs

    class Sink:
        def set_work_mode(self, _value):
            pass

        def set_manipulator_control_mode(self, _value):
            pass

    robot = types.SimpleNamespace(
        system=Sink(),
        robot_control=Sink(),
        get_robot_model=lambda: "fake",
    )
    x2robot = types.ModuleType("x2robot")
    x2robot.connect = lambda _url: robot
    sdk = types.ModuleType("x2robot.sdk")
    sdk.RobotModeParam = Parameter
    sdk.RobotWorkMode = types.SimpleNamespace(SDK="sdk")
    sdk.ManipulatorControlMode = types.SimpleNamespace(MANIPULATOR_END_POSE="end_pose")
    sdk.ManipulatorControlModeParam = Parameter
    monkeypatch.setitem(sys.modules, "x2robot", x2robot)
    monkeypatch.setitem(sys.modules, "x2robot.sdk", sdk)
    monkeypatch.setattr(exec_worker_mod, "_setup_logging", lambda: None)


def _start_fake_x1pro_worker(monkeypatch: pytest.MonkeyPatch):
    _install_fake_x1pro_sdk(monkeypatch)
    actions: list[np.ndarray] = []
    monkeypatch.setattr(
        exec_worker_mod,
        "_do_execute",
        lambda _robot, action: actions.append(np.array(action, copy=True)),
    )
    action_queue: queue.Queue = queue.Queue()
    event_queue: queue.Queue = queue.Queue()
    stop = threading.Event()
    ready = threading.Event()
    thread = threading.Thread(
        target=exec_worker_mod.exec_worker_main,
        args=("fake://robot", action_queue, stop, ready, 200.0, event_queue),
        daemon=True,
    )
    thread.start()
    assert ready.wait(timeout=1.0)
    return action_queue, event_queue, stop, thread, actions


def _bare_x1pro_controller() -> X1ProController:
    """Use real X1Pro controller methods with in-process fake worker queues."""

    controller = object.__new__(X1ProController)
    controller.control_hz = 200.0
    controller._dt = 1.0 / controller.control_hz
    controller._stop_event = threading.Event()
    controller._action_queue = TimestampedBuffer(32)
    controller._execution_progress = ExecutionProgressTracker()
    controller._action_execution_lock = threading.Lock()
    controller._execution_epoch = 0
    controller._last_executed_action = None
    controller._action_exec_queue = queue.Queue()
    controller._execution_event_queue = queue.Queue()
    return controller


def _seed_x1pro_observation(controller: X1ProController, timestamp: float) -> None:
    """Give a bare X1Pro controller a stable future observation time base."""

    for name, value in (
        ("_pose_l", np.zeros(6, dtype=np.float32)),
        ("_pose_r", np.zeros(6, dtype=np.float32)),
        ("_gripper_l", 0.0),
        ("_gripper_r", 0.0),
    ):
        buffer = TimestampedBuffer(4)
        buffer.append(timestamp, value)
        setattr(controller, name, buffer)


def _start_controller_x1pro_worker(controller: X1ProController) -> tuple[threading.Event, threading.Thread]:
    ready = threading.Event()
    thread = threading.Thread(
        target=exec_worker_mod.exec_worker_main,
        args=(
            "fake://robot",
            controller._action_exec_queue,
            controller._stop_event,
            ready,
            controller.control_hz,
            controller._execution_event_queue,
        ),
        daemon=True,
    )
    thread.start()
    assert ready.wait(timeout=1.0)
    return ready, thread


def _wait_for(predicate, timeout: float = 1.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.005)
    assert predicate()


def _drain_events(event_queue: queue.Queue, events: list[tuple]) -> None:
    while True:
        try:
            events.append(event_queue.get_nowait())
        except queue.Empty:
            return


def test_x1pro_zero_wait_returns_only_after_worker_handoff_matches_observation_time_base(monkeypatch):
    """The parent drains worker evidence before completing a synchronous obs."""

    _install_fake_x1pro_sdk(monkeypatch)
    controller = _bare_x1pro_controller()
    _seed_x1pro_observation(controller, time.time() + 1.0)
    entered = threading.Event()
    release = threading.Event()
    sent: list[np.ndarray] = []

    def delayed_execute(_robot, action):
        entered.set()
        assert release.wait(timeout=1.0)
        sent.append(np.array(action, copy=True))

    monkeypatch.setattr(exec_worker_mod, "_do_execute", delayed_execute)
    _, worker = _start_controller_x1pro_worker(controller)
    controller.execute({"arms": np.zeros((1, 14), dtype=np.float32)})
    obs_thread, returned, result = _start_waiting_get_obs(controller)
    try:
        assert entered.wait(timeout=1.0)
        time.sleep(0.03)
        assert not returned.is_set()

        release.set()
        assert returned.wait(timeout=1.0)
    finally:
        release.set()
        controller._stop_event.set()
        worker.join(timeout=1.0)
        obs_thread.join(timeout=1.0)

    assert not worker.is_alive()
    assert not obs_thread.is_alive()
    assert "error" not in result
    assert result["obs"]["execution_progress"] == {"completed": 1, "queued": 0}
    assert len(sent) == 1


def test_x1pro_late_worker_tick_consumes_the_trajectory_prefix(monkeypatch):
    """The real worker may skip expired endpoints without leaving them pending."""

    _install_fake_x1pro_sdk(monkeypatch)
    controller = _bare_x1pro_controller()
    sent: list[np.ndarray] = []
    monkeypatch.setattr(
        exec_worker_mod,
        "_do_execute",
        lambda _robot, action: sent.append(np.array(action, copy=True)),
    )
    actions = np.repeat(np.arange(1, 4, dtype=np.float32)[:, None], 14, axis=1)
    controller.execute({"arms": actions})
    time.sleep(0.04)
    _, worker = _start_controller_x1pro_worker(controller)

    def prefix_handed_off() -> bool:
        with controller._action_execution_lock:
            controller._drain_execution_events_locked()
            return controller._execution_progress.observe(time.time())["completed"] == 3

    try:
        _wait_for(prefix_handed_off)
    finally:
        controller._stop_event.set()
        worker.join(timeout=1.0)

    assert not worker.is_alive()
    assert len(sent) == 1
    np.testing.assert_array_equal(sent[0], actions[-1])
    assert controller._execution_progress.observe(time.time()) == {"completed": 3, "queued": 0}


def test_x1pro_worker_does_not_complete_a_lone_overdue_proposal(monkeypatch):
    action_queue, event_queue, stop, thread, actions = _start_fake_x1pro_worker(monkeypatch)
    scheduled = time.time() - 1.0
    action_queue.put((scheduled, np.zeros(14, dtype=np.float32), 0))
    try:
        time.sleep(0.04)
        assert actions == []
        assert event_queue.empty()
    finally:
        stop.set()
        thread.join(timeout=1.0)
    assert not thread.is_alive()


@pytest.mark.parametrize(
    ("command_count", "label"),
    [(1, "single_row"), (6, "three_rows_factor_two")],
)
def test_x1pro_worker_handoffs_the_final_accepted_command(monkeypatch, command_count, label):
    """The actual worker emits evidence for the last accepted endpoint once."""

    del label
    action_queue, event_queue, stop, thread, sent = _start_fake_x1pro_worker(monkeypatch)
    # Keep the normal-tick case comfortably wider than the worker tick. The
    # separate late-tick test below intentionally exercises skipped endpoints.
    start = time.time() + 0.05
    actions = np.arange(command_count * 14, dtype=np.float32).reshape(command_count, 14)
    timestamps = [start + (index + 1) * 0.03 for index in range(command_count)]
    for timestamp, action in zip(timestamps, actions, strict=True):
        action_queue.put((timestamp, action, 7, True))

    events: list[tuple] = []

    def all_commands_handed_off() -> bool:
        _drain_events(event_queue, events)
        return {event[0] for event in events} == set(timestamps)

    try:
        _wait_for(all_commands_handed_off)
    finally:
        stop.set()
        thread.join(timeout=1.0)

    assert not thread.is_alive()
    tracker = ExecutionProgressTracker()
    tracker.enqueue(timestamps)
    for timestamp, handoff_time, _action, _epoch in events:
        tracker.mark_processed(timestamp, handoff_time)
    assert tracker.observe(time.time()) == {"completed": command_count, "queued": 0}
    assert sum(event[0] == timestamps[-1] for event in events) == 1
    np.testing.assert_array_equal(sent[-1], actions[-1])


def test_x1pro_worker_cut_removes_an_overdue_unprocessed_anchor(monkeypatch):
    action_queue, _, stop, thread, actions = _start_fake_x1pro_worker(monkeypatch)
    now = time.time()
    action_queue.put((now - 0.02, np.zeros(14, dtype=np.float32), 0))
    action_queue.put((now + 0.20, np.zeros(14, dtype=np.float32), 0))
    try:
        _wait_for(lambda: bool(actions))  # establishes a real zero anchor
        before_cut = len(actions)
        cut = time.time()
        action_queue.put((cut - 0.01, np.full(14, 100.0, dtype=np.float32), 0))
        action_queue.put((cut, None, 1))
        action_queue.put((cut + 0.10, np.full(14, 3.0, dtype=np.float32), 1))
        _wait_for(lambda: time.time() >= cut + 0.12)
        # The post-cut interval starts at the last action actually sent (0),
        # never the overdue 100-valued proposal that had not reached the
        # worker before the FIFO cut marker.
        assert len(actions) > before_cut
        assert max(float(np.max(action)) for action in actions[before_cut:]) <= 3.1
    finally:
        stop.set()
        thread.join(timeout=1.0)
    assert not thread.is_alive()


def test_mock_exposes_completed_policy_rows():
    controller = MockRobotController({
        "action": {"arms": {"__type__": "np.ndarray", "shape": [None, 14], "dtype": "float32"}},
    })

    assert controller.get_metadata()["capabilities"]["execution_progress"]["unit"] == "policy_rows"
    assert controller.get_obs()["execution_progress"] == {"completed": 0, "queued": 0}

    controller.execute({"arms": np.zeros((3, 14), dtype=np.float32)})

    assert controller.get_obs()["execution_progress"] == {"completed": 3, "queued": 0}
