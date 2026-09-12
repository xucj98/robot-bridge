import numpy as np
import pytest

from robot_bridge.robot.controllers.x1pro.backtrack import BacktrackExecutor, BacktrackHistory


def pose(x, left=0, right=1.25):
    value = np.zeros(14, dtype=np.float32)
    value[[0, 1, 7, 8]] = [x, x * x, -x, x * x]
    value[[6, 13]] = [left, right]
    return value


def grasp_sample(ts):
    """Prepare at t=1, grasp at x=1 with a HALF-open grip, then carry."""
    x = ts / 2 if ts <= 2 else 1 if ts <= 2.25 else 1 + (ts - 2.25) / 2
    if ts <= 1:
        grip = 0
    elif ts <= 1.25:
        grip = (ts - 1) * 18
    elif ts <= 2:
        grip = 4.5
    elif ts <= 2.25:
        grip = 4.5 - (ts - 2) * 10
    else:
        grip = 2
    return pose(x, grip)


def history(**kwargs):
    h = BacktrackHistory(**kwargs)
    for i in range(401):
        h.append(i / 100, grasp_sample(i / 100))
    return h


def test_replays_arm_and_gripper_history_to_ten_policy_steps_before_grasp_preparation():
    h = history()
    plan = h.plan(policy_hz=20)
    assert len(h.interactions) == 1  # Opening and partial closing form one operation.
    assert plan.interaction_start_ts == pytest.approx(1)
    assert plan.target_ts == pytest.approx(.5)
    assert plan.target_arms == ["left"]
    assert plan.duration == pytest.approx(7)
    # Carry backwards, release at the grasp pose, retreat, undo preparation.
    for ts in [4, 3, 2.25, 2.125, 2, 1.5, 1.12, .5]:
        np.testing.assert_allclose(plan.sample((4 - ts) / .5), grasp_sample(ts), atol=1e-6)
    expected = np.stack([grasp_sample(i / 100) for i in range(400, 49, -1)])
    np.testing.assert_allclose(plan.actions, expected, atol=1e-6)
    assert np.all(plan.actions[:, 13] == 1.25)  # No forced opening of the other gripper.
    assert plan.actions[-1, 6] == 0  # Restore the pre-t=1 grip, not always 4.5.


def test_reverse_returns_a_simulated_carried_object_before_retreating():
    object_x, held = 1.0, False

    def apply(a):
        nonlocal object_x, held
        x, grip = float(a[0]), float(a[6])
        if not held and grip <= 2 and abs(x - object_x) < .005:
            held = True
        if held:
            object_x = x
            if grip >= 4:
                held = False

    h = history()
    for _, a in h.samples:
        apply(a)
    assert held and object_x > 1.5
    plan = h.plan(policy_hz=20)
    for elapsed in np.linspace(0, plan.duration, 701):
        apply(plan.sample(elapsed))
    assert not held and object_x == pytest.approx(1)
    assert plan.actions[-1, 0] == pytest.approx(.25)


@pytest.mark.parametrize("source,hz,target", [("policy", 20, .5), ("policy", 40, .75), ("control", None, .9)])
def test_lookback_uses_configured_step_source(source, hz, target):
    plan = history(pre_event_step_source=source).plan(policy_hz=hz)
    assert plan.target_ts == pytest.approx(target)
    assert plan.pre_event_steps == 10


def test_non_grid_lookback_interpolates_the_historical_boundary():
    h = history()
    plan = h.plan(policy_hz=30)
    assert plan.target_ts == pytest.approx(1 - 10 / 30)
    alpha = (plan.target_ts - .66) / .01
    np.testing.assert_allclose(plan.actions[-1], grasp_sample(.66) * (1 - alpha) + grasp_sample(.67) * alpha)


def test_initially_open_gripper_can_undo_a_partial_closing_without_preparation():
    h = BacktrackHistory()
    for i in range(201):
        ts = i / 100
        grip = 4.5 if ts <= 1 else max(2, 4.5 - (ts - 1) * 10)
        h.append(ts, pose(ts, grip))
    plan = h.plan(policy_hz=20)
    assert plan.target_ts == pytest.approx(.5)
    assert plan.actions[-1, 6] == 4.5
    assert plan.actions[0, 6] == 2


def test_small_pen_grasp_below_old_threshold_is_detected_and_fully_reversed():
    old, current = BacktrackHistory(gripper_change_threshold=.5), BacktrackHistory()
    for i in range(401):
        ts = i / 100
        a = grasp_sample(ts)
        a[6] = .25 + a[6] / 4.5 * .2  # Open by .2, close by .111 to hold a thin object.
        old.append(ts, a)
        current.append(ts, a)
    with pytest.raises(ValueError, match="no retained"):
        old.plan(policy_hz=20)
    plan = current.plan(policy_hz=20)
    assert len(current.interactions) == 1
    assert plan.interaction_start_ts == pytest.approx(1, abs=.02)
    assert plan.target_ts == pytest.approx(.5, abs=.02)
    assert plan.actions[-1, 6] == pytest.approx(.25)
    assert plan.sample((4 - 2) / .5)[6] == pytest.approx(.45)
    assert plan.sample((4 - 2.25) / .5)[6] == pytest.approx(.25 + 2 / 4.5 * .2)


@pytest.mark.parametrize("kind", ["no_history", "no_gripper_interaction", "insufficient_pre_event_history"])
def test_failed_back_explains_history_and_actual_gripper_range(kind):
    h = history(history_s=3) if kind == "insufficient_pre_event_history" else BacktrackHistory()
    if kind == "no_gripper_interaction":
        for i in range(100):
            h.append(i / 100, pose(i / 100, left=.2 + (i % 2) * .02))
    states = []
    executor = BacktrackExecutor(h, states.append)
    executor.begin("diagnose", 100, policy_hz=20)
    failed = states[-1]
    assert failed["phase"] == "failed" and failed["error_code"] == kind
    assert failed["diagnostics"]["samples"] == len(h.samples)
    assert failed["diagnostics"]["gripper_change_threshold"] == .1
    assert "threshold=0.1" in failed["error"] and "debounce_s=0.1" in failed["error"]
    if kind == "no_gripper_interaction":
        assert failed["diagnostics"]["grippers"]["left"]["range"] == pytest.approx(.02)
        assert "left=[0.200, 0.220]" in failed["error"]


def test_stable_initial_state_noise_and_unconfirmed_pulse_are_not_operations():
    h = BacktrackHistory()
    for ts, grip in [(0, 0), (.1, .05), (.2, 0), (.3, 2), (.32, 0), (.5, 0)]:
        h.append(ts, pose(ts, grip))
    assert not h.interactions
    with pytest.raises(ValueError, match="no retained"):
        h.plan(policy_hz=20)


def test_missing_preparation_or_padding_history_fails_without_clamping():
    with pytest.raises(ValueError, match="history does not cover"):
        history(history_s=3).plan(policy_hz=20)
    # The preparation opening has expired before the grasp closes; retain its
    # identity so the closing cannot silently become a different recovery point.
    h = BacktrackHistory(history_s=2)
    for i in range(501):
        ts = i / 100
        grip = 0 if ts <= 1 else min(4.5, (ts - 1) * 18) if ts <= 4 else max(2, 4.5 - (ts - 4) * 10)
        h.append(ts, pose(ts, grip))
    with pytest.raises(ValueError, match="history does not cover"):
        h.plan(policy_hz=20)


def test_only_success_truncates_cycle_and_next_back_reaches_previous_cycle():
    h = history()
    for i in range(401, 601):
        ts = i / 100
        grip = min(4.5, 2 + (ts - 4) * 10) if ts <= 5 else max(1.5, 4.5 - (ts - 5) * 12)
        h.append(ts, pose(ts, grip))
    plan = h.plan(policy_hz=20)
    assert plan.target_ts == pytest.approx(3.5)
    assert h.plan(policy_hz=20).target_ts == plan.target_ts
    h.commit(plan, 100)
    np.testing.assert_allclose(h.samples[-1][1], grasp_sample(3.5))
    earlier = h.plan(policy_hz=20)
    assert earlier.target_ts == pytest.approx(97)
    h.commit(earlier, 200)
    with pytest.raises(ValueError, match="no retained"):
        h.plan(policy_hz=20)


def test_latest_changed_arm_selects_its_entire_grasp_on_the_shared_timeline():
    h = BacktrackHistory()
    for i in range(501):
        ts = i / 100
        left = 0 if ts <= 1 else min(4.5, (ts - 1) * 18) if ts <= 4 else max(2, 4.5 - (ts - 4) * 10)
        right = 0 if ts <= 3 else min(4.5, (ts - 3) * 18)
        h.append(ts, pose(ts, left, right))
    plan = h.plan(policy_hz=20)
    assert plan.target_arms == ["left"]
    assert plan.target_ts == pytest.approx(.5)  # Not the later right opening or left closing.


def test_simultaneous_grasps_report_both_arms():
    h = BacktrackHistory()
    for i in range(401):
        a = grasp_sample(i / 100)
        a[13] = a[6]
        h.append(i / 100, a)
    assert h.plan(policy_hz=20).target_arms == ["left", "right"]


def test_executor_acknowledges_only_the_final_historical_state():
    states, sent = [], []
    worker = BacktrackExecutor(history(), states.append)
    worker.begin("op", 100, policy_hz=20)
    assert states[-1]["gripper_policy"] == "replay_history"
    for elapsed in [0, 2, 3.75, 5, 6.9]:
        worker.tick(100 + elapsed, sent.append)
        assert states[-1]["phase"] == "running"
    worker.tick(107.01, sent.append)
    assert states[-1]["back"] is True and states[-1]["completion_basis"] == "sdk_dispatch"
    np.testing.assert_allclose(sent[-1], grasp_sample(.5))
    assert not worker.tick(108, sent.append)


@pytest.mark.parametrize("failure", ["cancel", "sdk", "clock"])
def test_interruption_during_release_stops_replay_and_invalidates_history(failure):
    states, sent = [], []
    worker = BacktrackExecutor(history(), states.append)
    worker.begin("op", 100, policy_hz=20)
    worker.tick(103.75, sent.append)  # Undoing the partial closing at the grasp pose.
    if failure == "cancel":
        worker.cancel()
    elif failure == "clock":
        worker.tick(99, sent.append)
    else:
        def fail(action):
            raise RuntimeError("SDK unavailable")
        worker.tick(104, fail)
    assert states[-1]["phase"] in {"failed", "cancelled"}
    count = len(sent)
    assert not worker.tick(110, sent.append)
    assert len(sent) == count and not worker.history.samples


@pytest.mark.parametrize("kwargs", [{"speed": 0}, {"speed": 2}, {"history_s": float("inf")},
                                    {"gripper_change_threshold": 0}, {"debounce_s": -1},
                                    {"pre_event_steps": -1}, {"pre_event_steps": True},
                                    {"pre_event_step_source": "unknown"}])
def test_invalid_configuration_is_rejected(kwargs):
    with pytest.raises(ValueError):
        BacktrackHistory(**kwargs)


@pytest.mark.parametrize("hz", [None, 0, float("nan"), True, {}])
def test_invalid_policy_frequency_cannot_start_replay(hz):
    states, sent = [], []
    worker = BacktrackExecutor(history(), states.append)
    worker.begin("invalid", 100, policy_hz=hz)
    assert states[-1]["phase"] == "failed"
    assert not worker.tick(101, sent.append)
    assert sent == []
