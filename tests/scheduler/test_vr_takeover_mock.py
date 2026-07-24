"""Minimal mock test — only verifies shim + button edge detection logic,
without instantiating the scheduler (avoids network/parent init complexity)."""

import sys
import types

import numpy as np

# Mock xrobotoolkit_sdk before importing VR modules (not installed on macOS)
xrt_mock = types.ModuleType("xrobotoolkit_sdk")
xrt_mock.init = lambda: None
xrt_mock.close = lambda: None
sys.modules["xrobotoolkit_sdk"] = xrt_mock

from robot_bridge.scheduler.openpi_sm2sm_async import OpenPiSm2SmAsyncScheduler
from robot_bridge.scheduler.openpi_sm2sm_async_vr_takeover import (
    OpenPiSm2SmAsyncVrTakeoverScheduler,
    BUTTON_MODES,
    RECORD_BUTTON,
    _ARM_SIDES,
)


def make_mock_vr(buttons=None):
    buttons = buttons or {}
    return {
        "time_stamp_ns": 1_000_000,
        "a_button": buttons.get("a_button", False),
        "b_button": buttons.get("b_button", False),
        "y_button": buttons.get("y_button", False),
        "x_button": buttons.get("x_button", False),
        "left_controller_pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        "right_controller_pose": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0],
        "left_grip": 0.0,
        "right_grip": 0.0,
        "left_trigger": 0.0,
        "right_trigger": 0.0,
    }


def make_bare_scheduler():
    """Build a scheduler instance WITHOUT calling __init__ (bypass all network
    and parent init).  We only test methods that don't depend on parent state."""
    sched = OpenPiSm2SmAsyncVrTakeoverScheduler.__new__(OpenPiSm2SmAsyncVrTakeoverScheduler)
    # Manually set only the attributes the tested methods need
    sched._mode = "idle"
    sched._pending_mode = None
    sched._prev_buttons = {b: False for b in list(BUTTON_MODES) + [RECORD_BUTTON]}
    sched._active = {s: False for s in _ARM_SIDES}
    sched._ref_end_pos = {s: None for s in _ARM_SIDES}
    sched._ref_end_rot = {s: None for s in _ARM_SIDES}
    sched._ref_ctrl_pos = {s: None for s in _ARM_SIDES}
    sched._ref_ctrl_rot = {s: None for s in _ARM_SIDES}
    sched._scale = 1.0
    sched._teleop_dt = 0.02
    sched._dbg = 0
    sched._homing_active = False
    sched._robot_client = None
    sched._policy_client = None
    sched._vr = None
    sched._keyboard = None
    sched._is_recording = lambda: False
    return sched


def test_shim_resolves_to_openpi_takeover_scheduler():
    assert OpenPiSm2SmAsyncScheduler.__module__ == "robot_bridge.scheduler.openpi_takeover"
    assert OpenPiSm2SmAsyncScheduler.__name__ == "OpenPiTakeoverScheduler"
    print("ok test_shim_resolves_to_openpi_takeover_scheduler")


def test_vr_takeover_inherits_from_shim():
    assert issubclass(OpenPiSm2SmAsyncVrTakeoverScheduler, OpenPiSm2SmAsyncScheduler)
    print("ok test_vr_takeover_inherits_from_shim")


def test_button_modes_mapping():
    assert set(BUTTON_MODES.keys()) == {"a_button", "b_button", "y_button"}
    assert set(BUTTON_MODES.values()) == {"autonomous", "vr_teleop", "idle"}
    assert RECORD_BUTTON == "x_button"
    assert _ARM_SIDES == ("left", "right")
    print("ok test_button_modes_mapping")


def test_button_press_sets_pending():
    sched = make_bare_scheduler()
    sched._check_buttons(make_mock_vr({"a_button": True}))
    assert sched._pending_mode == "autonomous", f"got {sched._pending_mode}"
    print("ok test_button_press_sets_pending (a -> autonomous)")

    sched = make_bare_scheduler()
    sched._check_buttons(make_mock_vr({"b_button": True}))
    assert sched._pending_mode == "vr_teleop"
    print("ok test_button_press_sets_pending (b -> vr_teleop)")

    sched = make_bare_scheduler()
    sched._check_buttons(make_mock_vr({"y_button": True}))
    assert sched._pending_mode == "idle"
    print("ok test_button_press_sets_pending (y -> idle)")


def test_button_hold_does_not_retrigger():
    sched = make_bare_scheduler()
    vr = make_mock_vr({"a_button": True})
    sched._check_buttons(vr)
    assert sched._pending_mode == "autonomous"
    sched._pending_mode = None
    sched._check_buttons(vr)  # same True again, should NOT re-trigger
    assert sched._pending_mode is None, "hold should not re-trigger"
    print("ok test_button_hold_does_not_retrigger")


def test_button_release_then_press_retriggers():
    sched = make_bare_scheduler()
    press = make_mock_vr({"a_button": True})
    release = make_mock_vr({"a_button": False})
    sched._check_buttons(press)
    sched._pending_mode = None
    sched._check_buttons(release)
    sched._check_buttons(press)  # False -> True again, should trigger
    assert sched._pending_mode == "autonomous"
    print("ok test_button_release_then_press_retriggers")


def test_set_pending_overwrites():
    sched = make_bare_scheduler()
    sched._set_pending("autonomous")
    assert sched._pending_mode == "autonomous"
    sched._set_pending("idle")
    assert sched._pending_mode == "idle"
    print("ok test_set_pending_overwrites")


def test_deactivate_all_clears_state():
    sched = make_bare_scheduler()
    for s in _ARM_SIDES:
        sched._active[s] = True
        sched._ref_end_pos[s] = np.array([1.0, 2.0, 3.0])
        sched._ref_end_rot[s] = "x"
        sched._ref_ctrl_pos[s] = np.array([4.0, 5.0, 6.0])
        sched._ref_ctrl_rot[s] = "y"
    sched._deactivate_all()
    for s in _ARM_SIDES:
        assert not sched._active[s], f"{s} still active"
        assert sched._ref_end_pos[s] is None
        assert sched._ref_end_rot[s] is None
        assert sched._ref_ctrl_pos[s] is None
        assert sched._ref_ctrl_rot[s] is None
    print("ok test_deactivate_all_clears_state")


def test_vr_controller_world_identity():
    sched = make_bare_scheduler()
    vr = make_mock_vr()
    pos_w, rot_w = sched._vr_controller_world(vr, "left")
    np.testing.assert_allclose(pos_w, [0.0, 0.0, 0.0], atol=1e-10)
    np.testing.assert_allclose(rot_w.as_quat(), [0.0, 0.0, 0.0, 1.0], atol=1e-10)
    print("ok test_vr_controller_world_identity")


def test_vr_controller_world_both_sides_same():
    sched = make_bare_scheduler()
    vr = make_mock_vr()
    pos_l, rot_l = sched._vr_controller_world(vr, "left")
    pos_r, rot_r = sched._vr_controller_world(vr, "right")
    np.testing.assert_allclose(pos_l, pos_r)
    np.testing.assert_allclose(rot_l.as_quat(), rot_r.as_quat())
    print("ok test_vr_controller_world_both_sides_same")


def main():
    test_shim_resolves_to_openpi_takeover_scheduler()
    test_vr_takeover_inherits_from_shim()
    test_button_modes_mapping()
    test_button_press_sets_pending()
    test_button_hold_does_not_retrigger()
    test_button_release_then_press_retriggers()
    test_set_pending_overwrites()
    test_deactivate_all_clears_state()
    test_vr_controller_world_identity()
    test_vr_controller_world_both_sides_same()
    print()
    print("=" * 50)
    print(f"ALL {10} TESTS PASSED")
    print("=" * 50)


if __name__ == "__main__":
    main()
