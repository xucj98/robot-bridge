"""Exec worker loop for the master arm — tick-based execution with
interpolation, a mode gate, and an entry ramp.

Same sampling model as the slave's exec worker (tick at control_hz,
interpolate between the nearest buffer entries, hold when no future
data), with two master-specific additions:

  - **Gate**: the master switches between ROS2 modes (end_pose /
    gravity comp / idle); commands are only sent while the gate is
    set (end_pose active).  On each rising edge ``on_gate_open`` runs
    (SDK set_control_mode) and the entry ramp re-arms.
  - **Entry ramp**: the offset between the measured pose and the
    first sampled target decays to zero over ``ENTRY_RAMP_S`` so
    entering the executable state never jerks the arm (residual is
    small by design — large residuals go through an alignment
    trajectory instead, see master-follow-takeover.md §2).

Unlike the slave's exec worker (a separate process), this runs as a
thread in the controller process: the master has no image/recording
load, so GIL contention is not a concern, and the action buffer is
shared directly (no IPC queue).

The loop takes injected callables so it can be unit tested without
the SDK; the controller wires them to its SDK connection.
"""

import logging
import time

logger = logging.getLogger(__name__)

# Entry soft-start duration (fixed behaviour, not config — see
# master-follow-takeover.md §3.5).
ENTRY_RAMP_S = 0.5


def exec_worker_loop(
    buffer,
    gate,
    stop,
    send,
    on_gate_open,
    get_measured,
    control_hz: float,
    ramp_s: float = ENTRY_RAMP_S,
    clock=time,
):
    """Run the tick loop until *stop* is set.

    Args:
        buffer: TimestampedBuffer of (exec_ts, action(14,)) — filled
            by ``execute`` in the controller thread.
        gate: threading.Event — set while end_pose mode is active.
        stop: threading.Event — worker shutdown.
        send: callable ``(cmd_l(6,), cmd_r(6,)) -> None`` — send one
            end-pose command pair (gripper columns are never sent:
            the master gripper is a button, not an actuator).
        on_gate_open: callable — runs on each gate rising edge (SDK
            set_control_mode).  A failure keeps the edge pending so
            it retries next tick.
        get_measured: callable ``() -> (pose_l(6,), pose_r(6,)) | None``
            — latest measured poses for the entry ramp anchor; None
            while the state streams are still warming up.
        control_hz: tick frequency = buffer timestamp spacing.
        ramp_s: entry ramp duration.
        clock: time-like object (``time``/``sleep``) — injectable for
            deterministic tests.
    """
    dt = 1.0 / control_hz
    next_tick = clock.time()
    gate_open = False
    ramp_pending = False
    ramp = None  # (offset_l(6,), offset_r(6,), start_ts)

    while not stop.is_set():
        clock.sleep(max(0.0, next_tick - clock.time()))
        next_tick += dt
        now = clock.time()

        if not gate.is_set():
            gate_open = False
            ramp = None
            continue

        if not gate_open:
            try:
                on_gate_open()
            except Exception:
                logger.exception("Master exec: on_gate_open failed (will retry)")
                continue
            gate_open = True
            ramp_pending = True
            ramp = None

        before = buffer.last_at_or_before(now)
        after = buffer.first_strictly_after(now)
        if before is None or after is None:
            # No data yet, or no future data: hold (do not resend).
            continue

        alpha = (now - before[0]) / max(after[0] - before[0], 1e-9)
        target = before[1] * (1 - alpha) + after[1] * alpha
        cmd_l = target[:6].copy()
        cmd_r = target[7:13].copy()

        if ramp_pending:
            ramp_pending = False
            measured = get_measured()
            if measured is not None:
                ramp = (measured[0] - cmd_l, measured[1] - cmd_r, now)

        if ramp is not None:
            decay = 1.0 - (now - ramp[2]) / ramp_s
            if decay <= 0.0:
                ramp = None
            else:
                cmd_l = cmd_l + ramp[0] * decay
                cmd_r = cmd_r + ramp[1] * decay

        try:
            send(cmd_l, cmd_r)
        except Exception as e:
            logger.warning("Master exec: send failed: %s", e)
