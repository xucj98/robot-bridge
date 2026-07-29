"""Unit tests for the master exec worker loop.

The loop takes injected callables and a clock, so everything here is
deterministic: FakeClock advances only through the loop's own sleep
calls, and the stop/gate objects are driven by fake time.
"""

import numpy as np

from robot_bridge.robot.controllers.x1pro.buffers import TimestampedBuffer
from robot_bridge.robot.controllers.x1pro_master.exec_worker import exec_worker_loop

T0 = 1000.0
HZ = 100.0
DT = 1.0 / HZ


class FakeClock:
    def __init__(self, start=T0):
        self.t = start

    def time(self):
        return self.t

    def sleep(self, seconds):
        self.t += max(0.0, seconds)


class StopAt:
    """Stop 'event' that trips once fake time reaches a deadline."""

    def __init__(self, clock, deadline):
        self._clock = clock
        self._deadline = deadline

    def is_set(self):
        return self._clock.t >= self._deadline


class TimedGate:
    """Gate 'event' whose state is a function of fake time."""

    def __init__(self, clock, windows):
        self._clock = clock
        self._windows = windows

    def is_set(self):
        return any(a <= self._clock.t < b for a, b in self._windows)


class AlwaysOpen:
    def is_set(self):
        return True


def run_loop(buffer, gate, until, send, on_gate_open=None,
             get_measured=None, ramp_s=0.5):
    clock = FakeClock()
    exec_worker_loop(
        buffer=buffer,
        gate=gate if not isinstance(gate, list) else TimedGate(clock, gate),
        stop=StopAt(clock, until),
        send=send,
        on_gate_open=on_gate_open or (lambda: None),
        get_measured=get_measured or (lambda: None),
        control_hz=HZ,
        ramp_s=ramp_s,
        clock=clock,
    )
    return clock


def action(value):
    return np.full(14, float(value), dtype=np.float32)


def test_interpolates_between_entries_and_holds_after_last():
    buffer = TimestampedBuffer(100)
    # entry timestamps sit mid-tick so float accumulation in the fake
    # clock cannot flip a boundary comparison
    buffer.insert(T0 + 0.055, action(0.0))
    buffer.insert(T0 + 0.155, action(1.0))

    sent = []
    run_loop(buffer, AlwaysOpen(), T0 + 0.30,
             send=lambda l, r: sent.append((l.copy(), r.copy())))

    # Sends only while both a past and a future entry exist:
    # ticks at 1000.06 .. 1000.15 → 10 sends; earlier no data,
    # later no future data (hold, no resend).
    assert len(sent) == 10
    # first tick: alpha = (0.06-0.055)/0.1 = 0.05; last: 0.95
    np.testing.assert_allclose(sent[0][0], np.full(6, 0.05), atol=1e-4)
    np.testing.assert_allclose(sent[-1][0], np.full(6, 0.95), atol=1e-4)
    # strictly increasing interpolation
    values = [s[0][0] for s in sent]
    assert all(b > a for a, b in zip(values, values[1:]))
    # cmd_r comes from columns 7:13, same interpolation
    np.testing.assert_allclose(sent[0][1], np.full(6, 0.05), atol=1e-4)


def test_gate_blocks_sends_and_rising_edge_reinits():
    buffer = TimestampedBuffer(1000)
    for i in range(100):  # constant trajectory covering the whole run
        buffer.insert(T0 + i * DT, action(2.0))

    opened = []
    sent = []
    # gate open for two separate windows (mid-tick boundaries)
    windows = [(T0 + 0.105, T0 + 0.195), (T0 + 0.405, T0 + 0.495)]
    clock = FakeClock()
    exec_worker_loop(
        buffer=buffer,
        gate=TimedGate(clock, windows),
        stop=StopAt(clock, T0 + 0.60),
        send=lambda l, r: sent.append(clock.t),
        on_gate_open=lambda: opened.append(clock.t),
        get_measured=lambda: None,
        control_hz=HZ,
        clock=clock,
    )

    assert len(opened) == 2  # one rising edge per window
    assert all(any(a <= t < b for a, b in windows) for t in sent)


def test_on_gate_open_failure_retries_and_blocks_sends():
    buffer = TimestampedBuffer(1000)
    for i in range(100):
        buffer.insert(T0 + i * DT, action(1.0))

    attempts = []

    def flaky_gate_open():
        attempts.append(1)
        if len(attempts) <= 3:
            raise RuntimeError("SDK hiccup")

    sent = []
    # mid-tick deadline → deterministic 11 ticks (now = T0 .. T0+0.10)
    run_loop(buffer, AlwaysOpen(), T0 + 0.095,
             send=lambda l, r: sent.append(1),
             on_gate_open=flaky_gate_open)

    assert len(attempts) == 4  # 3 failures + 1 success
    # 11 ticks total; the 3 failed gate-open ticks send nothing, the
    # succeeding tick continues into sampling.
    assert len(sent) == 11 - 3


def test_entry_ramp_decays_measured_offset():
    buffer = TimestampedBuffer(1000)
    target = action(0.0)
    for i in range(100):
        buffer.insert(T0 + i * DT, target)

    measured_l = np.full(6, 1.0, dtype=np.float32)
    measured_r = np.full(6, -2.0, dtype=np.float32)

    sent = []
    run_loop(buffer, AlwaysOpen(), T0 + 0.30,
             send=lambda l, r: sent.append((l.copy(), r.copy())),
             get_measured=lambda: (measured_l, measured_r),
             ramp_s=0.1)

    # First command starts at the measured pose (full offset)...
    np.testing.assert_allclose(sent[0][0], measured_l, atol=1e-5)
    np.testing.assert_allclose(sent[0][1], measured_r, atol=1e-5)
    # ... decays monotonically ...
    l_norms = [np.linalg.norm(l) for l, _ in sent[:10]]
    assert all(b < a for a, b in zip(l_norms, l_norms[1:]))
    # ... and reaches the raw target after ramp_s (0.1s = 10 ticks).
    np.testing.assert_allclose(sent[12][0], target[:6], atol=1e-5)
    np.testing.assert_allclose(sent[12][1], target[7:13], atol=1e-5)


def test_no_ramp_when_measured_unavailable():
    buffer = TimestampedBuffer(1000)
    for i in range(100):
        buffer.insert(T0 + i * DT, action(3.0))

    sent = []
    run_loop(buffer, AlwaysOpen(), T0 + 0.05,
             send=lambda l, r: sent.append(l.copy()),
             get_measured=lambda: None)

    # Streams not warmed up: commands go straight to the target.
    np.testing.assert_allclose(sent[0], np.full(6, 3.0), atol=1e-5)


def test_send_failure_does_not_kill_loop():
    buffer = TimestampedBuffer(1000)
    for i in range(100):
        buffer.insert(T0 + i * DT, action(1.0))

    calls = []

    def bad_send(l, r):
        calls.append(1)
        raise RuntimeError("SDK send failed")

    run_loop(buffer, AlwaysOpen(), T0 + 0.10, send=bad_send)
    assert len(calls) > 1  # kept ticking despite failures
