#!/usr/bin/env python
"""Unit tests for DelayEstimator.

Tests:
  1. EMA convergence with constant delay
  2. Jitter suppression (200ms spike barely moves smoothed)
  3. First-sample behaviour
  4. Monotonic exec_ts (no negative drift)

Run with pytest:

    .venv/bin/pytest tests/robot/controllers/x1pro/test_delay_estimator.py -v

Or directly:

    .venv/bin/python tests/robot/controllers/x1pro/test_delay_estimator.py
"""

import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, PROJECT_ROOT)

from robot_bridge.robot.controllers.x1pro.delay_estimator import DelayEstimator


def test_first_sample():
    """First sample: smoothed == apparent_delay."""
    de = DelayEstimator(buffer_delay=0.05, alpha=0.9999)
    master_ts = 100.0
    slave_recv_ts = 100.101  # 101ms apparent delay
    exec_ts = de.convert(master_ts, slave_recv_ts)
    # smoothed = 0.101, exec_ts = 100.0 + 0.101 + 0.05 = 100.151
    assert abs(exec_ts - 100.151) < 1e-9
    assert abs(de.smoothed_delay - 0.101) < 1e-9


def test_constant_delay_convergence():
    """Feed 1000 frames of constant 101ms delay, check convergence."""
    de = DelayEstimator(buffer_delay=0.05, alpha=0.9999)
    master_ts = 0.0
    for i in range(1000):
        master_ts = i * 0.01  # 10ms intervals
        slave_recv_ts = master_ts + 0.101  # constant 101ms delay
        exec_ts = de.convert(master_ts, slave_recv_ts)

    # After 1000 frames, smoothed should be very close to 0.101
    assert abs(de.smoothed_delay - 0.101) < 0.001, \
        f"smoothed={de.smoothed_delay}, expected ~0.101"
    # exec_ts = master_ts + 0.101 + 0.05 = master_ts + 0.151
    assert abs(exec_ts - (master_ts + 0.151)) < 0.001


def test_jitter_suppression():
    """A 200ms jitter spike should barely move the smoothed value."""
    de = DelayEstimator(buffer_delay=0.05, alpha=0.9999)

    # Warm up with 500 frames of constant delay
    master_ts = 0.0
    for i in range(500):
        master_ts = i * 0.01
        slave_recv_ts = master_ts + 0.101
        de.convert(master_ts, slave_recv_ts)

    smoothed_before = de.smoothed_delay

    # Inject a 200ms jitter spike
    master_ts += 0.01
    slave_recv_ts = master_ts + 0.101 + 0.2  # 200ms extra delay
    de.convert(master_ts, slave_recv_ts)

    smoothed_after = de.smoothed_delay
    drift = smoothed_after - smoothed_before

    # With alpha=0.9999, the new sample weight is ~0.0001
    # 200ms * 0.0001 = 0.02ms expected drift
    assert abs(drift) < 0.001, \
        f"jitter drift={drift*1000:.3f}ms, expected < 1ms"


def test_exec_ts_monotonic():
    """exec_ts should be monotonically increasing with monotonically increasing master_ts."""
    de = DelayEstimator(buffer_delay=0.05, alpha=0.9999)
    prev_exec_ts = -1.0
    for i in range(100):
        master_ts = i * 0.01
        slave_recv_ts = master_ts + 0.101
        exec_ts = de.convert(master_ts, slave_recv_ts)
        assert exec_ts > prev_exec_ts, \
            f"exec_ts not monotonic at i={i}: {exec_ts} <= {prev_exec_ts}"
        prev_exec_ts = exec_ts


def test_clock_offset_tracking():
    """Estimator should handle a constant clock offset between master and slave."""
    de = DelayEstimator(buffer_delay=0.05, alpha=0.9999)
    clock_offset = 50.0  # slave clock is 50s ahead of master

    master_ts = 0.0
    for i in range(1000):
        master_ts = i * 0.01
        slave_recv_ts = master_ts + clock_offset + 0.001  # 1ms network + 50s offset
        de.convert(master_ts, slave_recv_ts)

    # smoothed should converge to ~50.001
    assert abs(de.smoothed_delay - 50.001) < 0.01, \
        f"smoothed={de.smoothed_delay}, expected ~50.001"


def test_variable_network_delay():
    """Small network jitter should be absorbed by the EMA."""
    import random
    random.seed(42)
    de = DelayEstimator(buffer_delay=0.05, alpha=0.9999)

    base_delay = 0.101
    master_ts = 0.0
    exec_ts_list = []

    for i in range(2000):
        master_ts = i * 0.01
        jitter = random.gauss(0, 0.002)  # 2ms std jitter
        slave_recv_ts = master_ts + base_delay + jitter
        exec_ts = de.convert(master_ts, slave_recv_ts)
        exec_ts_list.append(exec_ts - master_ts)  # delay portion

    # After convergence, exec_ts - master_ts should be close to base_delay + buffer_delay
    tail = exec_ts_list[-100:]
    avg = sum(tail) / len(tail)
    expected = base_delay + 0.05  # 0.151
    assert abs(avg - expected) < 0.01, \
        f"avg exec delay={avg:.4f}, expected ~{expected:.4f}"


def main():
    print("=== DelayEstimator tests ===")
    tests = [
        ("test_first_sample", test_first_sample),
        ("test_constant_delay_convergence", test_constant_delay_convergence),
        ("test_jitter_suppression", test_jitter_suppression),
        ("test_exec_ts_monotonic", test_exec_ts_monotonic),
        ("test_clock_offset_tracking", test_clock_offset_tracking),
        ("test_variable_network_delay", test_variable_network_delay),
    ]
    for name, fn in tests:
        fn()
        print(f"  {name}: PASS")
    print("\nAll tests passed!")


if __name__ == "__main__":
    main()
