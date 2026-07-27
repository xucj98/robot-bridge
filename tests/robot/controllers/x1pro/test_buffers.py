#!/usr/bin/env python
"""Unit tests for TimestampedBuffer.

Tests correctness of TimestampedBuffer via:
  1. Hand-written edge case tests (empty, boundaries, overflow, ...)
  2. Differential testing against a reference implementation

The reference implementation (_ReferenceTimestampedBuffer) is the
original deque-based version with full-copy-on-every-query.  It is
obviously correct (if slow) and serves as an oracle.

Run with pytest:

    .venv/bin/pytest tests/robot/controllers/x1pro/test_buffers.py -v

Or directly:

    .venv/bin/python tests/robot/controllers/x1pro/test_buffers.py

When the internal storage of TimestampedBuffer is changed (e.g. deque
-> list, ring buffer, etc.), the differential test ensures the new
implementation produces identical results to the reference.
"""

import bisect
import os
import random
import sys
import threading
import time
from collections import deque
from typing import Any, Optional, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))))
sys.path.insert(0, PROJECT_ROOT)

from robot_bridge.robot.controllers.x1pro.buffers import TimestampedBuffer


# ---------------------------------------------------------------------------
# Reference implementation (oracle)
# ---------------------------------------------------------------------------

class _ReferenceTimestampedBuffer:
    """Original deque-based implementation — differential test oracle.

    Identical behaviour to the first version of TimestampedBuffer.
    Uses deque(maxlen=...) for automatic eviction and list(deque) copy
    on every query.  Simple, obviously correct, deliberately slow.
    """

    def __init__(self, maxlen: int):
        self._timestamps: deque = deque(maxlen=maxlen)
        self._data: deque = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def append(self, ts: float, data: Any):
        with self._lock:
            self._timestamps.append(ts)
            self._data.append(data)

    def latest_ts(self) -> Optional[float]:
        with self._lock:
            if not self._timestamps:
                return None
            return self._timestamps[-1]

    def latest(self) -> Optional[Tuple[float, Any]]:
        with self._lock:
            if not self._timestamps:
                return None
            return self._timestamps[-1], self._data[-1]

    def lookup_nearest(self, ts: float) -> Tuple[float, Any]:
        with self._lock:
            if not self._timestamps:
                raise ValueError("buffer is empty")
            ts_list = list(self._timestamps)
            data_list = list(self._data)

        idx = bisect.bisect_left(ts_list, ts)
        if idx == 0:
            return ts_list[0], data_list[0]
        if idx == len(ts_list):
            return ts_list[-1], data_list[-1]
        before = ts_list[idx - 1]
        after = ts_list[idx]
        if abs(ts - before) <= abs(ts - after):
            return before, data_list[idx - 1]
        else:
            return after, data_list[idx]

    def first_after(self, ts: float) -> Optional[Tuple[float, Any]]:
        with self._lock:
            if not self._timestamps:
                return None
            ts_list = list(self._timestamps)
            data_list = list(self._data)

        idx = bisect.bisect_right(ts_list, ts)
        if idx < len(ts_list):
            return ts_list[idx], data_list[idx]
        return None

    def count_after(self, ts: float) -> int:
        with self._lock:
            if not self._timestamps:
                return 0
            ts_list = list(self._timestamps)

        return len(ts_list) - bisect.bisect_right(ts_list, ts)


# ---------------------------------------------------------------------------
# Edge case tests
# ---------------------------------------------------------------------------

def test_empty_buffer():
    buf = TimestampedBuffer(maxlen=10)
    assert buf.latest_ts() is None
    assert buf.latest() is None
    assert buf.first_after(0.0) is None
    assert buf.count_after(0.0) == 0
    try:
        buf.lookup_nearest(0.0)
        assert False, "should raise ValueError on empty buffer"
    except ValueError:
        pass


def test_clear():
    buf = TimestampedBuffer(maxlen=10)
    buf.append(1.0, "a")
    buf.append(2.0, "b")
    buf.clear()

    # identical to a fresh buffer: empty queries + ValueError on lookup
    assert buf.latest_ts() is None
    assert buf.latest() is None
    assert buf.count_after(0.0) == 0
    try:
        buf.lookup_nearest(1.0)
        assert False, "should raise ValueError after clear"
    except ValueError:
        pass

    # usable again after clear
    buf.append(3.0, "c")
    assert buf.latest() == (3.0, "c")


def test_drop_after_keeps_the_past():
    """clear_actions semantics: the future goes, the executed history
    and the interpolation anchor stay."""
    buf = TimestampedBuffer(maxlen=10)
    for i in range(6):
        buf.insert(float(i), i)

    assert buf.drop_after(2.5) == 3          # 3.0, 4.0, 5.0 dropped
    assert buf.latest() == (2.0, 2)
    assert buf.count_after(2.5) == 0
    assert buf.last_at_or_before(2.5) == (2.0, 2)   # anchor kept
    assert buf.lookup_nearest(0.0) == (0.0, 0)      # history kept

    # boundary is inclusive of ts itself, and the call is idempotent
    assert buf.drop_after(2.0) == 0
    assert buf.drop_after(2.5) == 0

    # usable again: new actions land after the surviving past
    buf.insert(3.0, "new")
    assert buf.first_after(2.5) == (3.0, "new")


def test_drop_after_empty_and_all():
    buf = TimestampedBuffer(maxlen=10)
    assert buf.drop_after(1.0) == 0

    buf.insert(1.0, "a")
    buf.insert(2.0, "b")
    assert buf.drop_after(0.0) == 2
    assert buf.latest() is None


def test_drop_after_duplicate_ts():
    buf = TimestampedBuffer(maxlen=10)
    buf.insert(1.0, "a")
    buf.insert(1.0, "b")
    buf.insert(2.0, "c")

    assert buf.drop_after(1.0) == 1  # both ts=1.0 entries survive
    assert buf.latest() == (1.0, "b")


def test_single_element():
    buf = TimestampedBuffer(maxlen=10)
    buf.append(1.0, "a")

    assert buf.latest_ts() == 1.0
    assert buf.latest() == (1.0, "a")

    # exact match
    assert buf.lookup_nearest(1.0) == (1.0, "a")
    assert buf.first_after(1.0) is None
    assert buf.count_after(1.0) == 0

    # before range
    assert buf.lookup_nearest(0.5) == (1.0, "a")
    assert buf.first_after(0.5) == (1.0, "a")
    assert buf.count_after(0.5) == 1

    # after range
    assert buf.lookup_nearest(1.5) == (1.0, "a")
    assert buf.first_after(1.5) is None
    assert buf.count_after(1.5) == 0


def test_exact_match():
    buf = TimestampedBuffer(maxlen=10)
    for i in range(5):
        buf.append(float(i), i)

    assert buf.lookup_nearest(2.0) == (2.0, 2)
    assert buf.first_after(2.0) == (3.0, 3)
    assert buf.count_after(2.0) == 2  # 3.0, 4.0


def test_equidistant():
    buf = TimestampedBuffer(maxlen=10)
    for i in range(5):
        buf.append(float(i), i)

    # ts exactly between two entries — should return the earlier (<=)
    assert buf.lookup_nearest(2.5) == (2.0, 2)
    assert buf.lookup_nearest(3.5) == (3.0, 3)


def test_boundaries():
    buf = TimestampedBuffer(maxlen=10)
    for i in range(5):
        buf.append(float(i), i)

    # before range — clamp to first
    assert buf.lookup_nearest(-1.0) == (0.0, 0)
    assert buf.first_after(-1.0) == (0.0, 0)
    assert buf.count_after(-1.0) == 5

    # after range — clamp to last
    assert buf.lookup_nearest(10.0) == (4.0, 4)
    assert buf.first_after(10.0) is None
    assert buf.count_after(10.0) == 0


def test_duplicate_timestamps():
    buf = TimestampedBuffer(maxlen=10)
    buf.append(1.0, "a")
    buf.append(1.0, "b")

    assert buf.latest() == (1.0, "b")
    # bisect_left → idx 0 → first entry
    assert buf.lookup_nearest(1.0) == (1.0, "a")
    # bisect_right → idx 2 → None (no entry with ts > 1.0)
    assert buf.first_after(1.0) is None
    assert buf.count_after(1.0) == 0


def test_overflow():
    maxlen = 5
    buf = TimestampedBuffer(maxlen=maxlen)
    for i in range(maxlen + 3):
        buf.append(float(i), i)

    assert buf.latest() == (float(maxlen + 2), maxlen + 2)
    # elements 0, 1, 2 should be gone; first remaining is 3
    assert buf.lookup_nearest(-1.0) == (3.0, 3)
    assert buf.count_after(-1.0) == maxlen


def test_multiple_overflows():
    maxlen = 5
    buf = TimestampedBuffer(maxlen=maxlen)
    for i in range(maxlen * 5):
        buf.append(float(i), i)

    assert buf.latest() == (float(maxlen * 5 - 1), maxlen * 5 - 1)
    first_remaining = maxlen * 5 - maxlen
    assert buf.lookup_nearest(-1.0) == (float(first_remaining), first_remaining)
    assert buf.count_after(-1.0) == maxlen


def test_maxlen_one():
    buf = TimestampedBuffer(maxlen=1)
    buf.append(1.0, "a")
    buf.append(2.0, "b")

    assert buf.latest() == (2.0, "b")
    assert buf.lookup_nearest(1.0) == (2.0, "b")
    assert buf.count_after(1.5) == 1


def test_overflow_evicts_old_entries():
    """Eviction must happen in append — no external trim needed."""
    maxlen = 5
    buf = TimestampedBuffer(maxlen=maxlen)
    for i in range(maxlen + 3):
        buf.append(float(i), i)

    # Entry 0 should be evicted, not found by any query
    assert buf.lookup_nearest(0.0) == (3.0, 3)  # clamps to first remaining
    assert buf.first_after(0.0) == (3.0, 3)
    assert buf.count_after(0.0) == maxlen


# ---------------------------------------------------------------------------
# insert (sorted, for out-of-order UDP packets)
# ---------------------------------------------------------------------------

def test_insert_maintains_sorted_order():
    """insert should place items at the correct sorted position."""
    buf = TimestampedBuffer(maxlen=100)
    buf.insert(3.0, "c")
    buf.insert(1.0, "a")
    buf.insert(2.0, "b")

    assert buf.latest() == (3.0, "c")
    assert buf.lookup_nearest(1.5) == (1.0, "a")
    assert buf.lookup_nearest(2.5) == (2.0, "b")


def test_insert_out_of_order_queries():
    """Queries on out-of-order inserted data should return correct results."""
    buf = TimestampedBuffer(maxlen=100)
    buf.insert(1.0, "a")
    buf.insert(3.0, "c")
    buf.insert(2.0, "b")  # out of order

    assert buf.last_at_or_before(2.5) == (2.0, "b")
    assert buf.last_at_or_before(1.5) == (1.0, "a")
    assert buf.last_at_or_before(0.5) is None
    assert buf.last_at_or_before(3.0) == (3.0, "c")

    assert buf.first_strictly_after(2.0) == (3.0, "c")
    assert buf.first_strictly_after(1.0) == (2.0, "b")
    assert buf.first_strictly_after(3.0) is None


def test_last_at_or_before_empty():
    buf = TimestampedBuffer(maxlen=10)
    assert buf.last_at_or_before(0.0) is None


def test_last_at_or_before_single():
    buf = TimestampedBuffer(maxlen=10)
    buf.insert(1.0, "a")
    assert buf.last_at_or_before(1.0) == (1.0, "a")
    assert buf.last_at_or_before(0.5) is None
    assert buf.last_at_or_before(1.5) == (1.0, "a")


def test_last_at_or_before_duplicate_ts():
    buf = TimestampedBuffer(maxlen=10)
    buf.insert(1.0, "a")
    buf.insert(1.0, "b")
    assert buf.last_at_or_before(1.0) == (1.0, "b")


def test_first_strictly_after_empty():
    buf = TimestampedBuffer(maxlen=10)
    assert buf.first_strictly_after(0.0) is None


def test_first_strictly_after_duplicate_ts():
    buf = TimestampedBuffer(maxlen=10)
    buf.insert(1.0, "a")
    buf.insert(1.0, "b")
    assert buf.first_strictly_after(1.0) is None


def test_insert_overflow():
    maxlen = 5
    buf = TimestampedBuffer(maxlen=maxlen)
    for i in range(maxlen + 3):
        buf.insert(float(i), i)

    assert buf.latest() == (float(maxlen + 2), maxlen + 2)
    assert buf.lookup_nearest(-1.0) == (3.0, 3)
    assert buf.count_after(-1.0) == maxlen


# ---------------------------------------------------------------------------
# Differential test for insert (out-of-order)
# ---------------------------------------------------------------------------

def test_differential_insert():
    """Fuzz: random out-of-order insert + query, compare insert vs append+sort."""
    random.seed(999)
    maxlen = 50

    buf_insert = TimestampedBuffer(maxlen)

    # Reference: always append in sorted order
    ref_ts: list = []
    ref_data: list = []

    ts = 0.0
    for step in range(5000):
        if random.random() < 0.4:
            ts += random.uniform(0.001, 0.1)
            data = random.randint(0, 9999)

            # Insert into buf_insert (may be out of order)
            buf_insert.insert(ts, data)

            # Insert into ref (maintain sorted)
            idx = bisect.bisect_right(ref_ts, ts)
            ref_ts.insert(idx, ts)
            ref_data.insert(idx, data)

            # Trim ref
            if len(ref_ts) > maxlen:
                ref_ts = ref_ts[-maxlen:]
                ref_data = ref_data[-maxlen:]
        else:
            if not ref_ts:
                continue
            query_ts = random.uniform(-1.0, ts + 1.0)

            r_before = None
            for i in range(len(ref_ts) - 1, -1, -1):
                if ref_ts[i] <= query_ts:
                    r_before = (ref_ts[i], ref_data[i])
                    break

            r_after = None
            for i in range(len(ref_ts)):
                if ref_ts[i] > query_ts:
                    r_after = (ref_ts[i], ref_data[i])
                    break

            n_before = buf_insert.last_at_or_before(query_ts)
            n_after = buf_insert.first_strictly_after(query_ts)

            assert n_before == r_before, \
                f"last_at_or_before({query_ts}) mismatch at step {step}: {n_before} vs {r_before}"
            assert n_after == r_after, \
                f"first_strictly_after({query_ts}) mismatch at step {step}: {n_after} vs {r_after}"


# ---------------------------------------------------------------------------
# Differential test
# ---------------------------------------------------------------------------

def test_differential():
    """Fuzz: random append/query sequence, compare new vs reference."""
    random.seed(42)
    maxlen = 20

    ref = _ReferenceTimestampedBuffer(maxlen)
    new = TimestampedBuffer(maxlen)

    ts = 0.0
    n_ops = 10000
    n_appends = 0
    n_queries = 0

    for step in range(n_ops):
        if random.random() < 0.4:
            # --- append (monotonically increasing ts) ---
            ts += random.uniform(0.001, 0.1)
            data = random.randint(0, 9999)
            ref.append(ts, data)
            new.append(ts, data)
            n_appends += 1
        else:
            # --- query at random ts (skip if buffer empty) ---
            if ref.latest_ts() is None:
                continue
            query_ts = random.uniform(-1.0, ts + 1.0)

            assert ref.latest_ts() == new.latest_ts(), \
                f"latest_ts mismatch at step {step}"
            assert ref.latest() == new.latest(), \
                f"latest mismatch at step {step}"

            r = ref.lookup_nearest(query_ts)
            n = new.lookup_nearest(query_ts)
            assert r == n, \
                f"lookup_nearest({query_ts}) mismatch at step {step}: {r} vs {n}"

            r = ref.first_after(query_ts)
            n = new.first_after(query_ts)
            assert r == n, \
                f"first_after({query_ts}) mismatch at step {step}: {r} vs {n}"

            r = ref.count_after(query_ts)
            n = new.count_after(query_ts)
            assert r == n, \
                f"count_after({query_ts}) mismatch at step {step}: {r} vs {n}"

            n_queries += 1

    # Final state comparison
    assert ref.latest() == new.latest(), "final latest mismatch"


def test_differential_small_maxlen():
    """Fuzz with maxlen=2 to stress eviction edge cases."""
    random.seed(123)
    maxlen = 2

    ref = _ReferenceTimestampedBuffer(maxlen)
    new = TimestampedBuffer(maxlen)

    ts = 0.0
    for step in range(5000):
        if random.random() < 0.5:
            ts += random.uniform(0.001, 0.1)
            data = random.randint(0, 9999)
            ref.append(ts, data)
            new.append(ts, data)
        else:
            if ref.latest_ts() is None:
                continue
            query_ts = random.uniform(-1.0, ts + 1.0)

            assert ref.latest_ts() == new.latest_ts()
            assert ref.latest() == new.latest()
            assert ref.lookup_nearest(query_ts) == new.lookup_nearest(query_ts), \
                f"lookup_nearest({query_ts}) at step {step}"
            assert ref.first_after(query_ts) == new.first_after(query_ts), \
                f"first_after({query_ts}) at step {step}"
            assert ref.count_after(query_ts) == new.count_after(query_ts), \
                f"count_after({query_ts}) at step {step}"


def test_differential_duplicate_ts():
    """Fuzz with occasional duplicate timestamps."""
    random.seed(7)
    maxlen = 15

    ref = _ReferenceTimestampedBuffer(maxlen)
    new = TimestampedBuffer(maxlen)

    ts = 0.0
    for step in range(8000):
        r = random.random()
        if r < 0.35:
            # normal append
            ts += random.uniform(0.001, 0.1)
            data = random.randint(0, 9999)
            ref.append(ts, data)
            new.append(ts, data)
        elif r < 0.45:
            # duplicate ts append
            data = random.randint(0, 9999)
            ref.append(ts, data)
            new.append(ts, data)
        else:
            if ref.latest_ts() is None:
                continue
            query_ts = random.uniform(-1.0, ts + 1.0)

            assert ref.lookup_nearest(query_ts) == new.lookup_nearest(query_ts), \
                f"lookup_nearest({query_ts}) at step {step}"
            assert ref.first_after(query_ts) == new.first_after(query_ts), \
                f"first_after({query_ts}) at step {step}"
            assert ref.count_after(query_ts) == new.count_after(query_ts), \
                f"count_after({query_ts}) at step {step}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    print("=== Edge case tests ===")
    tests = [
        ("test_empty_buffer", test_empty_buffer),
        ("test_clear", test_clear),
        ("test_drop_after_keeps_the_past", test_drop_after_keeps_the_past),
        ("test_drop_after_empty_and_all", test_drop_after_empty_and_all),
        ("test_drop_after_duplicate_ts", test_drop_after_duplicate_ts),
        ("test_single_element", test_single_element),
        ("test_exact_match", test_exact_match),
        ("test_equidistant", test_equidistant),
        ("test_boundaries", test_boundaries),
        ("test_duplicate_timestamps", test_duplicate_timestamps),
        ("test_overflow", test_overflow),
        ("test_multiple_overflows", test_multiple_overflows),
        ("test_maxlen_one", test_maxlen_one),
        ("test_overflow_evicts_old_entries", test_overflow_evicts_old_entries),
    ]
    for name, fn in tests:
        fn()
        print(f"  {name}: PASS")

    print("\n=== insert (sorted) tests ===")
    insert_tests = [
        ("test_insert_maintains_sorted_order", test_insert_maintains_sorted_order),
        ("test_insert_out_of_order_queries", test_insert_out_of_order_queries),
        ("test_last_at_or_before_empty", test_last_at_or_before_empty),
        ("test_last_at_or_before_single", test_last_at_or_before_single),
        ("test_last_at_or_before_duplicate_ts", test_last_at_or_before_duplicate_ts),
        ("test_first_strictly_after_empty", test_first_strictly_after_empty),
        ("test_first_strictly_after_duplicate_ts", test_first_strictly_after_duplicate_ts),
        ("test_insert_overflow", test_insert_overflow),
    ]
    for name, fn in insert_tests:
        fn()
        print(f"  {name}: PASS")

    print("\n=== Differential tests ===")
    test_differential()
    print("  test_differential: PASS")

    test_differential_small_maxlen()
    print("  test_differential_small_maxlen (maxlen=2, 5000 ops): PASS")

    test_differential_duplicate_ts()
    print("  test_differential_duplicate_ts (8000 ops): PASS")

    test_differential_insert()
    print("  test_differential_insert (5000 ops, out-of-order): PASS")

    print("\nAll tests passed!")


if __name__ == "__main__":
    main()
