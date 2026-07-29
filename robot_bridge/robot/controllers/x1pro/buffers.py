"""Timestamped bounded buffer.

``TimestampedBuffer`` is a bounded buffer of (timestamp, data) pairs
with bisect-based O(log n) lookup.  Thread-safe for one producer +
one consumer.
"""

import bisect
import logging
import threading
from typing import Any, Optional, Tuple

logger = logging.getLogger(__name__)


class TimestampedBuffer:
    """A bounded buffer of (timestamp, data) pairs with bisect-based lookup.

    Uses plain Python lists internally so that bisect runs in true
    O(log n) without copying.  Eviction is lazy: the list may grow up
    to 2x maxlen before being trimmed back.  Queries use bisect's
    ``lo`` parameter to restrict the search to the last *maxlen*
    entries, so results are always identical to a strictly-bounded
    buffer.

    Thread-safe for one producer + one consumer via a lock.
    """

    def __init__(self, maxlen: int):
        self._timestamps: list = []
        self._data: list = []
        self._maxlen = maxlen
        self._lock = threading.Lock()

    def _trim(self):
        if len(self._timestamps) > self._maxlen:
            keep = -self._maxlen
            del self._timestamps[:keep]
            del self._data[:keep]

    def _valid_lo(self) -> int:
        return max(0, len(self._timestamps) - self._maxlen)

    def append(self, ts: float, data: Any):
        """Append with monotonically increasing ts (original behaviour)."""
        with self._lock:
            self._timestamps.append(ts)
            self._data.append(data)
            if len(self._timestamps) > self._maxlen * 2:
                self._trim()

    def insert(self, ts: float, data: Any):
        """Insert at the correct position to maintain sorted order (for out-of-order ts)."""
        with self._lock:
            idx = bisect.bisect_right(self._timestamps, ts)
            self._timestamps.insert(idx, ts)
            self._data.insert(idx, data)
            if len(self._timestamps) > self._maxlen * 2:
                self._trim()

    def clear(self):
        """Drop all entries (back to the fresh-start empty state)."""
        with self._lock:
            self._timestamps.clear()
            self._data.clear()

    def drop_after(self, ts: float) -> int:
        """Drop entries with timestamp > *ts*; return how many.

        Truncates the *future* only.  Entries at or before *ts* stay:
        for an action queue they are the executed history (the
        ``master_state`` the policy is fed) and the ``before`` anchor
        the exec worker interpolates from.
        """
        with self._lock:
            idx = bisect.bisect_right(self._timestamps, ts)
            dropped = len(self._timestamps) - idx
            if dropped:
                del self._timestamps[idx:]
                del self._data[idx:]
            return dropped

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
        """Find the entry with timestamp closest to *ts*.

        If *ts* is before/after the buffer range, returns the nearest
        endpoint (clamping, not error).
        """
        with self._lock:
            if not self._timestamps:
                raise ValueError("buffer is empty")
            n = len(self._timestamps)
            lo = self._valid_lo()
            idx = bisect.bisect_left(self._timestamps, ts, lo=lo, hi=n)

            if idx == lo:
                return self._timestamps[lo], self._data[lo]
            if idx == n:
                return self._timestamps[-1], self._data[-1]

            before = self._timestamps[idx - 1]
            after = self._timestamps[idx]
            if abs(ts - before) <= abs(ts - after):
                return before, self._data[idx - 1]
            else:
                return after, self._data[idx]

    def first_after(self, ts: float) -> Optional[Tuple[float, Any]]:
        """Return the first entry with timestamp > *ts*, or None."""
        with self._lock:
            if not self._timestamps:
                return None
            n = len(self._timestamps)
            lo = self._valid_lo()
            idx = bisect.bisect_right(self._timestamps, ts, lo=lo, hi=n)
            if idx < n:
                return self._timestamps[idx], self._data[idx]
            return None

    def last_at_or_before(self, ts: float) -> Optional[Tuple[float, Any]]:
        """Return the last entry with timestamp <= *ts*, or None."""
        with self._lock:
            if not self._timestamps:
                return None
            n = len(self._timestamps)
            lo = self._valid_lo()
            idx = bisect.bisect_right(self._timestamps, ts, lo=lo, hi=n)
            if idx > lo:
                return self._timestamps[idx - 1], self._data[idx - 1]
            return None

    def first_strictly_after(self, ts: float) -> Optional[Tuple[float, Any]]:
        """Return the first entry with timestamp > *ts*, or None.

        Alias for ``first_after`` — explicit name for the interpolation
        use case where the caller wants the entry *after* the query point.
        """
        return self.first_after(ts)

    def count_after(self, ts: float) -> int:
        """Return the number of entries with timestamp > *ts*."""
        with self._lock:
            if not self._timestamps:
                return 0
            n = len(self._timestamps)
            lo = self._valid_lo()
            return n - bisect.bisect_right(self._timestamps, ts, lo=lo, hi=n)
