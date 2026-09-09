"""Execution evidence shared by controllers that queue action commands.

Schedulers need to distinguish a successful ``execute`` RPC from a command
that has reached the controller's observation time base.  This small tracker
keeps that evidence alongside, rather than inside, the controller's action
buffer so the latter can continue to serve action history to policies.

The unit is deliberately a controller command.  A scheduler that interpolates
one policy row into several commands supplies its own row mapping when it
interprets this counter.
"""

from __future__ import annotations

import bisect
import threading
from collections.abc import Iterable


class ExecutionProgressTracker:
    """Track queued command timestamps at an observation time base.

    ``completed`` counts only commands whose scheduled timestamp is at or
    before an observation timestamp.  Dropped future commands never increase
    it.  The counter is intentionally local to a controller process: it is
    evidence for the scheduler's pending chunks, not a durable robot odometer.
    """

    def __init__(self):
        self._timestamps: list[float] = []
        self._completed = 0
        self._lock = threading.Lock()

    def enqueue(self, timestamps: Iterable[float]) -> None:
        """Register command timestamps that were accepted by the controller."""
        values = [float(value) for value in timestamps]
        if not values:
            return
        with self._lock:
            # Controller ``execute`` normally appends after its current queue,
            # but preserving sorted order also makes this safe for a caller
            # that batches work around another local producer.
            for value in values:
                bisect.insort_right(self._timestamps, value)

    def observe(self, timestamp: float) -> dict[str, int]:
        """Return completed and still-queued commands at *timestamp*."""
        stamp = float(timestamp)
        with self._lock:
            completed_now = bisect.bisect_right(self._timestamps, stamp)
            if completed_now:
                del self._timestamps[:completed_now]
                self._completed += completed_now
            return {
                "completed": self._completed,
                "queued": len(self._timestamps),
            }

    def drop_after(self, timestamp: float) -> int:
        """Forget unexecuted commands removed from a controller queue."""
        stamp = float(timestamp)
        with self._lock:
            index = bisect.bisect_right(self._timestamps, stamp)
            dropped = len(self._timestamps) - index
            if dropped:
                del self._timestamps[index:]
            return dropped

    def clear_pending(self) -> int:
        """Forget all queued commands while retaining completed evidence."""
        with self._lock:
            dropped = len(self._timestamps)
            self._timestamps.clear()
            return dropped
