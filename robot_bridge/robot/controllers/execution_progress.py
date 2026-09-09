"""Execution evidence shared by controllers that queue action commands.

Schedulers need to distinguish a successful ``execute`` RPC from a command
the execution thread actually handed to its transport.  The tracker keeps that
evidence alongside, rather than inside, the controller's action buffer so the
latter can continue to serve action history to policies.

The unit is a controller-command position in an accepted trajectory. A
successful hand-off of a later position confirms that the executor consumed
the still-pending prefix through that position. It does not claim that every
skipped interpolation endpoint was sent independently, nor that hardware has
physically reached a target. A scheduler that interpolates one policy row into
several commands supplies its own row mapping when it interprets this counter.
"""

from __future__ import annotations

import bisect
import threading
from collections.abc import Iterable


class ExecutionProgressTracker:
    """Track execution-thread evidence at an observation time base.

    ``enqueue`` records accepted controller commands, but cannot make them
    complete.  The controller's execution loop must later call
    :meth:`mark_processed` after it successfully hands a trajectory target to
    its transport.  ``observe`` is a pure snapshot: a later no-image request
    cannot advance the value returned for an older, image-aligned observation.

    The counter is intentionally local to a controller process: it is evidence
    for the scheduler's pending chunks, not a durable robot odometer.
    """

    def __init__(self):
        # Execute-generated timestamps identify an ordered trajectory. They
        # are normally strictly ordered; retaining duplicates here gives an
        # accidental collision deterministic prefix behaviour as well.
        self._pending: list[float] = []
        # Each successful hand-off consumes one or more pending trajectory
        # positions. Keep the hand-off time separately so an observation can
        # be evaluated against its own sensor/image time base even if a child
        # event is delivered after a newer local event.
        self._handoff_times: list[float] = []
        self._handoff_units: list[int] = []
        self._completed = 0
        self._lock = threading.Lock()

    def enqueue(self, timestamps: Iterable[float]) -> None:
        """Register command timestamps that were accepted by the controller."""
        values = [float(value) for value in timestamps]
        if not values:
            return
        with self._lock:
            for value in values:
                bisect.insort_right(self._pending, value)

    def mark_processed(self, timestamp: float, processed_at: float) -> bool:
        """Record a successful hand-off and its consumed trajectory prefix.

        An execution tick may arrive after several endpoints have expired and
        send only the latest ``before`` target. That send confirms the
        executor advanced through every still-pending accepted position up to
        this target, so feedback must consume that whole prefix rather than
        treating one SDK call as policy row zero. Repeated interpolation ticks
        use an already-consumed target and return ``False``. The same is true
        after a cut clears an old proposal.
        """

        command = float(timestamp)
        handoff = float(processed_at)
        with self._lock:
            prefix_end = bisect.bisect_right(self._pending, command)
            if prefix_end == 0 or self._pending[prefix_end - 1] != command:
                return False
            consumed = prefix_end
            del self._pending[:prefix_end]
            self._completed += consumed
            event_index = bisect.bisect_right(self._handoff_times, handoff)
            self._handoff_times.insert(event_index, handoff)
            self._handoff_units.insert(event_index, consumed)
            return True

    def is_pending(self, timestamp: float) -> bool:
        """Whether an accepted controller command still needs a hand-off.

        An execution loop uses this only for its final queue endpoint. A
        retained interpolation anchor was already sent or was never an
        accepted controller command, so it remains a hold pose rather than
        generating another transport call.
        """

        with self._lock:
            index = bisect.bisect_left(self._pending, float(timestamp))
            return index < len(self._pending) and self._pending[index] == float(timestamp)

    def observe(self, timestamp: float) -> dict[str, int]:
        """Return a non-mutating progress snapshot at *timestamp*.

        A trajectory prefix handed off after this observation's sensor time
        has not yet affected the returned observation, so it remains in
        ``queued`` for this snapshot even when another client already queried
        a newer frame. ``completed`` is hand-off-confirmed trajectory
        positions, not transport call count or physical completion.
        """
        stamp = float(timestamp)
        with self._lock:
            event_end = bisect.bisect_right(self._handoff_times, stamp)
            completed = sum(self._handoff_units[:event_end])
            return {
                "completed": completed,
                "queued": len(self._pending) + self._completed - completed,
            }

    def drop_after(self, timestamp: float) -> int:
        """Forget pending commands scheduled after *timestamp*.

        Normal takeover/reset paths use :meth:`clear_pending`, because an
        overdue command that the worker has not processed is also unsafe.
        This narrower helper remains useful for a caller that truly truncates
        only its future queue.
        """
        stamp = float(timestamp)
        with self._lock:
            index = bisect.bisect_right(self._pending, stamp)
            dropped = len(self._pending) - index
            del self._pending[index:]
            return dropped

    def clear_pending(self) -> int:
        """Forget all queued commands while retaining completed evidence."""
        with self._lock:
            dropped = len(self._pending)
            self._pending.clear()
            return dropped
