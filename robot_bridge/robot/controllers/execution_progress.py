"""Execution evidence shared by controllers that queue action commands.

Schedulers need to distinguish a successful ``execute`` RPC from a command
the execution thread actually handed to its transport.  The tracker keeps that
evidence alongside, rather than inside, the controller's action buffer so the
latter can continue to serve action history to policies.

The unit is deliberately a controller command.  A scheduler that interpolates
one policy row into several commands supplies its own row mapping when it
interprets this counter.
"""

from __future__ import annotations

import bisect
import threading
from collections.abc import Iterable


class ExecutionProgressTracker:
    """Track execution-thread evidence at an observation time base.

    ``enqueue`` records accepted controller commands, but cannot make them
    complete.  The controller's execution loop must later call
    :meth:`mark_processed` after it successfully hands the interpolation that
    starts at that command to its transport.  ``observe`` is a pure snapshot:
    a later no-image request cannot advance the value returned for an older,
    image-aligned observation.

    The counter is intentionally local to a controller process: it is evidence
    for the scheduler's pending chunks, not a durable robot odometer.
    """

    def __init__(self):
        # A timestamp is the controller-command identity.  Execute-generated
        # timestamps are strictly ordered; counts retain safe behaviour for an
        # accidental duplicate without treating repeated interpolation ticks as
        # new command completions.
        self._pending: dict[float, int] = {}
        self._pending_count = 0
        # Actual transport hand-off times remain so an observation can be
        # evaluated against its own sensor/image time base.  They are sorted
        # because a child-process event can arrive after a later local event.
        self._processed_at: list[float] = []
        self._lock = threading.Lock()

    def enqueue(self, timestamps: Iterable[float]) -> None:
        """Register command timestamps that were accepted by the controller."""
        values = [float(value) for value in timestamps]
        if not values:
            return
        with self._lock:
            for value in values:
                self._pending[value] = self._pending.get(value, 0) + 1
                self._pending_count += 1

    def mark_processed(self, timestamp: float, processed_at: float) -> bool:
        """Record one command actually handled by the execution thread.

        Repeated interpolation ticks use the same ``before`` command.  Only
        the first successful hand-off consumes its pending record.  ``False``
        means the command was not registered or was cleared before this event
        reached the controller; callers can still retain its action as a local
        interpolation anchor without turning it into scheduler feedback.
        """

        command = float(timestamp)
        handoff = float(processed_at)
        with self._lock:
            count = self._pending.get(command, 0)
            if not count:
                return False
            if count == 1:
                del self._pending[command]
            else:
                self._pending[command] = count - 1
            self._pending_count -= 1
            bisect.insort_right(self._processed_at, handoff)
            return True

    def is_pending(self, timestamp: float) -> bool:
        """Whether an accepted controller command still needs a hand-off.

        An execution loop uses this only for its final queue endpoint. A
        retained interpolation anchor was already sent or was never an
        accepted controller command, so it remains a hold pose rather than
        generating another transport call.
        """

        with self._lock:
            return bool(self._pending.get(float(timestamp), 0))

    def observe(self, timestamp: float) -> dict[str, int]:
        """Return a non-mutating progress snapshot at *timestamp*.

        A command handed off after this observation's sensor time has not yet
        affected the returned observation, so it remains in ``queued`` for
        this snapshot even when another client already queried a newer frame.
        """
        stamp = float(timestamp)
        with self._lock:
            completed = bisect.bisect_right(self._processed_at, stamp)
            return {
                "completed": completed,
                "queued": self._pending_count + len(self._processed_at) - completed,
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
            values = [value for value in self._pending if value > stamp]
            dropped = sum(self._pending[value] for value in values)
            for value in values:
                del self._pending[value]
            self._pending_count -= dropped
            return dropped

    def clear_pending(self) -> int:
        """Forget all queued commands while retaining completed evidence."""
        with self._lock:
            dropped = self._pending_count
            self._pending.clear()
            self._pending_count = 0
            return dropped
