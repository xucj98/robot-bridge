"""Per-policy-step phase context maintained by the scheduler.

On the real robot, master state history lives in the robot's action
queue (a physical quantity), but the phase is a pure policy concept —
its producer and consumer are both the scheduler, so the scheduler
keeps the history itself.

The tracker stores one phase value per *enqueued policy step*, exactly
mirroring the robot's action queue: after each inference the executed
chunk's predicted phases are appended.  Alignment is by step count,
not wall clock — at observation time (queue drained to ``latency``
remaining) the current step index is ``enqueued - latency - 1``.

Values are the model's raw float outputs (not rounded), matching the
offline last_infer evaluation path.

Manual control:
    override(p): one-shot correction — rewrites all stored history
        (and the pending future) to p; subsequent model predictions
        take over again.
    lock: while locked, appended model predictions are replaced by
        the manual value (full manual phase control).
"""

import logging
from typing import List, Optional, Sequence

logger = logging.getLogger(__name__)

_TRIM_THRESHOLD = 100_000


class PhaseTracker:
    """Phase-per-policy-step buffer with manual override/lock."""

    def __init__(self, initial_phase: float = 0.0):
        self._seed = float(initial_phase)
        self._phases: List[float] = []  # phase of step (base + i)
        self._base = 0                  # absolute step index of _phases[0]
        self._locked = False
        self._manual: Optional[float] = None

    @property
    def enqueued(self) -> int:
        """Total number of policy steps enqueued so far."""
        return self._base + len(self._phases)

    @property
    def locked(self) -> bool:
        return self._locked

    def phase_at(self, step: int) -> float:
        """Phase of an absolute policy step index.

        Steps before the first prediction return the seed (initial or
        last manual) value; steps beyond the enqueued range clamp to
        the newest value.
        """
        if step < self._base:
            # Before the first prediction (or trimmed away — the
            # window never looks that far back in practice).
            return self._phases[0] if (step >= 0 and self._phases) else self._seed
        if not self._phases:
            return self._seed
        idx = min(step - self._base, len(self._phases) - 1)
        return self._phases[idx]

    def append(self, phases: Sequence[float]):
        """Record the predicted phases of a newly enqueued chunk."""
        values = [float(p) for p in phases]
        if self._locked and self._manual is not None:
            values = [self._manual] * len(values)
        self._phases.extend(values)
        if len(self._phases) > _TRIM_THRESHOLD:
            drop = len(self._phases) // 2
            self._phases = self._phases[drop:]
            self._base += drop

    def override(self, phase: float):
        """One-shot manual correction: rewrite history + pending future."""
        self._seed = float(phase)
        self._manual = float(phase)
        self._phases = [float(phase)] * len(self._phases)
        logger.info("Phase manually set to %.0f", phase)

    def toggle_lock(self) -> bool:
        """Toggle manual lock.  Locking without a prior override pins
        the current (newest) phase."""
        self._locked = not self._locked
        if self._locked and self._manual is None:
            self._manual = self.phase_at(self.enqueued - 1)
        logger.info(
            "Phase lock %s (manual=%.2f)",
            "ON" if self._locked else "OFF",
            self._manual if self._manual is not None else float("nan"),
        )
        return self._locked
