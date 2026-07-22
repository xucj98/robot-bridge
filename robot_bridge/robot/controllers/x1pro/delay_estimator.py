"""Delay estimator for UDP teleop clock synchronisation.

Estimates the combined clock offset + network delay between master and
slave using a normalised EMA on ``(slave_recv_ts - master_ts)`` pairs.
No RTT measurement or NTP required.
"""

import threading


class DelayEstimator:
    """Normalised EMA of apparent delay.

    ``convert(master_ts, slave_recv_ts)`` returns the execution
    timestamp in the slave's clock domain:

        exec_ts = master_ts + smoothed_delay + buffer_delay

    where ``smoothed_delay`` tracks ``slave_recv_ts - master_ts``.

    The EMA uses proper normalisation (sum / weight) so that early
    samples don't dominate.  ``alpha`` trades jitter rejection for
    convergence speed: at 100Hz, alpha=0.99 converges in ~1s (time
    constant tau = dt/-ln(alpha) ~= 1s) while still damping a single
    200ms jitter to ~2ms.  The previous alpha=0.9999 converged in
    ~100s, so for the first ~100s after teleop start the smoothed
    delay lagged far behind the true master/slave clock offset — exec_ts
    came out systematically too small, actions piled up "in the past"
    of the exec worker's clock, and the arm trailed the hand by many
    seconds.  alpha=0.99 fixes the startup latency while keeping the
    EMA stable under normal network jitter.
    """

    def __init__(self, buffer_delay: float = 0.02, alpha: float = 0.99):
        self._buffer_delay = buffer_delay
        self._alpha = alpha
        self._weight: float = 0.0
        self._sum: float = 0.0
        self._lock = threading.Lock()

    def convert(self, master_ts: float, slave_recv_ts: float) -> float:
        apparent = slave_recv_ts - master_ts
        with self._lock:
            self._weight = 1.0 + self._weight * self._alpha
            self._sum = apparent + self._sum * self._alpha
            smoothed = self._sum / self._weight
        return master_ts + smoothed + self._buffer_delay

    @property
    def smoothed_delay(self) -> float:
        """Current smoothed apparent delay (for diagnostics)."""
        with self._lock:
            if self._weight == 0.0:
                return 0.0
            return self._sum / self._weight
