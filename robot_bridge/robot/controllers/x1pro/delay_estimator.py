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
    samples don't dominate — the first sample already yields the
    apparent delay (no slow ramp-up from zero).  With ``alpha`` close
    to 1.0 (e.g. 0.9999), a single 200 ms jitter moves the smoothed
    value by only ``(1-alpha) * 200ms = 0.02 ms`` — exec_ts stays stable
    under network jitter so the exec worker's before/after interpolation
    samples cleanly.  Lower alpha (faster tracking) makes exec_ts jitter
    in sync with network delay spikes, which corrupts the interpolation
    and stalls execution.
    """

    def __init__(self, buffer_delay: float = 0.05, alpha: float = 0.9999):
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
