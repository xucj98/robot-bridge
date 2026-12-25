"""The X1Pro command queue on a clock advanced only by physics steps."""

from collections import deque

from ..x1pro.buffers import TimestampedBuffer


class CommandClock:
    def __init__(self, physics_dt, control_hz, initial, history_size):
        self.physics_dt = physics_dt
        self.period = 1 / control_hz
        self.tick = 0
        self.pending = deque()
        self.commands = TimestampedBuffer(history_size)
        self.commands.append(0.0, initial)
        self.target = initial
        self.inference_pending = False

    @property
    def time(self):
        return self.tick * self.physics_dt

    def enqueue(self, actions, anchor=None):
        if anchor is None:
            anchor = max(self.time, self.commands.latest_ts())
        for index, action in enumerate(actions, 1):
            timestamp = anchor + index * self.period
            self.pending.append((timestamp, action))
            self.commands.append(timestamp, action)

    def advance(self, remaining, step):
        """Advance until at most ``remaining`` control commands are pending.

        A target takes effect on the first physics tick reaching its timestamp.
        The callback returns false if the episode has terminated on this tick.
        """
        while len(self.pending) > remaining:
            self.tick += 1
            while self.pending and self.pending[0][0] <= self.time + 1e-9:
                _, self.target = self.pending.popleft()
            if not step(self.target):
                break

    def finish_inference(self, step):
        """Execute the queued overlap, retaining the exact command-chain tail."""
        anchor = self.commands.latest_ts() if self.pending else self.time
        self.advance(0, step)
        self.inference_pending = False
        return anchor

    def clear(self):
        count = len(self.pending)
        self.pending.clear()
        self.commands.drop_after(self.time + 1e-9)
        self.inference_pending = False
        return count
