"""Resample policy knots on each row's control grid, without rounding chunk durations."""

from collections import deque
from math import ceil, floor

import numpy as np
from scipy.spatial.transform import Rotation as R

from robot_bridge.utils.trajectory import sample_actions

from ..x1pro.buffers import TimestampedBuffer


def crossing_target(previous, last, fraction):
    """Continue the last segment to the first control boundary past an unobserved chunk end."""
    target = last + fraction * (last - previous)
    for start in (3, 10):
        axes = slice(start, start + 3)
        a, b = R.from_euler("xyz", [previous[axes], last[axes]])
        delta = (a.inv() * b).as_rotvec()
        target[axes] = (b * R.from_rotvec(fraction * delta)).as_euler("xyz")
    return target


class CommandClock:
    def __init__(self, physics_dt, control_hz, initial, history, sample_period, policy_hz, latency):
        self.physics_dt = physics_dt
        self.control_hz = control_hz
        self.control_ticks = round(1 / (physics_dt * control_hz))
        self.policy_hz = policy_hz
        self.tick = self.knots = 0
        self.pending = deque()
        self.latency = latency
        self.commands = TimestampedBuffer(1000)
        self.slave = TimestampedBuffer(1000)
        self.anchor = initial
        self.commands.append(0.0, initial)
        if history is not None:
            for i, pair in enumerate(history):
                self.slave.append((i - len(history)) * 0.08, pair.reshape(-1))
        self.slave.append(0.0, initial)
        self.sample_period = self.next_sample = sample_period

    @property
    def time(self):
        return self.tick * self.physics_dt

    @property
    def ready(self):
        return self.time + 1e-9 >= (self.knots - self.latency) / self.policy_hz

    def observation(self, request):
        def history(buffer, offsets):
            return np.stack([buffer.lookup_nearest(self.time + dt)[1] for dt in offsets])

        obs = {"slave_state": history(self.slave, request["slave_state_ts"])}
        if "master_state_ts" in request:
            if request["wait_condition"]["action_queue_remaining"] != self.latency:
                raise ValueError("Scheduler and robot disagree on policy latency")
            obs["master_state"] = history(self.commands, request["master_state_ts"])
        return obs

    def enqueue(self, actions):
        # Keep the original knot timestamps for history, and carry the fractional
        # part of a chunk across inferences. Never interpolate padded predictions.
        start = self.knots
        for action in actions:
            self.knots += 1
            self.commands.append(self.knots / self.policy_hz, action)
        ratio = self.control_hz / self.policy_hz
        # If inference happened part-way through a control interval, its
        # endpoint was already issued. Never issue that endpoint a second time.
        first = max(floor(start * ratio + 1e-9), ceil(self.tick / self.control_ticks)) + 1
        last = floor(self.knots * ratio + 1e-9)
        offsets = np.arange(first, last + 1) / ratio - start
        segment = np.vstack((self.anchor, actions))
        self.pending.extend(sample_actions(segment, offsets))
        # Zero latency can put the next observation inside the last interval.
        # Preserve the observation timestamp and cover just the fractional gap
        # (< one control period) at the preceding linear and angular velocity.
        if (self.knots - self.latency) * ratio > last + 1e-9 and first <= last + 1:
            fraction = (last + 1) / ratio - self.knots
            self.pending.append(crossing_target(segment[-2], segment[-1], fraction))
        self.anchor = actions[-1]

    def advance(self):
        """Issue the target at the beginning of the interval that will reach it."""
        command = self.pending.popleft() if self.pending and self.tick % self.control_ticks == 0 else None
        self.tick += 1
        return command

    def record(self, measured):
        self.slave.append(self.time, measured)
        self.next_sample += self.sample_period
