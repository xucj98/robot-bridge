"""Reverse dispatched arm AND gripper targets to before the last interaction.

An opening followed by a closing is one grasp attempt, including a closing
that stops at a partial aperture. Reversing that complete history carries the
object back before undoing the grasp. This is command replay, not object or
measured-pose verification.
"""

import math
from collections import deque
from dataclasses import dataclass

import numpy as np


class BacktrackUnavailable(ValueError):
    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass
class ReverseTrajectory:
    times: np.ndarray
    actions: np.ndarray
    target_ts: float
    target_arms: list[str]
    interaction_start_ts: float
    pre_event_steps: int
    step_hz: float

    @property
    def duration(self):
        return float(self.times[-1])

    def metadata(self):
        return {"duration_s": self.duration, "reverse_duration_s": self.duration,
                "target_arms": self.target_arms, "gripper_policy": "replay_history",
                "interaction_start_ts": self.interaction_start_ts, "target_ts": self.target_ts,
                "pre_event_steps": self.pre_event_steps, "step_hz": self.step_hz}

    def sample(self, elapsed):
        if elapsed >= self.duration:
            return self.actions[-1].copy()
        index = max(0, int(np.searchsorted(self.times, elapsed, side="right")) - 1)
        if index == len(self.times) - 1:
            return self.actions[-1].copy()
        alpha = max(0.0, (elapsed - self.times[index]) / (self.times[index + 1] - self.times[index]))
        return self.actions[index] * (1 - alpha) + self.actions[index + 1] * alpha


@dataclass
class _Interaction:
    arm: int
    start: float
    changed: float


class _GripperMotion:
    """Debounced direction changes relative to extrema, including partial grips.

    The event begins at the preceding extremum, before the confirmation
    threshold is crossed. Small fluctuations near the extremum extend the
    plateau timestamp rather than marking a new operation.
    """

    def __init__(self, threshold, debounce_s):
        self.threshold, self.debounce_s = threshold, debounce_s
        self.direction = 0
        self.low = self.high = None
        self.low_ts = self.high_ts = None
        self.candidate = None

    def append(self, ts, value):
        if self.low is None:
            self.low = self.high = value
            self.low_ts = self.high_ts = ts
            return None
        tolerance = self.threshold * 0.1
        if self.direction == 0:
            # Do not turn an unconfirmed opening pulse into a false closing.
            if abs(value - self.low) <= tolerance:
                self.low_ts = ts
            delta = value - self.low
            if abs(delta) < self.threshold:
                self.candidate = None
                return None
            direction, onset = (1 if delta > 0 else -1), self.low_ts
        elif self.direction < 0:
            if value <= self.low + tolerance:
                self.low_ts = ts
            self.low = min(self.low, value)
            if value - self.low < self.threshold:
                self.candidate = None
                return None
            direction, onset = 1, self.low_ts
        else:
            if value >= self.high - tolerance:
                self.high_ts = ts
            self.high = max(self.high, value)
            if self.high - value < self.threshold:
                self.candidate = None
                return None
            direction, onset = -1, self.high_ts
        if self.candidate is None or self.candidate[0] != direction:
            self.candidate = (direction, onset, ts)
        if ts - self.candidate[2] + 1e-9 < self.debounce_s:
            return None
        _, onset, _ = self.candidate
        self.direction = direction
        self.low = self.high = value
        self.low_ts = self.high_ts = ts
        self.candidate = None
        return direction, onset


class BacktrackHistory:
    def __init__(self, control_hz=100.0, *, history_s=120.0, speed=0.5,
                 gripper_change_threshold=0.1, debounce_s=0.1,
                 pre_event_steps=10, pre_event_step_source="policy"):
        values = (control_hz, history_s, speed, gripper_change_threshold, debounce_s)
        if not all(math.isfinite(float(v)) for v in values):
            raise ValueError("back settings must be finite")
        if control_hz <= 0 or history_s <= 0 or not 0 < speed <= 1:
            raise ValueError("back requires positive history_s and 0 < speed <= 1")
        if not 0 < gripper_change_threshold <= 4.5 or debounce_s < 0:
            raise ValueError("invalid back gripper change threshold/debounce")
        if type(pre_event_steps) is not int or pre_event_steps < 0:
            raise ValueError("back pre_event_steps must be a nonnegative integer")
        if pre_event_step_source not in {"policy", "control"}:
            raise ValueError("back pre_event_step_source must be policy or control")
        self.control_hz, self.history_s, self.speed = control_hz, history_s, speed
        self.gripper_change_threshold, self.debounce_s = gripper_change_threshold, debounce_s
        self.pre_event_steps, self.pre_event_step_source = pre_event_steps, pre_event_step_source
        self.samples = deque(maxlen=max(2, math.ceil(control_hz * history_s)))
        self.clear()

    def clear(self):
        self.samples.clear()
        self.interactions = deque()
        self._opening = [None, None]
        self._grippers = [_GripperMotion(self.gripper_change_threshold, self.debounce_s) for _ in range(2)]

    def append(self, ts, action):
        action = np.asarray(action, dtype=np.float32).copy()
        if not math.isfinite(ts) or action.shape != (14,) or not np.isfinite(action).all():
            self.clear()
            raise ValueError("back history requires finite timestamps and 14-dimensional arm targets")
        action[[6, 13]] = np.clip(action[[6, 13]], 0, 4.5)
        if self.samples and ts <= self.samples[-1][0]:
            self.clear()  # A clock discontinuity cannot be reversed reliably.
        self.samples.append((ts, action))
        while self.samples and ts - self.samples[0][0] > self.history_s:
            self.samples.popleft()
        for arm, column in enumerate((6, 13)):
            change = self._grippers[arm].append(ts, float(action[column]))
            if change is None:
                continue
            direction, onset = change
            opening = self._opening[arm]
            if direction < 0 and opening is not None:
                # Keep preparation opening as this grasp's start. Neither
                # full closure nor a binary open/closed classification is needed.
                self.interactions = deque(i for i in self.interactions if i is not opening)
                interaction = _Interaction(arm, opening.start, ts)
                self._opening[arm] = None
            else:
                interaction = _Interaction(arm, onset, ts)
                self._opening[arm] = interaction if direction > 0 else None
            self.interactions.append(interaction)
        self.interactions = deque(i for i in self.interactions if i.changed >= self.samples[0][0])

    def diagnostics(self):
        grippers = {}
        for name, column in (("left", 6), ("right", 13)):
            values = [float(a[column]) for _, a in self.samples]
            grippers[name] = ({"min": min(values), "max": max(values),
                               "range": max(values) - min(values)} if values else None)
        return {"samples": len(self.samples), "interactions": len(self.interactions),
                "retained_s": self.samples[-1][0] - self.samples[0][0] if self.samples else 0,
                "gripper_change_threshold": self.gripper_change_threshold,
                "debounce_s": self.debounce_s, "grippers": grippers}

    def plan(self, *, policy_hz=None):
        if len(self.samples) < 2:
            raise BacktrackUnavailable("no_history", "回退历史不足：没有连续下发的动作记录 (no back history)")
        if not self.interactions:
            raise BacktrackUnavailable("no_gripper_interaction",
                                      "未检测到可回退的夹爪开合 (no retained gripper interaction to undo)")
        hz = policy_hz if self.pre_event_step_source == "policy" else self.control_hz
        try:
            frequency = float(hz)
        except (TypeError, ValueError):
            frequency = float("nan")
        if isinstance(hz, bool) or not math.isfinite(frequency) or frequency <= 0:
            raise BacktrackUnavailable("invalid_policy_hz", "back requires a positive policy_hz for policy-step lookback")
        hz = frequency
        latest = max(i.changed for i in self.interactions)
        interactions = [i for i in self.interactions if i.changed == latest]
        start = min(i.start for i in interactions)
        target = start - self.pre_event_steps / hz
        samples = list(self.samples)
        if target < samples[0][0] - 1e-9:
            missing = samples[0][0] - target
            raise BacktrackUnavailable("insufficient_pre_event_history",
                                      f"抓取前历史不足，还缺 {missing:.3f}s (history does not cover the requested steps before the gripper interaction)")
        target = max(target, samples[0][0])  # Floating-point tolerance only.
        timestamps = np.array([ts for ts, _ in samples])
        index = int(np.searchsorted(timestamps, target, side="right")) - 1
        if index < 0 or index >= len(samples) - 1:
            raise BacktrackUnavailable("invalid_history_boundary", "invalid back history boundary")
        before, after = samples[index], samples[index + 1]
        alpha = (target - before[0]) / (after[0] - before[0])
        boundary = before[1] * (1 - alpha) + after[1] * alpha
        samples = [(target, boundary), *samples[index + 1:]]
        times = np.array([(samples[-1][0] - ts) / self.speed for ts, _ in reversed(samples)])
        # Preserve every historical gripper aperture. The reverse of closing
        # releases at the original grasp pose, before reversing the approach.
        actions = np.stack([a for _, a in reversed(samples)])
        arms = [name for arm, name in enumerate(("left", "right")) if any(i.arm == arm for i in interactions)]
        return ReverseTrajectory(times, actions, target, arms, start, self.pre_event_steps, hz)

    def commit(self, trajectory, now):
        """Truncate the undone branch and rebuild detectors in recovered time."""
        shift = now - trajectory.target_ts
        retained = [(ts + shift, a) for ts, a in self.samples if ts < trajectory.target_ts]
        self.clear()
        for ts, a in retained:
            self.append(ts, a)
        self.append(now, trajectory.actions[-1])


class BacktrackExecutor:
    """Streaming replay: never enqueue a long recovery in the 3-second buffer."""

    def __init__(self, history, publish):
        self.history, self.publish = history, publish
        self.active = None
        self.recording = True

    def begin(self, operation_id, now, *, policy_hz=None):
        try:
            trajectory = self.history.plan(policy_hz=policy_hz)
        except ValueError as exc:
            diagnostics = self.history.diagnostics()
            ranges = ", ".join(f"{arm}=" + (f"[{values['min']:.3f}, {values['max']:.3f}]"
                                          if values is not None else "无数据")
                               for arm, values in diagnostics["grippers"].items())
            error = (f"{exc}; samples={diagnostics['samples']}, retained_s={diagnostics['retained_s']:.3f}, "
                     f"threshold={self.history.gripper_change_threshold:g}, debounce_s={self.history.debounce_s:g}, {ranges}")
            self.publish({"operation_id": operation_id, "phase": "failed", "error": error,
                          "error_code": getattr(exc, "code", "invalid_history"), "diagnostics": diagnostics})
            return
        self.active = (operation_id, now, trajectory)
        self.publish({"operation_id": operation_id, "phase": "running", **trajectory.metadata()})

    def cancel(self, reason="back cancelled by clear_actions"):
        if self.active is not None:
            operation_id, _, _ = self.active
            self.active = None
            self.history.clear()
            self.publish({"operation_id": operation_id, "phase": "cancelled", "error": reason})

    def tick(self, now, execute):
        if self.active is None:
            return False
        operation_id, started, trajectory = self.active
        elapsed = now - started
        try:
            if elapsed < 0:
                raise RuntimeError("clock moved backwards during back")
            execute(trajectory.sample(elapsed))
        except Exception as exc:
            self.active = None
            self.history.clear()
            self.publish({"operation_id": operation_id, "phase": "failed", "error": str(exc)})
            return True
        if elapsed >= trajectory.duration:
            self.history.commit(trajectory, now)
            self.active = None
            self.publish({"operation_id": operation_id, "phase": "completed", "back": True,
                          **trajectory.metadata(), "completion_basis": "sdk_dispatch",
                          "target": trajectory.actions[-1].tolist()})
        return True

    def record(self, now, action):
        if self.recording:
            self.history.append(now, action)
