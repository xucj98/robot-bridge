"""Adapt a live evaluation environment to robot RPCs on the Kit thread."""

import numpy as np

from robot_bridge.robot.controllers.base import RobotControllerBase
from robot_bridge.robot.controllers.x1pro.helpers import state_from_transforms, transforms_from_action
from robot_bridge.utils.image import process_images

from .clock import CommandClock
from .owner import OwnerThread


def command_fields(master, follow):
    fields = {}
    for prefix, values in (("master", master), ("follow", follow)):
        for side, i in (("left", 0), ("right", 7)):
            fields[f"{prefix}_{side}_position"] = values[:, i : i + 3]
            fields[f"{prefix}_{side}_rotation"] = values[:, i + 3 : i + 6]
            fields[f"{prefix}_{side}_gripper"] = values[:, i + 6]
    return fields


class Table1000Controller(RobotControllerBase):
    def __init__(self, config):
        super().__init__(config)
        self.owner = OwnerThread()
        self.env = config["env"]
        self.physics_dt = config["physics_dt"]
        self.on_result = config["on_result"]
        self.record = config["record"]
        self.clocks = {}
        self.calls = {}
        self.experts = set()
        self.events = {}

    def serve(self, serve, stop):
        self.owner.serve(serve, stop)

    def dispatch_request(self, handler, request):
        return self.owner.call(handler, request)

    def get_obs(self, **kwargs):
        raise NotImplementedError("Use get_obs_batch even for a single row")

    def execute(self, actions, blocking=False):
        raise NotImplementedError("Use execute_batch even for a single row")

    def _start(self, entries):
        if not entries:
            return
        measured = state_from_transforms(self.env.pose, self.env.gripper)
        for entry in entries:
            row = entry["row"]
            self.calls[row] = 0
            self.events[row] = []
            self._clock(row, measured[row], entry["history"])

    def _clock(self, row, measured, history):
        self.clocks[row] = CommandClock(
            self.physics_dt, self.control_hz, measured, history, self.sample_period, self.policy_hz, self.latency
        )

    def _state(self, entries, done, tick):
        ready = [r for r, clock in self.clocks.items() if r not in self.experts and clock.ready]
        return {
            "entries": [{k: v for k, v in e.items() if k != "history"} for e in entries],
            "ready": ready,
            "done": done,
            # Inference can wake the scheduler mid-control. Only report
            # takeover candidates when the current interval has ended.
            "progress": self.env.result(list(self.clocks)) if self.monitor and tick % self.control_ticks == 0 else [],
        }

    def handle_reset_episode(self, request):
        self.sample_period = request["sample_period"]
        self.policy_hz = request["policy_hz"]
        self.latency = request["latency"]
        self.monitor = request["monitor"]
        self.control_ticks = round(1 / (self.physics_dt * self.control_hz))
        period = request["start_period"] * self.control_ticks
        entries = self.env.reset(start_period_ticks=period, start_phase_ticks=0)
        self._start(entries)
        return self._state(entries, not entries, 0)

    def handle_get_obs_batch(self, request):
        rows = request["rows"]
        sample = self.env.observe(rows)
        images = process_images(
            {k: list(v) for k, v in sample["images"].items()}, request["requests"][0]["image_format"]
        )
        observations = []
        for pos, (row, req) in enumerate(zip(rows, request["requests"], strict=True)):
            obs = self.clocks[row].observation(req)
            obs["images"] = {k: v[pos : pos + 1] for k, v in images.items()}
            observations.append(obs)
        return {"observations": observations}

    def _tick(self):
        rows, targets, samples = [], [], []
        for row, clock in self.clocks.items():
            if row in self.experts:
                continue
            action = clock.advance()
            if action is not None:
                rows.append(row)
                targets.append(action)
            if clock.time + 1e-9 >= clock.next_sample:
                samples.append(row)
        if rows:
            master = np.stack(targets)
            self.env.command(rows, *transforms_from_action(master))
            if self.record is not None:
                follow = state_from_transforms(self.env.pose[rows], self.env.gripper[rows])
                self.record(rows, "commands", command_fields(master, follow))
        state = self.env.step()
        if samples:
            measured = state_from_transforms(state["pose"][samples], state["gripper"][samples])
            for row, value in zip(samples, measured, strict=True):
                self.clocks[row].record(value)
        if state["finished"]:
            for ep in self.env.result(state["finished"]):
                row = ep["row"]
                self.clocks.pop(row)
                self.experts.discard(row)
                events = self.events.pop(row)
                if ep["expert"]:
                    events.append(ep["expert"])
                self.on_result(dict(ep, inferences=self.calls.pop(row), takeovers=events))
        self._start(state["started"])
        return state

    def handle_execute_batch(self, request):
        failed = list(request["failed_rows"])
        for row, actions in zip(request["rows"], request["arms"], strict=True):
            self.calls[row] += 1
            if np.isfinite(actions).all():
                self.clocks[row].enqueue(actions)
            else:
                failed.append(row)
        for row in request["failed_rows"]:
            self.calls[row] += 1
        if failed:
            self.env.fail(failed, "non-finite actions")
        while True:
            state = self._tick()
            if (
                state["done"]
                or state["started"]
                or (self.monitor and state["tick"] % self.control_ticks == 0)
                or any(c.ready for r, c in self.clocks.items() if r not in self.experts)
            ):
                return self._state(state["started"], state["done"], state["tick"])

    def handle_expert_takeover(self, request):
        rows = request["rows"]
        self.env.expert_takeover(rows)
        self.experts.update(rows)

    def handle_release(self, request):
        rows = request["rows"]
        for result in self.env.result(rows):
            self.events[result["row"]].append(result["expert"])
        self.env.release(rows)
        self.experts.difference_update(rows)
        measured = state_from_transforms(self.env.pose[rows], self.env.gripper[rows])
        for row, value in zip(rows, measured, strict=True):
            self._clock(row, value, None)
