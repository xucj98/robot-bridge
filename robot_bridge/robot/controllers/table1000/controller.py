"""Table-1000 RPC adapter. All simulator operations run on the Kit thread."""

from time import perf_counter

import numpy as np

from robot_bridge.robot.controllers.base import RobotControllerBase
from robot_bridge.robot.controllers.x1pro.buffers import TimestampedBuffer
from robot_bridge.robot.controllers.x1pro.helpers import state_from_transforms, transforms_from_action
from robot_bridge.utils.image import process_images

from .clock import CommandClock
from .owner import OwnerThread


class Table1000Controller(RobotControllerBase):
    @staticmethod
    def _open(params):
        from table_1000 import policy_env

        return policy_env.open(**params), policy_env.PHYSICS_DT, policy_env.SUBSTEPS

    def __init__(self, config):
        super().__init__(config)
        self.owner = OwnerThread()
        params = dict(config)
        params.pop("control_hz", None)
        self.env, self.physics_dt, self.substeps = self._open(params)
        self.image_s = 0.

    def serve(self, serve, stop):
        self.owner.serve(serve, stop)

    def dispatch_request(self, handler, request):
        return self.owner.call(handler, request)

    def get_obs(self, **kwargs):
        raise NotImplementedError("Use get_obs_batch even for a single row")

    def execute(self, actions, blocking=False):
        raise NotImplementedError("Use execute_batch even for a single row")

    def handle_reset_episode(self, request):
        entries = self.env.reset()
        if entries:
            self.rows = [entry["row"] for entry in entries]
            self.active = {r for r, result in zip(self.rows, self.env.result(self.rows))
                           if result["status"] == "running"}
            self.experts = set()
            self.boundary = np.zeros(len(entries))
            state = state_from_transforms(self.env.pose, self.env.gripper)
            self.slave = TimestampedBuffer(1000)
            self.slave.append(0., state)
            self.clock = CommandClock(self.physics_dt, self.control_hz, state, 1000)
            self.previous = state
        return {"entries": entries, "timing": {**self.env.timing, "image_s": self.image_s}}

    def _step(self, target):
        if target is not self.previous:
            rows = sorted(self.active - self.experts)
            if rows:
                self.env.command(rows, *transforms_from_action(target[rows]))
            self.previous = target
        state = self.env.step()
        self.slave.append(self.clock.time, state_from_transforms(state["pose"], state["gripper"]))
        self.active.difference_update(state["finished"])
        return bool(self.active)

    def handle_advance(self, request):
        """In monitored episodes give the scheduler control at every expert boundary."""
        if self.clock.pending:
            self.clock.advance(0, self._step_to_boundary)
        elif self.active and self.active <= self.experts:
            for _ in range(self.substeps - self.clock.tick % self.substeps):
                self.clock.tick += 1
                if not self._step(self.clock.target):
                    break
        return self.handle_episode_result(request)

    def _step_to_boundary(self, target):
        return self._step(target) and self.clock.tick % self.substeps != 0

    def handle_get_obs_batch(self, request):
        requests = dict(zip(request["rows"], request["requests"], strict=True))
        first = request["requests"][0]
        if "wait_condition" in first:
            self.clock.advance(first["wait_condition"]["action_queue_remaining"], self._step)
            self.clock.inference_pending = True
        rows = [r for r in requests if r in self.active and r not in self.experts]
        now = self.clock.time
        if not rows:
            return {"rows": [], "observations": [], "time_s": now}
        sample = self.env.observe(rows)
        started = perf_counter()
        images = process_images({k: list(v) for k, v in sample["images"].items()}, first.get("image_format"))
        self.image_s += perf_counter() - started
        commands = self.clock.commands
        cache = {}

        def history(buffer, base, offsets, row):
            times = tuple(max(self.boundary[row], base + dt) for dt in offsets)
            key = buffer, times
            if key not in cache:
                cache[key] = np.stack([buffer.lookup_nearest(t)[1] for t in times], axis=1)
            return cache[key][row]

        observations = []
        for pos, row in enumerate(rows):
            req = requests[row]
            obs = {"slave_state": history(self.slave, now, req["slave_state_ts"], row),
                   "images": {k: v[pos:pos+1] for k, v in images.items()}}
            if "master_state_ts" in req:
                base = min(now, commands.latest_ts())
                obs["master_state"] = history(commands, base, req["master_state_ts"], row)
            observations.append(obs)
        return {"rows": rows, "observations": observations, "time_s": now}

    def handle_execute_batch(self, request):
        rows, arms = request["rows"], np.asarray(request["arms"], dtype=np.float32)
        failed = list(request.get("failed_rows", []))
        if rows:
            valid = np.isfinite(arms).all(axis=(1, 2))
            if not valid.all():
                failed.extend(np.asarray(rows)[~valid].tolist())
                rows, arms = np.asarray(rows)[valid].tolist(), arms[valid]
        if failed:
            self.env.fail(failed, "Policy produced non-finite actions")
            self.active.difference_update(failed)
        if not rows:
            self.clock.clear()
            return {"active": sorted(self.active), "time_s": self.clock.time}
        batch = np.broadcast_to(self.clock.target, (arms.shape[1], *self.clock.target.shape)).copy()
        batch[:, rows] = arms.transpose(1, 0, 2)
        anchor = self.clock.finish_inference(self._step) if self.clock.inference_pending else None
        if self.active:
            self.clock.enqueue(batch, anchor=anchor)
        return {"active": sorted(self.active), "time_s": self.clock.time}

    def handle_episode_result(self, request):
        return {"results": self.env.result(request["rows"]), "time_s": self.clock.time,
                "boundary": self.clock.tick % self.substeps == 0, "ready": not self.clock.pending}

    def handle_expert_takeover(self, request):
        rows = request["rows"]
        self.env.expert_takeover(rows, request["step"])
        self.experts.update(rows)
        if self.active <= self.experts:
            self.clock.clear()

    def handle_release(self, request):
        rows = request["rows"]
        self.env.release(rows)
        self.boundary[rows] = self.clock.time
        self.experts.difference_update(rows)

    def shutdown(self):
        self.env.close()
