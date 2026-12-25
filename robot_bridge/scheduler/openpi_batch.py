"""Synchronous waves of independent OpenPI rows over two server connections."""

from collections import defaultdict
from time import perf_counter

import numpy as np

from robot_bridge.scheduler.base import SchedulerBase
from robot_bridge.scheduler.openpi import OpenPiRow


def _call(client, cmd, **fields):
    result = client.call({"cmd": cmd, **fields})
    if result["status"] != "ok":
        raise RuntimeError(f"{cmd}: {result['message']}")
    return result


class OpenPiBatchScheduler(SchedulerBase):
    """Issue synchronized chunks. The scheduler alone decides when to hand off."""

    def __init__(self, policy_url, robot_url, *, batch_size, prompt=None, move_steps=15, control_hz=100.,
                 takeover_rows=(), takeover_at_s=0., takeover_step=1, takeover_timeout_s=None):
        super().__init__(policy_url, robot_url, rpc_timeout=600.)
        self.batch_size = batch_size
        self.move_steps = move_steps
        self.control_hz = control_hz
        self.prompt = prompt
        self.force = set(takeover_rows)
        self.at_s = takeover_at_s
        self.step = takeover_step
        self.timeouts = takeover_timeout_s
        self.monitor = bool(self.force or self.timeouts)
        self.timing = defaultdict(float)

    def _robot(self, cmd, **fields):
        start = perf_counter()
        response = _call(self._robot_client, cmd, **fields)
        self.timing["robot_rpc_s"] += perf_counter() - start
        return response

    def _row(self, entry):
        # Monitored episodes yield every expert interval, including during
        # execution of a chunk. No pending overlap may bypass those decisions.
        return OpenPiRow(self._policy_meta, move_steps=self.move_steps, control_hz=self.control_hz,
                         latency_step=0 if self.monitor else 4,
                         prompt=entry["instruction"] if self.prompt is None else self.prompt,
                         image_format={"encoding": "jpeg", "quality": 90})

    def _handoff(self, entries, contexts, state, forced, events):
        start, release = defaultdict(list), []
        for entry, result in zip(entries, state["results"], strict=True):
            row = entry["row"]
            expert = result["expert"]
            if expert:
                if expert["status"] != "running" and (state["ready"] or result["status"] != "running"):
                    if not events[row] or events[row][-1] != expert:
                        events[row].append(expert)
                    if result["status"] == "running":
                        release.append(row)
                        contexts[row] = self._row(entry)
                continue
            if not state["boundary"] or result["status"] != "running":
                continue
            now = state["time_s"]
            step = result["step"]
            if row in forced and now + 1e-9 >= self.at_s:
                forced.remove(row)
                start[self.step].append(row)
            elif step and self.timeouts:
                limit = self.timeouts[0 if len(self.timeouts) == 1 else step - 1]
                if now - result["since_s"] + 1e-9 >= limit:
                    start[step].append(row)
        for step, rows in start.items():
            self._robot("expert_takeover", rows=rows, step=step)
        if release:
            self._robot("release", rows=release)
        return [entry["row"] for entry, result in zip(entries, state["results"], strict=True)
                if result["status"] == "running" and (not result["expert"] or entry["row"] in release)
                and all(entry["row"] not in rows for rows in start.values())]

    def _infer(self, observations):
        actions = []
        for start in range(0, len(observations), self.batch_size):
            batch = observations[start:start + self.batch_size]
            before = perf_counter()
            response = _call(self._policy_client, "infer_batch", observations=batch)
            self.timing["policy_rpc_s"] += perf_counter() - before
            actions.extend(response["actions"])
        return actions

    def _wave(self, entries, capture):
        rows = [e["row"] for e in entries]
        contexts = {e["row"]: self._row(e) for e in entries}
        seeds = {e["row"]: e["seed"] for e in entries}
        events = {r: [] for r in rows}
        calls = dict.fromkeys(rows, 0)
        forced = self.force.copy()
        state = self._robot("episode_result", rows=rows)
        active = rows
        progress = [(perf_counter(), 0.)]
        while active:
            if self.monitor:
                active = self._handoff(entries, contexts, state, forced, events)
                if not any(r["status"] == "running" for r in state["results"]):
                    break
                if not active or not state["ready"]:
                    state = self._robot("advance", rows=rows)
                    active = rows
                    continue
            requests = [contexts[r].build_obs_request() for r in active]
            sample = self._robot("get_obs_batch", rows=active, requests=requests)
            selected, observations = sample["rows"], sample["observations"]
            if not selected:
                break
            inputs = [contexts[r].build_policy_obs(obs) for r, obs in zip(selected, observations, strict=True)]
            predictions = self._infer(inputs)
            accepted, actions, failed = [], [], []
            for r, obs, pred in zip(selected, observations, predictions, strict=True):
                calls[r] += 1
                if capture:
                    capture(seeds[r], obs["images"])
                # Invalid rotations can fail during interpolation, before the RPC.
                if not np.isfinite(pred).all():
                    failed.append(r)
                    continue
                action = contexts[r].build_act_request({"actions": pred}, obs)
                accepted.append(r)
                actions.append(action["actions"]["arms"])
            progress.append((perf_counter(), sample["time_s"]))
            response = self._robot("execute_batch", rows=accepted, arms=np.stack(actions) if actions else [],
                                   failed_rows=failed)
            active = response["active"]
            if self.monitor:
                state = self._robot("advance", rows=rows)
        state = self._robot("episode_result", rows=rows)
        progress.append((perf_counter(), state["time_s"]))
        episodes = []
        for entry, result in zip(entries, state["results"], strict=True):
            r = entry["row"]
            episodes.append({**entry, **result, "inferences": calls[r],
                             "takeover_count": len(events[r]), "takeovers": events[r]})
        return episodes, progress

    def run_batch(self, *, capture=None):
        episodes, progress = [], []
        started = perf_counter()
        try:
            self._robot("configure", control_hz=self.control_hz)
            while True:
                wave = self._robot("reset_episode")
                if not wave["entries"]:
                    break
                results, times = self._wave(wave["entries"], capture)
                episodes.extend(results)
                progress.append(times)
            timing = {**self.timing, **wave["timing"], "wall_s": perf_counter() - started, "progress": progress}
            return {"episodes": episodes, "timing": timing, "policy_metadata": self._policy_meta}
        finally:
            self._robot_client.close()
            self._policy_client.close()
