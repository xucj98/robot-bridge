"""Schedule independent rows, including replacements, over the robot and policy services."""

from fractions import Fraction

import numpy as np

from robot_bridge.scheduler.base import SchedulerBase
from robot_bridge.scheduler.openpi import OpenPiRow


def _call(client, cmd, **fields):
    result = client.call({"cmd": cmd, **fields})
    if result["status"] != "ok":
        raise RuntimeError(f"{cmd}: {result['message']}")
    return result


class OpenPiBatchScheduler(SchedulerBase):
    def __init__(
        self, policy_url, robot_url, *, control_hz, batch_size, move_steps, latency_steps, after_sim_seconds=None
    ):
        super().__init__(policy_url, robot_url, rpc_timeout=600.0)
        self.batch_size = batch_size
        self.move_steps = move_steps
        self.latency = latency_steps
        self.after_sim_seconds = after_sim_seconds
        self.control_hz = control_hz
        if not 0 <= latency_steps < move_steps:
            raise ValueError("latency_steps must be less than move_steps")

    def _robot(self, cmd, **fields):
        return _call(self._robot_client, cmd, **fields)

    def _row(self, entry):
        return OpenPiRow(
            self._policy_meta,
            move_steps=self.move_steps,
            # The robot clock resamples knots across chunk boundaries.
            control_hz=float(self._policy_meta["policy_hz"]),
            latency_step=self.latency,
            prompt=entry["instruction"],
            image_format={"encoding": "jpeg", "quality": 90},
        )

    def _handoff(self, state, entries, contexts):
        start, release = [], []
        for result in state["progress"]:
            row, expert = result["row"], result["expert"]
            if expert:
                if expert["status"] in ("success", "failed"):
                    release.append(row)
                    contexts[row] = self._row(entries[row])
            elif result["step"] and result["time_s"] - result["since_s"] + 1e-9 >= self.after_sim_seconds:
                start.append(row)
        if start:
            self._robot("expert_takeover", rows=start)
        if release:
            self._robot("release", rows=release)
        return [r for r in state["ready"] if r not in start] + release

    def _predict(self, inputs, size):
        for start in range(0, len(inputs), size):
            batch = inputs[start : start + size]
            # Use a fixed compiled shape for the short final batch and asynchronous replacements.
            padded = batch + [batch[-1]] * (size - len(batch))
            response = _call(self._policy_client, "infer_batch", observations=padded)
            yield from response["actions"][: len(batch)]

    def run_batch(self, *, capture=None, record=None):
        """Optionally pass the JPEGs already sent for inference, keyed by episode, to capture."""
        try:
            meta = self._policy_meta
            hz = float(meta["policy_hz"])
            chunk = self.move_steps * Fraction(str(self.control_hz)) / Fraction(str(hz))
            self._robot("configure", control_hz=self.control_hz)
            state = self._robot(
                "reset_episode",
                sample_period=meta["state_step"] / hz,
                # Initial and replacement rows both request their second chunk after
                # move_steps - latency steps. Starting at phase zero aligns those requests.
                start_period=chunk.numerator,
                policy_hz=hz,
                latency=self.latency,
                monitor=self.after_sim_seconds is not None,
            )
            # One scheduler sees only its own robot rows, even when several share a policy server.
            size = min(self.batch_size, len(state["entries"]))
            entries, contexts = {}, {}
            while not state["done"]:
                for entry in state["entries"]:
                    row = entry["row"]
                    entries[row], contexts[row] = entry, self._row(entry)
                ready = (
                    self._handoff(state, entries, contexts) if self.after_sim_seconds is not None else state["ready"]
                )
                accepted, actions, failed = [], [], []
                if ready:
                    requests = [contexts[r].build_obs_request() for r in ready]
                    obs = self._robot("get_obs_batch", rows=ready, requests=requests)["observations"]
                    inputs = [contexts[r].build_policy_obs(o) for r, o in zip(ready, obs, strict=True)]
                    predictions = list(self._predict(inputs, size))
                    if record is not None:
                        record(
                            ready,
                            "policy",
                            {
                                "state": np.stack([x["state"] for x in inputs]),
                                "actions": np.stack(predictions),
                                "prompt": np.asarray([x["prompt"].encode() for x in inputs]),
                            },
                            meta,
                        )
                    for r, pred, o in zip(ready, predictions, obs, strict=True):
                        if capture is not None:
                            capture(entries[r]["key"], o["images"], hz / self.move_steps)
                        if not np.isfinite(pred).all():
                            failed.append(r)
                            continue
                        command = contexts[r].build_act_request({"actions": pred}, o)
                        accepted.append(r)
                        actions.append(command["actions"]["arms"])
                state = self._robot(
                    "execute_batch", rows=accepted, arms=np.stack(actions) if actions else [], failed_rows=failed
                )
            return meta
        finally:
            self._robot_client.close()
            self._policy_client.close()
