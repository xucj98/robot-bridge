"""Exercise the complete wire path without a simulator or a model."""

import socket
from threading import Thread

import numpy as np
import pytest

from robot_bridge.policy.server import create_policy_server
from robot_bridge.robot.controllers.table1000.controller import Table1000Controller
from robot_bridge.robot.controllers.x1pro.helpers import state_from_transforms, transforms_from_action
from robot_bridge.robot.server import create_robot_server
from robot_bridge.scheduler.openpi_batch import OpenPiBatchScheduler


class FakeEnv:
    def __init__(self, count):
        self.count = count
        self.timing = {}
        self.pose = np.tile(np.eye(4), (count, 2, 1, 1))
        self.gripper = np.zeros((count, 2))
        self.ticks = 0
        self.experts = {}
        self.released = {}
        self.commands = []
        self.errors = {}
        self.started = False

    def reset(self):
        if self.started:
            return []
        self.started = True
        return [{"seed": i, "row": i, "instruction": f"move {i}"} for i in range(self.count)]

    def observe(self, rows):
        frame = np.zeros((len(rows), 8, 8, 3), np.uint8)
        return {"images": dict.fromkeys(("face_view", "left_wrist_view", "right_wrist_view"), frame)}

    def command(self, rows, pose, gripper):
        assert not self.experts.keys() & set(rows)
        self.commands.append((self.ticks, rows))
        self.pose[rows], self.gripper[rows] = pose, gripper

    def step(self):
        self.ticks += 1
        for event in self.experts.values():
            if event["status"] == "running" and self.ticks == 60:
                event.update(status="success", end_s=self.ticks * .004)
        return {"pose": self.pose, "gripper": self.gripper, "finished": list(range(self.count)) if self.ticks == 350 else []}

    def result(self, rows):
        status = "timeout" if self.ticks >= 350 else "running"
        return [{"status": "error" if i in self.errors else status, "error": self.errors.get(i),
                 "expert": self.experts.get(i), "step": None if i in self.released else 1, "since_s": 0.}
                for i in rows]

    def fail(self, rows, reason):
        self.errors.update(dict.fromkeys(rows, reason))

    def expert_takeover(self, rows, step):
        for i in rows:
            self.experts[i] = {"step": step, "status": "running", "start_s": self.ticks * .004}

    def release(self, rows):
        for i in rows:
            self.released[i] = self.experts.pop(i)

    def close(self):
        pass


class FakeController(Table1000Controller):
    @staticmethod
    def _open(params):
        return FakeEnv(params["count"]), .004, 10


class Policy:
    def get_metadata(self):
        return {"mode": "sm2sm", "state_history_size": 3, "state_future_size": 3, "state_step": 1, "policy_hz": 20.,
                    "action_horizon": 20, "action_dim": 28, "random_drop_master": .1}

    def infer_batch(self, observations):
        result = np.zeros((len(observations), 20, 28), np.float32)
        for i, obs in enumerate(observations):
            result[i, :, 14] = int(obs["prompt"].split()[1]) + 1
        return result


def test_arm_conversion():
    actions = np.random.default_rng(5).uniform(-1., 1., size=(7, 14)).astype(np.float32)
    np.testing.assert_allclose(state_from_transforms(*transforms_from_action(actions)), actions, atol=1e-7)


def run_servers(policy, count, options):
    controller = FakeController({"count": count})
    with socket.socket() as a, socket.socket() as b:
        for sock in (a, b):
            sock.bind(("127.0.0.1", 0))
        ports = [sock.getsockname()[1] for sock in (a, b)]
    servers = [create_policy_server(policy, "127.0.0.1", ports[0]),
               create_robot_server(controller, "127.0.0.1", ports[1])]
    threads = [Thread(target=s.serve_forever, daemon=True) for s in servers]
    for thread in threads:
        thread.start()
    try:
        scheduler = OpenPiBatchScheduler(*(f"ws://127.0.0.1:{port}" for port in ports), batch_size=2, **options)
        result = scheduler.run_batch()
    finally:
        for server in servers:
            server.shutdown()
        for thread in threads:
            thread.join(timeout=5.)
    return controller, result


@pytest.mark.parametrize("count,options", [
    (1, {}), (3, {"takeover_timeout_s": [.08]}), (3, {"takeover_rows": [1], "takeover_at_s": .08}),
])
def test_batch_servers(count, options):
    controller, result = run_servers(Policy(), count, options)
    assert len(result["episodes"]) == count
    assert all(e["status"] == "timeout" for e in result["episodes"])
    assert controller.env.ticks == 350
    np.testing.assert_allclose(controller.env.pose[:, 0, 0, 3], np.arange(1, count + 1))
    expected = options.get("takeover_rows", range(count) if options else [])
    assert sorted(controller.env.released) == list(expected)
    for i in expected:
        assert result["episodes"][i]["takeovers"] == [{"step": 1, "start_s": .08, "end_s": .24, "status": "success"}]
    if "takeover_rows" in options:
        assert any(20 < tick < 60 and rows == [0, 2] for tick, rows in controller.env.commands)


@pytest.mark.parametrize("count,bad", [(1, {0}), (3, {1})])
def test_nonfinite_predictions_stop_only_failed_rows(count, bad):
    class BadRotation(Policy):
        def infer_batch(self, observations):
            actions = super().infer_batch(observations)
            for i, obs in enumerate(observations):
                if int(obs["prompt"].split()[1]) in bad:
                    actions[i, 0, 17] = np.nan
            return actions

    controller, result = run_servers(BadRotation(), count, {})
    assert len(result["episodes"]) == count
    for row, episode in enumerate(result["episodes"]):
        if row in bad:
            assert episode["status"] == "error" and "non-finite" in episode["error"]
            assert episode["inferences"] == 1
        else:
            assert episode["status"] == "timeout" and episode["inferences"] > 1
            assert controller.env.pose[row, 0, 0, 3] == row + 1
    assert all(bad.isdisjoint(rows) for _, rows in controller.env.commands)


def test_nonfinite_wire_actions_use_original_row_numbers():
    controller = FakeController({"count": 3})
    controller.handle_reset_episode({})
    actions = np.zeros((2, 4, 14))
    actions[0, 1, 0] = np.inf
    response = controller.handle_execute_batch({"rows": [2, 0], "arms": actions})
    assert response["active"] == [0, 1]
    assert set(controller.env.errors) == {2}
