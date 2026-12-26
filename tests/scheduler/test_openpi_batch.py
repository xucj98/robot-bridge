"""Exercise both WebSocket services and replacement rows without Isaac or a model."""

import socket
from threading import Thread

import numpy as np
import pytest

from robot_bridge.evaluation import run_scheduler
from robot_bridge.policy.server import create_policy_server
from robot_bridge.robot.controllers.x1pro.helpers import state_from_transforms, transforms_from_action


class FakeEnv:
    control_hz = 25

    def __init__(self, count, replace=False):
        self.count = count
        self.pose = np.tile(np.eye(4), (count, 2, 1, 1))
        self.gripper = np.zeros((count, 2))
        self.ticks = 0
        self.experts = {}
        self.released = {}
        self.commands = []
        self.errors = {}
        self.replace = replace
        self.keys = dict(enumerate(range(count)))
        self.live = set(self.keys)

    def entry(self, i):
        key = self.keys[i]
        return {"row": i, "key": str(key), "instruction": f"move {key}", "history": np.full((3, 2, 7), key + 0.25)}

    def reset(self, *, start_period_ticks, start_phase_ticks):
        self.start_grid = (start_period_ticks, start_phase_ticks)
        return [self.entry(i) for i in self.keys]

    def observe(self, rows):
        frame = np.zeros((len(rows), 8, 8, 3), np.uint8)
        return {"images": dict.fromkeys(("face_view", "left_wrist_view", "right_wrist_view"), frame)}

    def command(self, rows, pose, gripper):
        assert not self.experts.keys() & set(rows)
        assert set(rows) <= self.live
        self.commands.append((self.ticks, rows))
        self.pose[rows], self.gripper[rows] = pose, gripper

    def step(self):
        self.ticks += 1
        started = []
        for event in self.experts.values():
            if self.ticks == 60:
                event.update(status="success", end_s=self.ticks * 0.004)
        finished = [r for r in self.live if r in self.errors or self.ticks == 540]
        if self.replace and self.ticks == 30:
            finished.append(0)
        self.live.difference_update(finished)
        if self.replace and self.ticks == 90:
            self.keys[0] = self.count
            self.pose[0] = np.eye(4)
            self.live.add(0)
            started.append(self.entry(0))
        return {
            "tick": self.ticks,
            "pose": self.pose,
            "gripper": self.gripper,
            "finished": finished,
            "started": started,
            "done": not self.live,
        }

    def result(self, rows):
        return [
            {
                "row": i,
                "key": str(self.keys[i]),
                "time_s": self.ticks * 0.004,
                "since_s": 0.0,
                "expert": self.experts.get(i),
                "step": None if i in self.released else 1,
                "error": self.errors.get(i),
            }
            for i in rows
        ]

    def fail(self, rows, reason):
        self.errors.update(dict.fromkeys(rows, reason))

    def expert_takeover(self, rows):
        for i in rows:
            self.experts[i] = {"step": 1, "status": "running", "start_s": self.ticks * 0.004}

    def release(self, rows):
        for i in rows:
            self.released[i] = self.experts.pop(i)


class Policy:
    def __init__(self, bad=(), *, hz=12.5):
        self.hz = hz
        self.bad = bad
        self.observations = {}
        self.batch_sizes = []

    def get_metadata(self):
        return {
            "mode": "sm2sm",
            "state_history_size": 3,
            "state_future_size": 3,
            "state_step": 1,
            "policy_hz": self.hz,
            "action_horizon": 20,
            "action_dim": 28,
            "random_drop_master": 0.1,
        }

    def infer_batch(self, observations):
        self.batch_sizes.append(len(observations))
        result = np.zeros((len(observations), 20, 28), np.float32)
        for i, obs in enumerate(observations):
            key = int(obs["prompt"].split()[1])
            self.observations.setdefault(key, []).append(obs["state"])
            result[i, :, 14] = key + 1
            if key in self.bad:
                result[i, 0, 17] = np.nan
        return result


def run(policy, env, takeover=None, *, batch_size=2, capture=None, record=None):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    server = create_policy_server(policy, "127.0.0.1", port)
    thread = Thread(target=server.serve_forever)
    thread.start()
    results = []
    try:
        run_scheduler(
            env,
            f"ws://127.0.0.1:{port}",
            physics_dt=0.004,
            on_result=results.append,
            batch_size=batch_size,
            execution={"move_steps": 15, "latency_steps": 4},
            takeover=takeover,
            capture=capture,
            record=record,
        )
    finally:
        server.shutdown()
        thread.join()
    return results


@pytest.mark.parametrize("hz, expected", [(12.5, 300), (20, 750), (25, 150), (30, 250)])
def test_replacements_align_whole_command_chunks_to_control_ticks(hz, expected):
    env = FakeEnv(1)
    (result,) = run(Policy(hz=hz), env)
    assert env.start_grid == (expected, 0)
    assert result["inferences"] > 1


def test_arm_conversion():
    actions = np.random.default_rng(5).uniform(-1.0, 1.0, size=(7, 14)).astype(np.float32)
    np.testing.assert_allclose(state_from_transforms(*transforms_from_action(actions)), actions, atol=1e-7)


@pytest.mark.parametrize("limit, expected", [(24, 3), (2, 2)])
def test_batch_padding_is_bounded_by_local_rows_and_configured_limit(limit, expected):
    policy = Policy()
    results = run(policy, FakeEnv(3, replace=True), batch_size=limit)
    assert len(results) == 4
    assert set(policy.batch_sizes) == {expected}


def test_mixed_replacements_use_their_own_prompt_and_history():
    env, policy = FakeEnv(3, replace=True), Policy()
    results = run(policy, env)
    assert sorted(r["key"] for r in results) == ["0", "1", "2", "3"]
    assert results[0]["key"] == "0" and results[0]["inferences"] == 1
    for key, states in policy.observations.items():
        np.testing.assert_array_equal(states[0][:3, :14], key + 0.25)
        np.testing.assert_array_equal(states[0][:, -1], 1.0)
    np.testing.assert_array_equal(policy.observations[1][-1][:, 14], 2.0)
    np.testing.assert_allclose(env.pose[:, 0, 0, 3], [4, 2, 3])
    assert env.commands[0][0] == 0


def test_inline_expert_releases_to_a_fresh_context():
    env = FakeEnv(3)
    results = run(Policy(), env, {"mode": "inline", "after_sim_seconds": 0.08})
    assert sorted(env.released) == [0, 1, 2]
    assert all(r["takeovers"][0]["start_s"] == 0.08 for r in results)
    assert all(not (20 <= tick < 60) for tick, rows in env.commands)


@pytest.mark.parametrize("count,bad", [(1, {0}), (3, {1})])
def test_nonfinite_predictions_stop_only_failed_rows(count, bad):
    env = FakeEnv(count)
    results = run(Policy(bad), env)
    assert len(results) == count
    assert {r["row"] for r in results if r["error"]} == bad
    assert all(bad.isdisjoint(rows) for _, rows in env.commands)
    assert all(r["inferences"] == 1 if r["error"] else r["inferences"] > 1 for r in results)


def test_capture_tracks_episode_replacements_and_never_observes_padding():
    frames = []

    def capture(key, images, fps):
        assert set(images) == {"face_view", "left_wrist_view", "right_wrist_view"}
        assert all(len(v) == 1 and v[0].startswith(b"\xff\xd8") for v in images.values())
        assert fps == 12.5 / 15
        frames.append(key)

    env = FakeEnv(3, replace=True)
    other = FakeEnv(3, replace=True)
    result = run(Policy(), env, capture=capture)
    assert result == run(Policy(), other)
    assert env.commands == other.commands
    assert len(frames) == sum(r["inferences"] for r in result)
    assert all(frames.count(r["key"]) == r["inferences"] for r in result)
    assert frames.count("0") == 1 and frames.count("3") > 1


@pytest.mark.parametrize("hz", [12.5, 20, 25, 30])
@pytest.mark.parametrize("latency", [0, 1, 4])
def test_chunk_time_never_accumulates_rounding_error(hz, latency):
    from robot_bridge.robot.controllers.table1000.clock import CommandClock

    clock = CommandClock(0.004, 25, np.zeros(14), None, 1 / hz, hz, latency)
    for chunk in range(8):
        assert clock.ready
        times = (15 * chunk + np.arange(1, 16)) / hz
        actions = np.zeros((15, 14))
        actions[:, 0] = times
        clock.enqueue(actions)
        while not clock.ready:
            tick = clock.tick
            command = clock.advance()
            if tick % 10 == 0:
                assert command[0] == pytest.approx((tick + 10) * 0.004)
            else:
                assert command is None
        due = ((chunk + 1) * 15 - latency) / hz
        assert due - 1e-9 <= clock.time < due + 0.004
        if hz == 12.5:
            assert clock.tick == (15 - latency) * 20 + chunk * 300


def test_recording_keeps_original_inputs_raw_actions_and_commanded_arms_without_images():
    env = FakeEnv(3, replace=True)
    snapshots, commands = [], []

    def record(rows, name, fields, metadata=None):
        if name == "policy":
            assert set(fields) == {"prompt", "state", "actions"}
            assert metadata["policy_hz"] == 12.5
            assert fields["actions"].shape == (len(rows), 20, 28)
            for index, row in enumerate(rows):
                key = env.keys[row]
                assert fields["prompt"][index] == f"move {key}".encode()
                assert fields["actions"][index, 0, 14] == key + 1
                snapshots.append(key)
        else:
            assert name == "commands" and env.ticks % 10 == 0
            np.testing.assert_allclose(fields["master_left_position"], env.pose[rows, 0, :3, 3])
            commands.append((env.ticks, rows))

    results = run(Policy(), env, record=record)
    assert commands == env.commands
    assert len(snapshots) == sum(x["inferences"] for x in results)


def test_inference_in_the_middle_of_an_interval_cannot_trigger_takeover():
    env = FakeEnv(1)
    results = run(Policy(hz=20), env, {"mode": "inline", "after_sim_seconds": 0.55})
    assert results[0]["takeovers"][0]["start_s"] == pytest.approx(0.56)
    assert env.commands[-1][0] == 130
