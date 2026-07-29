"""Tests for the action-source publisher.

The container-side script is out of scope (10 lines of rclpy); what is
tested here is the part that can break silently on the robot: the
heartbeat, the immediate publish on change, respawn after the child
dies, and the no-zombie termination contract.
"""

import subprocess
import threading
import time

import pytest

from robot_bridge.robot.controllers.x1pro.source_publisher import (
    ACTION_SOURCE_TOPIC,
    ActionSourcePublisher,
    spawn_in_container,
)

HZ = 200.0  # 5ms heartbeat keeps the tests fast


class FakeStdin:
    def __init__(self, proc):
        self._proc = proc

    def write(self, data: bytes):
        if self._proc.broken:
            raise BrokenPipeError("child gone")
        with self._proc.lock:
            self._proc.lines.append(data.decode().strip())

    def flush(self):
        pass


class FakeProc:
    """Popen stand-in: records written lines, can die on demand."""

    pid = 4242

    def __init__(self):
        self.lines = []
        self.lock = threading.Lock()
        self.broken = False
        self.killed = False
        self.waited = False
        self.stdin = FakeStdin(self)

    def die(self):
        self.broken = True

    def poll(self):
        return 1 if self.broken else None

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        self.waited = True
        return 0

    def written(self):
        with self.lock:
            return list(self.lines)


def wait_until(predicate, timeout=2.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return False


@pytest.fixture()
def spawned():
    procs = []

    def spawn():
        procs.append(FakeProc())
        return procs[-1]

    yield procs, spawn


def test_heartbeat_publishes_initial_value(spawned):
    procs, spawn = spawned
    pub = ActionSourcePublisher(spawn=spawn, hz=HZ)
    try:
        # the topic must be alive before any scheduler speaks, so
        # ros2 bag record can discover it at recording start
        assert wait_until(lambda: len(procs[0].written()) >= 3)
        assert set(procs[0].written()) == {"unknown"}
        assert len(procs) == 1  # one resident child, not one per publish
    finally:
        pub.close()


def test_set_publishes_immediately(spawned):
    procs, spawn = spawned
    pub = ActionSourcePublisher(spawn=spawn, hz=0.5)  # 2s heartbeat
    try:
        assert wait_until(lambda: procs and procs[0].written())
        pub.set("autonomous")
        # must not wait for the next heartbeat: the transition boundary
        # is the whole point of this telemetry
        assert wait_until(lambda: "autonomous" in procs[0].written(), timeout=0.5)
        assert pub.current() == "autonomous"
    finally:
        pub.close()


def test_rejects_unknown_source(spawned):
    _, spawn = spawned
    pub = ActionSourcePublisher(spawn=spawn, hz=HZ)
    try:
        with pytest.raises(ValueError):
            pub.set("manual")
        assert pub.current() == "unknown"
    finally:
        pub.close()


def test_respawns_after_child_dies(spawned):
    procs, spawn = spawned
    pub = ActionSourcePublisher(spawn=spawn, hz=HZ)
    try:
        assert wait_until(lambda: procs and procs[0].written())
        pub.set("teleop")
        assert wait_until(lambda: "teleop" in procs[0].written())

        procs[0].die()  # container restart, docker daemon bounce, ...
        assert wait_until(lambda: len(procs) == 2)
        assert procs[0].killed and procs[0].waited  # reaped, no zombie
        # the current value carries over to the new child
        assert wait_until(lambda: "teleop" in procs[1].written())
    finally:
        pub.close()


def test_spawn_failure_does_not_kill_the_publisher(spawned):
    procs, ok_spawn = spawned
    fail = {"on": True}

    def spawn():
        if fail["on"]:
            raise OSError("docker: no such container")
        return ok_spawn()

    pub = ActionSourcePublisher(spawn=spawn, hz=HZ)
    try:
        time.sleep(0.05)  # several failing heartbeats
        assert pub.current() == "unknown"  # alive, just not publishing
        fail["on"] = False
        assert wait_until(lambda: procs and procs[0].written())
    finally:
        pub.close()


def test_close_reaps_the_child(spawned):
    procs, spawn = spawned
    pub = ActionSourcePublisher(spawn=spawn, hz=HZ)
    assert wait_until(lambda: procs and procs[0].written())
    pub.close()

    assert procs[0].killed and procs[0].waited
    pub.close()  # idempotent


def test_spawn_command_shape(monkeypatch):
    """The container command must survive quoting: the script is passed
    inline, and it contains quotes and newlines."""
    captured = {}

    def fake_popen(argv, **kwargs):
        captured["argv"] = argv
        captured["kwargs"] = kwargs
        return "proc"

    monkeypatch.setattr(subprocess, "Popen", fake_popen)
    assert spawn_in_container("recorder-1") == "proc"

    argv = captured["argv"]
    assert argv[:5] == ["docker", "exec", "-i", "recorder-1", "bash"]
    assert argv[5] == "-c"
    assert ACTION_SOURCE_TOPIC in argv[6]
    assert "python3 -u -c" in argv[6]
    assert captured["kwargs"]["stdin"] is subprocess.PIPE

    # single-quoted script: no unescaped quote may end it early
    script = argv[6].split("python3 -u -c ", 1)[1]
    assert script.startswith("'") and script.endswith("'")
    assert "'" not in script[1:-1]
