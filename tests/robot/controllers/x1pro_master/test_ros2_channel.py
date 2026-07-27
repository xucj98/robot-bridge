"""Unit tests for the persistent ROS2 switch channel.

Uses a plain local ``bash`` instead of ``docker exec`` — the channel
is command-agnostic, so the process-management contract (spawn once,
respawn on death, no zombies) is fully testable locally.
"""

import pytest

from robot_bridge.robot.controllers.x1pro_master.ros2_channel import (
    Ros2ChannelError,
    Ros2SwitchChannel,
)


def make_channel(setup_cmd="true", **kw):
    return Ros2SwitchChannel(
        command=["bash"], setup_cmd=setup_cmd,
        spawn_timeout=10.0, call_timeout=5.0, **kw,
    )


def test_run_returns_output():
    ch = make_channel()
    try:
        out = ch.run("echo hello; echo status=1")
        assert "hello" in out
        assert "status=1" in out
    finally:
        ch.close()


def test_reuses_one_process_across_calls():
    ch = make_channel()
    try:
        ch.run("echo a")
        pid1 = ch._proc.pid
        ch.run("echo b")
        assert ch._proc.pid == pid1
    finally:
        ch.close()


def test_nonzero_exit_raises_after_retry():
    ch = make_channel()
    try:
        with pytest.raises(Ros2ChannelError):
            ch.run("exit_code_probe() { return 3; }; exit_code_probe")
    finally:
        ch.close()


def test_respawns_after_shell_death():
    ch = make_channel()
    try:
        ch.run("echo warm")
        proc = ch._proc
        proc.kill()  # simulate container / docker daemon restart
        proc.wait(timeout=5)
        out = ch.run("echo revived; echo status=1")
        assert "revived" in out
        assert ch._proc.pid != proc.pid
    finally:
        ch.close()


def test_read_timeout_raises():
    ch = make_channel()
    ch._call_timeout = 0.3
    try:
        with pytest.raises(Ros2ChannelError):
            ch.run("sleep 5")
    finally:
        ch.close()


def test_setup_failure_raises_and_reaps():
    ch = make_channel(setup_cmd="false")
    with pytest.raises(Ros2ChannelError):
        ch.ensure()
    assert ch._proc is None  # failed spawn fully torn down


def test_close_reaps_child():
    ch = make_channel()
    ch.run("echo x")
    proc = ch._proc
    ch.close()
    assert ch._proc is None
    assert proc.poll() is not None  # reaped, no zombie
    ch.close()  # idempotent
