"""Tests for packing a finished episode directory into a .tar.

The real tar runs inside the recorder container, so what is tested here
is the part that can lose data: the shell script's ordering (partial →
rename → rm), and that a failed pack keeps the episode directory
instead of reporting a nonexistent archive.
"""

import subprocess

import pytest

from robot_bridge.robot.controllers.x1pro.controller import X1ProController


def make_controller():
    """A bare controller — archiving needs no state, no SDK, no workers."""
    return X1ProController.__new__(X1ProController)


@pytest.fixture
def run_calls(monkeypatch):
    calls = []

    def fake_run(cmd, **kwargs):
        calls.append((cmd, kwargs))
        return subprocess.CompletedProcess(cmd, 0, stderr=b"")

    monkeypatch.setattr(subprocess, "run", fake_run)
    return calls


def test_archive_returns_tar_path_and_runs_in_container(run_calls):
    c = make_controller()

    tar = c._archive_episode("/home/xr/bagfiles/bags/ep_1")

    assert tar == "/home/xr/bagfiles/bags/ep_1.tar"
    cmd, kwargs = run_calls[0]
    assert cmd[:3] == ["docker", "exec", X1ProController._RECORDER_CONTAINER]
    # No timeout: docker exec can't cancel the container-side tar, so a
    # timeout would report failure while the pack keeps going.
    assert "timeout" not in kwargs
    script = cmd[-1]
    # tar into .partial, rename only on success, then drop the directory —
    # in that order, under `set -e`.
    assert "set -e" in script
    assert script.index("ep_1.tar.partial ep_1") < script.index("mv ep_1.tar.partial")
    assert script.index("mv ep_1.tar.partial") < script.index("rm -rf ep_1")
    assert "cd /home/xr/bagfiles/bags" in script


def test_episode_name_is_quoted(run_calls):
    c = make_controller()

    c._archive_episode("/bags/a b;rm -rf x")

    script = run_calls[0][0][-1]
    assert "'a b;rm -rf x'" in script


def test_failed_pack_returns_none(monkeypatch):
    monkeypatch.setattr(
        subprocess, "run",
        lambda cmd, **kw: subprocess.CompletedProcess(cmd, 2, stderr=b"no space"),
    )

    assert make_controller()._archive_episode("/bags/ep_1") is None


def test_relative_dir_is_rejected(monkeypatch):
    def boom(*a, **kw):  # pragma: no cover - must not be reached
        raise AssertionError("should not exec without a parent directory")

    monkeypatch.setattr(subprocess, "run", boom)

    assert make_controller()._archive_episode("ep_1") is None
