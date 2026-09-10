"""Asynchronous recording metadata without a robot or policy connection."""
from collections import deque
import threading
from types import SimpleNamespace

import pytest

from robot_bridge.scheduler.base import SchedulerBase


def scheduler(call):
    s = SchedulerBase.__new__(SchedulerBase)
    s._recording = False
    s._recording_lock = threading.RLock()
    s._recording_info = {}
    s._recording_busy = False
    s._recording_history = deque(maxlen=32)
    s._recording_thread = None
    s._person, s._policy_meta = "", {}
    s._robot_client = SimpleNamespace(call=call, close=lambda: None)
    return s


def test_recording_tracks_async_confirmation_and_retains_previous_archive():
    entered, release = threading.Event(), threading.Event()
    calls = []
    def call(req):
        calls.append(req)
        entered.set()
        assert release.wait(3)
        return {"status": "ok", "episode_dir": "/video/episode", "archive": "/video/episode.tar", "duration": 2.5}
    s = scheduler(call)
    start = s._toggle_recording()
    assert entered.wait(1)
    try:
        assert start["recording_info"]["state"] == "starting" and start["recording_info"]["busy"]
        with pytest.raises(RuntimeError, match="still in progress"):
            s._toggle_recording()
    finally:
        release.set()
        s._recording_thread.join(3)
    info = s._recording_snapshot()
    assert info["state"] == "recording" and not info["busy"]
    assert info["started_at"] <= info["start_confirmed_at"]
    assert info["episode_dir"] == "/video/episode"
    stop = s._toggle_recording()
    assert stop["recording"] and stop["recording_info"]["state"] == "stopping"
    s._recording_thread.join(3)
    info = s._recording_snapshot()
    assert not s._is_recording() and info["state"] == "stopped"
    assert info["stopped_at"] <= info["stop_confirmed_at"]
    assert info["archive"] == "/video/episode.tar" and info["duration"] == 2.5
    s._toggle_recording()
    s._recording_thread.join(3)
    assert s._recording_snapshot()["id"] != info["id"]
    history = s._recording_history_snapshot()
    assert history == [{k: v for k, v in info.items() if k != "busy"}]
    history[0]["archive"] = "changed"
    assert s._recording_history_snapshot()[0]["archive"] == "/video/episode.tar"
    assert [c["cmd"] for c in calls] == ["start_recording", "stop_recording", "start_recording"]


def test_failed_start_and_stop_have_recoverable_states():
    responses = iter([{"status": "error", "message": "no disk"},
                      {"status": "ok", "episode_dir": "/video/ok"},
                      {"status": "error", "message": "busy"},
                      {"status": "ok", "episode_dir": "/video/ok", "archive": "/video/ok.tar", "duration": 1}])
    s = scheduler(lambda request: next(responses))
    s._toggle_recording()
    s._recording_thread.join(3)
    assert not s._is_recording() and "no disk" in s._recording_snapshot()["error"]
    assert s._recording_history_snapshot()[0]["state"] == "failed"
    s._toggle_recording()
    s._recording_thread.join(3)
    s._toggle_recording()
    s._recording_thread.join(3)
    info = s._recording_snapshot()
    assert s._is_recording() and info["state"] == "recording" and "stopped_at" not in info
    assert "busy" in info["error"] and not info["busy"]
    s._toggle_recording()
    s._recording_thread.join(3)
    assert not s._is_recording() and not s._recording_snapshot()["error"]


def test_shutdown_waits_for_start_then_stops_once():
    entered, release = threading.Event(), threading.Event()
    calls = []
    def call(req):
        calls.append(req["cmd"])
        if req["cmd"] == "start_recording":
            entered.set()
            assert release.wait(3)
        return {"status": "ok", "duration": 1}
    s = scheduler(call)
    s._stop_control = lambda: None
    s._keyboard = None
    s._policy_client = SimpleNamespace(close=lambda: None)
    s._toggle_recording()
    assert entered.wait(1)
    thread = threading.Thread(target=s._shutdown)
    thread.start()
    release.set()
    thread.join(3)
    assert not thread.is_alive()
    assert calls == ["start_recording", "stop_recording"]
    assert s._recording_snapshot()["state"] == "stopped"
