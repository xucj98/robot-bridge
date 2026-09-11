"""CPU-only coverage for the RMBench worker/proxy boundary."""

import json
import os
import socket
import sys
import threading
import time

import numpy as np
import pytest

from robot_bridge.benchmark.runner import BenchmarkRunner, EpisodeFailure, _Supervisor
from robot_bridge.robot.controllers.rmbench_sim_worker import RMBenchSimWorker
from robot_bridge.robot.server import create_controller, create_robot_server
from robot_bridge.transport import WebSocketClient


class _Pipe:
    def close(self):
        self.closed = True


class _Video:
    def __init__(self):
        self.stdin = _Pipe()

    def wait(self):
        return 0


class _Env:
    def __init__(self):
        self.plan_success = True
        self.eval_success = False
        self.step_lim = 9
        self.take_action_cnt = 0
        self.rendered = 0
        self.fast = 0
        self.video_frames = 0
        self.eval_video_ffmpeg = None

    def setup_demo(self, **kwargs):
        self.setup = kwargs

    def set_instruction(self, instruction):
        self.instruction = instruction

    def play_once(self):
        return {"info": {"task_fields": {"kept": True}}}

    def check_success(self):
        return True

    def get_eval_diagnostics(self, success):
        return {"conditions": {"complete": bool(success)}, "metrics": {"episode_length": self.take_action_cnt}}

    def _obs(self, images):
        data = {"joint_action": {"vector": np.arange(14, dtype=np.float32)}}
        if images:
            data["observation"] = {
                name: {"rgb": np.full((2, 3, 3), index, dtype=np.uint8)}
                for index, name in enumerate(("head_camera", "left_camera", "right_camera"))
            }
        return data

    def get_obs(self):
        self.rendered += 1
        return self._obs(images=True)

    def get_obs_fast(self):
        self.fast += 1
        return self._obs(images=False)

    def get_obs_for_policy(self):
        return self.get_obs() if self.eval_video_ffmpeg is not None else self.get_obs_fast()

    def take_action(self, action, action_type):
        assert action_type == "qpos"
        self.take_action_cnt += 1
        if self.eval_video_ffmpeg is not None:
            self.video_frames += 1
        if action[0] == 9:
            self.eval_success = True

    def _set_eval_video_ffmpeg(self, ffmpeg):
        self.eval_video_ffmpeg = ffmpeg

    def _del_eval_video_ffmpeg(self):
        self.eval_video_ffmpeg.stdin.close()
        self.eval_video_ffmpeg.wait()

    def close_env(self, clear_cache=False):
        self.closed = True


class _TestWorker(RMBenchSimWorker):
    def _generate_instruction(self, task, episode_info, args):
        return "test instruction"

    def _build_task_args(self, task, config):
        return {"head_camera_w": 3, "head_camera_h": 2}


def _free_local_port():
    sock = socket.socket()
    try:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
    finally:
        sock.close()


def _wait_for(path, timeout=2.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if path.exists():
            return
        time.sleep(0.01)
    pytest.fail(f"timed out waiting for {path}")


def _delayed_worker_controller(
    tmp_path,
    delay,
    trace_path=None,
    *,
    reset_delay=0.0,
    stale_terminal_during_reset=False,
    status_delay=0.0,
):
    script = tmp_path / "delayed_worker.py"
    script.write_text(
        f'''import json
import os
import sys
import time
from pathlib import Path

from robot_bridge.robot.controllers.rmbench_rpc import read_frame, write_frame

root = Path(os.environ["RB_RMBENCH_ROOT"])
marker = root / "get_obs.started"
reset_marker = root / "reset.started"
status_marker = root / "get_episode_status.started"
methods = root / "worker_methods.log"
trace_path = os.environ.get("RB_RMBENCH_TRACE_PATH")
ready_status = {{"state": "ready", "terminal": False, "success": False,
                "failure_reason": None, "logical_step": 0, "step_limit": 500}}
terminal_status = {{"state": "success", "terminal": True, "success": True,
                   "failure_reason": None, "logical_step": 9, "step_limit": 500}}
episode_status = ready_status
reset_count = 0

def trace(event, **details):
    if trace_path:
        with open(trace_path, "a", encoding="utf-8") as handle:
            handle.write(json.dumps({{"event": event, **details}}) + "\\n")

while True:
    request = read_frame(sys.stdin.buffer)
    method = request["method"]
    trace("worker_request_received", request_id=request["id"], method=method)
    with methods.open("a", encoding="utf-8") as handle:
        handle.write(method + "\\n")
    if method == "get_metadata":
        result = {{"capabilities": {{}}}}
    elif method == "reset":
        reset_count += 1
        if {stale_terminal_during_reset!r} and reset_count == 1:
            episode_status = terminal_status
        else:
            if {reset_delay!r}:
                reset_marker.write_text("started", encoding="utf-8")
                time.sleep({reset_delay!r})
            episode_status = ready_status
        result = {{"accepted": True, "episode_status": episode_status, "diagnostics": {{}}}}
    elif method == "get_obs":
        trace("get_obs_enter", request_id=request["id"], observation_mode="render")
        marker.write_text("started", encoding="utf-8")
        trace("get_obs_render_enter", request_id=request["id"])
        time.sleep({delay!r})
        trace("get_obs_render_return", request_id=request["id"])
        result = {{"episode_status": episode_status, "diagnostics": {{}}, "logical_step": 0}}
        trace("get_obs_return", request_id=request["id"])
    elif method == "get_episode_status":
        if {status_delay!r}:
            status_marker.write_text("started", encoding="utf-8")
            time.sleep({status_delay!r})
        result = episode_status
    elif method == "shutdown":
        result = {{}}
    else:
        raise RuntimeError(method)
    write_frame(sys.stdout.buffer, {{"id": request["id"], "ok": True, "result": result}})
    trace("worker_response_sent", request_id=request["id"], method=method)
    if method == "shutdown":
        break
''',
        encoding="utf-8",
    )
    return create_controller({
        "controller": "rmbench_sim",
        "params": {
            "rmbench_root": str(tmp_path),
            "worker_python": sys.executable,
            "worker_script": str(script),
            "worker_log_path": str(tmp_path / "worker.log"),
            "worker_trace_path": None if trace_path is None else str(trace_path),
            "startup_timeout": 3.0,
            "rpc_timeout": 20.0,
            "shutdown_timeout": 0.2,
        },
    })


def _start_server(controller):
    port = _free_local_port()
    server = create_robot_server(controller, host="127.0.0.1", port=port)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"ws://127.0.0.1:{port}"


def _start_observation(client):
    result = {}

    def call():
        try:
            result["response"] = client.call({"cmd": "get_obs"}, timeout=3.0)
        except Exception as exc:  # noqa: BLE001 - cleanup can surface any transport-close exception.
            result["error"] = exc

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    return thread, result


def _start_reset(client):
    result = {}

    def call():
        try:
            result["response"] = client.call({"cmd": "reset"}, timeout=3.0)
        except Exception as exc:  # noqa: BLE001 - cleanup can surface any transport-close exception.
            result["error"] = exc

    thread = threading.Thread(target=call, daemon=True)
    thread.start()
    return thread, result


def test_worker_queue_early_finish_and_render_rules(tmp_path, monkeypatch):
    envs = []

    def factory(task):
        assert task == "toy_task"
        env = _Env()
        envs.append(env)
        return env

    monkeypatch.setattr(
        "robot_bridge.robot.controllers.rmbench_sim_worker.subprocess.Popen",
        lambda *args, **kwargs: _Video(),
    )
    worker = _TestWorker(env_factory=factory)
    reset = worker.reset("toy_task", {"task_config": "unit", "overrides": {}}, seed=7)
    assert reset["accepted"] and reset["episode_info"]["info"]["task_fields"]["kept"]
    assert len(envs) == 1  # RMBench reuses the probed instance after close_env().
    env = envs[-1]
    assert reset["instruction"] == env.instruction == "test instruction"
    assert reset["task_args"]["head_camera_w"] == 3

    assert worker.get_obs()["qpos"].shape == (14,)
    image_obs = worker.get_obs(image_ts=[0.0])
    assert env.fast == 1 and env.rendered == 1
    assert set(image_obs["images"]) == {"head_camera", "left_camera", "right_camera"}

    worker.execute({"arms": np.array([[1] * 14, [9] + [0] * 13, [3] * 14], np.float32)})
    stepped = worker.get_obs(wait_condition={"action_queue_remaining": 1})
    assert stepped["logical_step"] == 2
    # The second command reaches the task's terminal state, which clears the
    # unexecuted tail; completed work remains explicit.
    assert stepped["execution_progress"] == {"completed": 2, "queued": 0}
    assert stepped["episode_status"]["state"] == "success"
    assert stepped["episode_done"] and stepped["qpos"].shape == (14,)
    assert stepped["episode_status"]["terminal"] and worker.is_idle()

    assert worker.reset(
        "toy_task", {"task_config": "unit", "overrides": {}}, seed=8,
        video={"enabled": True, "output_path": str(tmp_path / "episode.mp4")},
    )["accepted"]
    video_env = envs[-1]
    worker.get_obs()
    assert video_env.rendered == 1
    worker.execute({"arms": np.zeros((1, 14), np.float32)}, blocking=True)
    assert video_env.video_frames == 1
    video = video_env.eval_video_ffmpeg
    worker.execute({"arms": np.array([[9] * 14], np.float32)})
    terminal = worker.get_obs(image_ts=[0.0], wait_condition={"action_queue_remaining": 0})
    assert terminal["episode_done"] and len(terminal["images"]) == 3
    assert video.stdin.closed and video_env.eval_video_ffmpeg is None
    worker.shutdown()


def test_worker_get_obs_emits_render_timeline_stages():
    events = []
    worker = _TestWorker(
        env_factory=lambda task: _Env(),
        trace=lambda event, details: events.append({"event": event, **details}),
    )
    worker.set_trace_request_id(41)
    assert worker.reset("toy_task", {"task_config": "unit", "overrides": {}}, seed=7)["accepted"]

    worker.get_obs(image_ts=[0.0])

    names = [entry["event"] for entry in events]
    assert names.index("get_obs_enter") < names.index("get_obs_render_enter")
    assert names.index("get_obs_render_enter") < names.index("get_obs_render_return")
    assert names.index("get_obs_render_return") < names.index("get_obs_return")
    assert all(entry["request_id"] == 41 for entry in events)
    worker.shutdown()


def test_proxy_uses_ids_and_reaps_a_stuck_worker(tmp_path):
    script = tmp_path / "fake_worker.py"
    script.write_text(
        """import sys, time
from robot_bridge.robot.controllers.rmbench_rpc import read_frame, write_frame
while True:
    request = read_frame(sys.stdin.buffer)
    reply = {\"id\": request[\"id\"], \"ok\": True,
             \"result\": {\"request_id\": request[\"id\"], \"method\": request[\"method\"]}}
    write_frame(sys.stdout.buffer, reply)
    if request[\"method\"] == \"shutdown\":
        while True: time.sleep(1)
""",
        encoding="utf-8",
    )
    controller = create_controller({
        "controller": "rmbench_sim",
        "params": {
            "rmbench_root": str(tmp_path), "worker_python": sys.executable,
            "worker_script": str(script), "worker_log_path": str(tmp_path / "worker.log"),
            "startup_timeout": 5.0, "shutdown_timeout": 0.1,
        },
    })
    proc = controller._proc
    assert controller.get_metadata()["request_id"] == 1
    assert controller.get_episode_status()["request_id"] == 2
    controller.shutdown()
    assert proc is not None and proc.poll() is not None
    with pytest.raises(ProcessLookupError):
        os.kill(proc.pid, 0)


def test_runner_wait_does_not_mislabel_a_slow_real_observation(tmp_path):
    """A status probe must not queue behind an image-bearing worker RPC."""
    trace_path = tmp_path / "worker.trace.jsonl"
    controller = _delayed_worker_controller(tmp_path, delay=0.35, trace_path=trace_path)
    server, server_thread, url = _start_server(controller)
    status_client = WebSocketClient(url=url, timeout=0.2, connect_timeout=3.0)
    observation_client = WebSocketClient(url=url, timeout=3.0, connect_timeout=3.0)
    supervisor = None
    observation_thread = None
    try:
        assert status_client.call({"cmd": "reset"})["status"] == "ok"
        observation_thread, observation = _start_observation(observation_client)
        _wait_for(tmp_path / "get_obs.started")
        probe = status_client.call({"cmd": "get_episode_status"})
        assert probe["worker_state"] == "running"
        assert probe["episode_status_source"] == "cached"
        assert probe["episode_status"]["state"] == "ready"
        timeline = probe["diagnostics"]["bridge_rpc_timeline"]
        assert timeline["worker_trace_path"] == str(trace_path)
        cached = next(item for item in timeline["events"] if item["event"] == "controller_status_cached")
        assert cached["active_rpc"]["method"] == "get_obs"
        assert cached["lock_wait_ms"] == 0.0

        events = []
        supervisor = _Supervisor(
            tmp_path,
            {},
            events.append,
            lambda _note: None,
            lambda role, ordinal: tmp_path / f"{ordinal:03d}-{role}.log",
        )
        scheduler = supervisor.start(
            "scheduler", f"{sys.executable} -c 'import time; time.sleep(10)'", {}
        )
        runner = object.__new__(BenchmarkRunner)
        runner.client = status_client
        runner.supervisor = supervisor
        runner.episode_timeout = 0.1
        runner.poll_interval = 0.01

        with pytest.raises(EpisodeFailure) as failure:
            runner._wait(scheduler)
        assert failure.value.reason == "episode_timeout"
        failure_timeline = failure.value.diagnostics["bridge_rpc_timeline"]
        assert any(item["event"] == "worker_request_sent" and item["method"] == "get_obs"
                   for item in failure_timeline["events"])
        assert failure_timeline["active_rpc"]["method"] == "get_obs"
        assert "get_episode_status" not in (tmp_path / "worker_methods.log").read_text().splitlines()
        assert any(event.get("reason") == "episode_timeout" for event in events)

        observation_thread.join(timeout=2.0)
        assert not observation_thread.is_alive()
        assert observation["response"]["status"] == "ok"
        worker_events = [json.loads(line) for line in trace_path.read_text(encoding="utf-8").splitlines()]
        names = [item["event"] for item in worker_events]
        assert names.index("get_obs_enter") < names.index("get_obs_render_enter")
        assert names.index("get_obs_render_enter") < names.index("get_obs_render_return")
        assert names.index("get_obs_render_return") < names.index("get_obs_return")
    finally:
        if supervisor is not None:
            supervisor.close()
        if observation_thread is not None:
            observation_thread.join(timeout=2.0)
        observation_client.close()
        status_client.close()
        server.shutdown()
        server_thread.join(timeout=2.0)


def test_runner_wait_ignores_cached_terminal_during_another_reset(tmp_path):
    """A cross-client cached terminal cannot finish a runner episode.

    ``BenchmarkRunner._loop`` waits synchronously for its own reset before it
    starts the scheduler.  This is therefore a defensive multi-client API
    boundary, rather than a reconstruction of the historical formal failure.
    """
    trace_path = tmp_path / "worker.trace.jsonl"
    controller = _delayed_worker_controller(
        tmp_path,
        delay=0.01,
        trace_path=trace_path,
        reset_delay=0.35,
        stale_terminal_during_reset=True,
    )
    server, server_thread, url = _start_server(controller)
    status_client = WebSocketClient(url=url, timeout=0.2, connect_timeout=3.0)
    reset_client = WebSocketClient(url=url, timeout=3.0, connect_timeout=3.0)
    supervisor = None
    reset_thread = None
    try:
        first_reset = status_client.call({"cmd": "reset"})
        assert first_reset["status"] == "ok"
        assert first_reset["episode_status"]["terminal"]

        reset_thread, reset = _start_reset(reset_client)
        _wait_for(tmp_path / "reset.started")
        cached = status_client.call({"cmd": "get_episode_status"})
        assert cached["episode_status_source"] == "cached"
        assert cached["episode_status"]["terminal"]

        events = []
        supervisor = _Supervisor(
            tmp_path,
            {},
            events.append,
            lambda _note: None,
            lambda role, ordinal: tmp_path / f"{ordinal:03d}-{role}.log",
        )
        scheduler = supervisor.start(
            "scheduler", f"{sys.executable} -c 'import time; time.sleep(10)'", {}
        )
        runner = object.__new__(BenchmarkRunner)
        runner.client = status_client
        runner.supervisor = supervisor
        runner.episode_timeout = 0.1
        runner.poll_interval = 0.01

        with pytest.raises(EpisodeFailure) as failure:
            runner._wait(scheduler)
        assert failure.value.reason == "episode_timeout"
        assert not any(event.get("reason") == "terminal_scheduler_timeout" for event in events)

        reset_thread.join(timeout=2.0)
        assert not reset_thread.is_alive()
        assert reset["response"]["status"] == "ok"
        assert not reset["response"]["episode_status"]["terminal"]
    finally:
        if supervisor is not None:
            supervisor.close()
        if reset_thread is not None:
            reset_thread.join(timeout=2.0)
        reset_client.close()
        status_client.close()
        server.shutdown()
        server_thread.join(timeout=2.0)


def test_idle_status_probe_timeout_reaps_living_worker(tmp_path, monkeypatch):
    """An idle probe past its fixed health bound is a worker failure."""
    trace_path = tmp_path / "worker.trace.jsonl"
    controller = _delayed_worker_controller(tmp_path, delay=0.01, trace_path=trace_path, status_delay=0.2)
    server, server_thread, url = _start_server(controller)
    client = WebSocketClient(url=url, timeout=1.0, connect_timeout=3.0)
    try:
        assert client.call({"cmd": "reset"})["status"] == "ok"
        proc = controller._proc
        assert proc is not None and proc.poll() is None
        monkeypatch.setattr(
            "robot_bridge.robot.controllers.rmbench_simulation._STATUS_POLL_TIMEOUT",
            0.05,
        )

        response = client.call({"cmd": "get_episode_status"})

        assert (tmp_path / "get_episode_status.started").is_file()
        assert response["status"] == "error"
        assert response["worker_state"] == "lost"
        assert controller._proc is None and proc.poll() is not None
        timeline = response["diagnostics"]["bridge_rpc_timeline"]
        failed = next(item for item in timeline["events"] if item["event"] == "worker_rpc_failed")
        assert failed["method"] == "get_episode_status"
        assert failed["error_type"] == "TimeoutError"
    finally:
        client.close()
        server.shutdown()
        server_thread.join(timeout=2.0)


def test_runner_wait_reports_a_lost_real_worker(tmp_path):
    trace_path = tmp_path / "worker.trace.jsonl"
    controller = _delayed_worker_controller(tmp_path, delay=0.01, trace_path=trace_path)
    server, server_thread, url = _start_server(controller)
    status_client = WebSocketClient(url=url, timeout=0.2, connect_timeout=3.0)
    supervisor = None
    try:
        assert status_client.call({"cmd": "reset"})["status"] == "ok"
        proc = controller._proc
        assert proc is not None
        proc.terminate()
        proc.wait(timeout=2.0)

        events = []
        supervisor = _Supervisor(
            tmp_path,
            {},
            events.append,
            lambda _note: None,
            lambda role, ordinal: tmp_path / f"{ordinal:03d}-{role}.log",
        )
        scheduler = supervisor.start(
            "scheduler", f"{sys.executable} -c 'import time; time.sleep(10)'", {}
        )
        runner = object.__new__(BenchmarkRunner)
        runner.client = status_client
        runner.supervisor = supervisor
        runner.episode_timeout = 1.0
        runner.poll_interval = 0.01

        with pytest.raises(EpisodeFailure) as failure:
            runner._wait(scheduler)
        assert failure.value.reason == "robot_worker_lost"
        assert failure.value.status["state"] == "ready"
        timeline = failure.value.diagnostics["bridge_rpc_timeline"]
        assert timeline["worker_trace_path"] == str(trace_path)
        assert any(item["event"] == "worker_lost" for item in timeline["events"])
        assert any(event.get("reason") == "robot_worker_lost" for event in events)
    finally:
        if supervisor is not None:
            supervisor.close()
        status_client.close()
        server.shutdown()
        server_thread.join(timeout=2.0)


def test_server_shutdown_interrupts_a_slow_worker_rpc(tmp_path):
    controller = _delayed_worker_controller(tmp_path, delay=10.0)
    server, server_thread, url = _start_server(controller)
    client = WebSocketClient(url=url, timeout=3.0, connect_timeout=3.0)
    observation_thread = None
    try:
        assert client.call({"cmd": "reset"})["status"] == "ok"
        observation_thread, _ = _start_observation(client)
        _wait_for(tmp_path / "get_obs.started")
        proc = controller._proc
        assert proc is not None

        started = time.monotonic()
        server.shutdown()
        assert time.monotonic() - started < 2.0

        observation_thread.join(timeout=2.0)
        assert not observation_thread.is_alive()
        assert proc.poll() is not None
        server_thread.join(timeout=2.0)
        assert not server_thread.is_alive()
    finally:
        if observation_thread is not None:
            observation_thread.join(timeout=2.0)
        client.close()
        server.shutdown()
        server_thread.join(timeout=2.0)


def test_seed_reject_is_distinct_from_accepted_reset_failure():
    class _RejectEnv(_Env):
        def __init__(self):
            super().__init__()
            self.plan_success = False

    rejected = _TestWorker(env_factory=lambda task: _RejectEnv())
    response = rejected.reset("toy_task", {"task_config": "unit"}, seed=11)
    assert not response["accepted"]
    assert response["episode_status"]["state"] == "rejected"
    assert response["episode_status"]["failure_reason"] == "seed_preflight_failed"

    class _ActualSetupFails(_Env):
        def __init__(self):
            super().__init__()
            self.setup_calls = 0

        def setup_demo(self, **kwargs):
            self.setup_calls += 1
            if self.setup_calls == 2:
                raise RuntimeError("actual setup failed")
            super().setup_demo(**kwargs)

    failed = _TestWorker(env_factory=lambda task: _ActualSetupFails())
    with pytest.raises(RuntimeError, match="accepted seed could not initialize"):
        failed.reset("toy_task", {"task_config": "unit"}, seed=12)
    status = failed.get_episode_status()
    assert status["state"] == "failed"
    assert status["failure_reason"] == "reset_failed"
    assert failed.failure_context()["diagnostics"]["runtime_error"]["message"] == "actual setup failed"


def test_real_python310_ignores_parent_python_environment(tmp_path, monkeypatch):
    python = os.environ.get("RB_RMBENCH_TEST_PY")
    root = os.environ.get("RB_RMBENCH_TEST_ROOT")
    if not python or not root:
        pytest.skip("requires an independent RMBench Python3.10 profile")
    (tmp_path / "yaml.py").write_text('raise RuntimeError("polluted parent path")')
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    monkeypatch.setenv("PYTHONHOME", str(tmp_path / "invalid-python-home"))
    controller = create_controller({
        "controller": "rmbench_sim",
        "params": {"rmbench_root": root, "worker_python": python,
                   "worker_log_path": str(tmp_path / "worker.log")},
    })
    try:
        runtime = controller.get_metadata()["runtime"]
        assert runtime["python_version"].startswith("3.10.")
        assert runtime["python_executable"] == python
        assert controller.get_episode_status()["terminal"]
    finally:
        controller.shutdown()


@pytest.mark.parametrize("success", [True, False])
def test_video_nonzero_exit_preserves_task_and_final_observation(success):
    worker = _TestWorker(env_factory=lambda task: _Env())
    worker.reset("toy_task", {"task_config": "unit"}, seed=1)
    env = worker._env
    env.step_lim = 1
    # Actual child exits nonzero; the baseline closer discards wait()'s result.
    import subprocess

    child = subprocess.Popen([sys.executable, "-c", "raise SystemExit(7)"], stdin=subprocess.PIPE)
    env._set_eval_video_ffmpeg(child)
    worker.execute({"arms": np.full((1, 14), 9 if success else 0, np.float32)})
    with pytest.raises(RuntimeError, match="ffmpeg exited with code 7"):
        worker.get_obs(image_ts=[0.0], wait_condition={"action_queue_remaining": 0})
    diagnostics = worker.failure_context()["diagnostics"]
    assert diagnostics["conditions"]["complete"] == success
    assert diagnostics["task_episode_status"]["failure_reason"] == (None if success else "step_limit_reached")
    assert diagnostics["video_finalize_error"] == diagnostics["runtime_error"]
    assert worker.get_episode_status()["failure_reason"] == "video_finalize_error"
    final = worker.get_obs(image_ts=[0.0])
    assert final["logical_step"] == 1 and final["episode_done"]
    assert len(final["images"]) == 3 and child.returncode == 7 and child.stdin.closed
    worker.shutdown()
