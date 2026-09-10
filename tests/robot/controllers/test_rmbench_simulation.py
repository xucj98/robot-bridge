"""CPU-only coverage for the RMBench worker/proxy boundary."""

import os
import sys

import numpy as np
import pytest

from robot_bridge.robot.controllers.rmbench_sim_worker import RMBenchSimWorker
from robot_bridge.robot.server import create_controller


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
