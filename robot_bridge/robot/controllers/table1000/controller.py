"""Table-1000 scene 000010 behind the X1Pro observation and action contract."""

import logging
import math
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.spatial.transform import Rotation

from ....utils.image import process_images
from ..base import RobotControllerBase
from ..x1pro.buffers import TimestampedBuffer
from .clock import CommandClock
from .frames import gripper_gap, sdk_state, tcp_delta
from .owner import OwnerThread
from .task import DRAWER_ORDERS, DrawerGoal

logger = logging.getLogger(__name__)
ARMS = ("left", "right")
CAMERAS = ("face_view", "left_wrist_view", "right_wrist_view")
VIDEO_FPS = 25


class Table1000Controller(RobotControllerBase):
    """Absolute X1Pro pose targets, with a deterministic fixed-latency pipeline."""

    def __init__(self, config):
        super().__init__(config)
        from table_1000.robots.preview import link_poses
        from table_1000.robots.spec import built_spec
        from table_1000.scenes import ROOT, load, robot_config
        from table_1000.sim.isaaclab.app import start_app
        from table_1000.sim.isaaclab.render import RT2_ARGS, configure

        self.root = root = Path(config.get("root", ROOT)).resolve()
        self.assets = Path(config.get("assets", root / "assets")).resolve()
        self.scene = load("000010", root=root)
        robot = self.scene.ROBOTS["x1pro"]
        robot["locked"] = ["base", "lift", "head"]
        robot["joints"] = robot["joints"] | config.get("fixed_joints", {})
        self.spec = built_spec(self.assets / robot_config(self.scene, "x1pro")["asset"])
        _, zero = link_poses(self.spec.urdf, {})
        self.mount_to_zero = {}
        self.link_to_tcp = {}
        for side in ARMS:
            arm = self.spec.arms[side]
            self.mount_to_zero[side] = np.linalg.solve(zero[arm.mount], zero[arm.tcp[0]])
            offset = np.eye(4)
            offset[:3, 3] = arm.tcp[1]
            offset[:3, :3] = Rotation.from_euler("xyz", arm.tcp_rpy).as_matrix()
            self.link_to_tcp[side] = offset

        self.owner = OwnerThread()
        self.history_size = int(config.get("history_size", 1000))
        self.image_history_size = int(config.get("image_history_size", 32))
        self.layout = int(config.get("layout", 0))
        self.seed = int(config.get("seed", 0))
        self.order = int(config.get("drawer_order", 0))
        self.timeout = float(config.get("timeout_s", 180))
        self.video_view = self.scene.IMAGE_VIEW
        self.video = None
        self.video_path = None
        self.result = None
        self.clock = None
        device = config.get("device", "cpu")
        gpu = int(config.get("gpu", os.environ.get("CUDA_VISIBLE_DEVICES", "0")))
        self.app = start_app(gpu=gpu, device=device, extra_args=RT2_ARGS)
        try:
            from table_1000.sim.isaaclab.env import RobotEnv

            configure()
            self.env = RobotEnv(
                self.scene, self.spec, self.assets, root=root, device=device,
                modes=dict.fromkeys(ARMS, "ee_delta"),
                cameras={name: self.spec.cameras[name] for name in CAMERAS},
                views={self.video_view: self.scene.VIEWS[self.video_view]},
            )
            self.physics_dt = self.env.env.physics_dt
            self.initial_decimation = self.env.env.cfg.decimation
            self.video_ticks = round(1 / (VIDEO_FPS * self.physics_dt))
        except BaseException:
            self.app.close(exit_code=1)
            raise

    def serve(self, serve, stop):
        self.owner.serve(serve, stop)

    def dispatch_request(self, handler, request):
        return self.owner.call(handler, request)

    def handle_configure(self, request):
        rate = request.get("control_hz")
        if rate is not None and (not math.isfinite(float(rate)) or float(rate) <= 0):
            raise ValueError("Expected a positive finite control_hz")
        if rate is not None and self.clock is not None and float(rate) != self.control_hz:
            raise ValueError("Set control_hz before resetting the first episode")
        return super().handle_configure(request)

    def _reset(self, video_path=None):
        from table_1000.scenes.initial import initial_state

        self._close_video()
        self.clock = None
        self.result = None
        arrange = self.scene.LAYOUTS[self.layout]["arrange"] if self.layout else None
        # Initial settling uses the scene's ordinary 25 Hz environment interface.
        self.env.env.cfg.decimation = self.initial_decimation
        _, initial = initial_state(self.env, self.scene, self.assets, self.seed, initialize=arrange, layout_id=self.layout)
        # PhysX is stepped once per Lab action so SDK commands keep their 100 Hz timestamps.
        self.env.env.cfg.decimation = 1
        self.world_zero = {
            side: self.env.link_pose(self.spec.arms[side].mount)[0] @ self.mount_to_zero[side] for side in ARMS
        }
        self.base_start = self.env.obs["agent"]["base_pose"][0].copy()
        self.body_joints = (*self.spec.lift, *self.spec.head)
        self.body_start = self.env.qpos(self.body_joints)[0].copy()
        self.max_base_drift = np.zeros(3)
        self.max_body_drift = np.zeros(len(self.body_joints))
        self.goal = DrawerGoal(self.env, self.scene, self.assets, self.order, root=self.root)
        self.timeout_ticks = math.ceil(self.timeout / self.physics_dt)
        self.physics_origin = self.env.env.sim.get_physics_step_count()
        self.initial_attempt = initial["attempt"]
        self.images = TimestampedBuffer(self.image_history_size)
        self.slave = TimestampedBuffer(self.history_size)
        state = self._state()
        self.slave.append(0.0, state)
        self.clock = CommandClock(self.physics_dt, self.control_hz, state, self.history_size)
        self.video_path = Path(video_path) if video_path else None
        self.video_frame = 0
        if self.video_path:
            self.video_path.parent.mkdir(parents=True, exist_ok=True)
            self.video = TemporaryDirectory(prefix="frames-", dir=self.video_path.parent)
            self._capture_video()
        self._finish_if_done()
        logger.info("Reset seed=%d layout=%d order=%d attempt=%d", self.seed, self.layout, self.order, self.initial_attempt)

    def _state(self):
        states = []
        for side in ARMS:
            arm = self.spec.arms[side]
            gap = float(arm.gap(self.env.qpos(arm.fingers)[0]))
            world_link = self.env.link_pose(arm.tcp[0])[0]
            states.append(sdk_state(self.world_zero[side], world_link, gap))
        return np.concatenate(states).astype(np.float32)

    def _step(self, target):
        # The mobile articulation root is at world origin. Virtual joints place its chassis.
        action = {}
        for side, command in zip(ARMS, target.reshape(2, 7)):
            current = self.env.obs["agent"]["tcp"][side][0]
            action[side] = tcp_delta(command, self.world_zero[side], self.link_to_tcp[side], current)
            action[f"{side}_gripper"] = [gripper_gap(command[6], self.spec.arms[side].max_gap)]
        self.env.step(action)
        self.slave.append(self.clock.time, self._state())
        base = self.env.obs["agent"]["base_pose"][0]
        body = self.env.qpos(self.body_joints)[0]
        np.maximum(self.max_base_drift, abs(base - self.base_start), out=self.max_base_drift)
        np.maximum(self.max_body_drift, abs(body - self.body_start), out=self.max_body_drift)
        if self.video is not None and self.clock.tick % self.video_ticks == 0:
            self._capture_video()
        return not self._finish_if_done()

    def _capture_video(self):
        from PIL import Image
        from table_1000.sim.isaaclab.video import save_frame

        image = self.env.render([self.video_view])[self.video_view]["rgb"][0]
        save_frame(Image.fromarray(image), Path(self.video.name) / f"{self.video_frame:05d}.jpg")
        self.video_frame += 1

    def _close_video(self, encode=False):
        if self.video is not None:
            from table_1000.sim.isaaclab.video import encode as encode_video

            try:
                if encode:
                    encode_video(self.video.name, VIDEO_FPS, self.video_path)
            finally:
                self.video.cleanup()
                self.video = None

    def _finish_if_done(self):
        expired = self.clock.tick >= self.timeout_ticks
        if not expired and self.clock.tick % self.video_ticks:
            return False
        success = self.goal.passed()
        if not success and not expired:
            return False
        physics_steps = self.env.env.sim.get_physics_step_count() - self.physics_origin
        if physics_steps != self.clock.tick:
            raise RuntimeError(f"Physics advanced {physics_steps} steps for {self.clock.tick} clock ticks")
        self.clock.clear()
        if self.video is not None and self.clock.tick % self.video_ticks:
            self._capture_video()
        self._close_video(encode=True)
        self.result = {
            "status": "success" if success else "timeout",
            "seed": self.seed, "layout": self.layout, "drawer_order": self.order,
            "physics_steps": physics_steps, "sim_time_s": self.clock.time,
            "initial_attempt": self.initial_attempt, "drawers": self.goal.details(),
            "max_base_drift_xy_yaw": self.max_base_drift.tolist(),
            "max_fixed_joint_drift": dict(zip(self.body_joints, self.max_body_drift.tolist())),
            "video": str(self.video_path) if self.video_path else None,
        }
        logger.info("Episode %s seed=%d sim_time=%.3f", self.result["status"], self.seed, self.clock.time)
        return True

    def get_obs(self, slave_state_ts=None, master_state_ts=None, image_ts=None, image_format=None, wait_condition=None):
        if self.clock is None:
            self._reset()
        if wait_condition is not None and self.result is None:
            self.clock.advance(int(wait_condition["action_queue_remaining"]), self._step)
            self.clock.inference_pending = self.result is None
        time = self.clock.time
        obs = {}
        if slave_state_ts is not None:
            obs["slave_state"] = np.stack([self.slave.lookup_nearest(time + dt)[1] for dt in slave_state_ts])
        if master_state_ts is not None:
            master_time = min(time, self.clock.commands.latest_ts())
            obs["master_state"] = np.stack([
                self.clock.commands.lookup_nearest(master_time + dt)[1] for dt in master_state_ts
            ])
        if image_ts is not None:
            if self.images.latest_ts() != time:
                frames = self.env.images(CAMERAS)["images"]
                self.images.append(time, {name: frames[name][0] for name in CAMERAS})
            samples = [self.images.lookup_nearest(time + dt)[1] for dt in image_ts]
            obs["images"] = process_images({name: [frame[name] for frame in samples] for name in CAMERAS}, image_format)
        return obs

    def execute(self, actions, blocking=False):
        if self.clock is None:
            self._reset()
        if self.result is not None:
            return
        arms = np.asarray(actions["arms"], dtype=np.float32)
        if arms.ndim != 2 or arms.shape[1] != 14 or not len(arms) or not np.isfinite(arms).all():
            raise ValueError("Expected a nonempty, finite (N, 14) arms action")
        anchor = self.clock.finish_inference(self._step) if self.clock.inference_pending else None
        if self.result is None:
            self.clock.enqueue(arms, anchor=anchor)
            if blocking:
                self.clock.advance(0, self._step)

    def is_idle(self):
        return self.clock is None or not self.clock.pending

    def clear_actions(self):
        return self.clock.clear() if self.clock is not None else 0

    def homing(self):
        self._reset()

    def handle_reset_episode(self, request):
        self.seed = int(request["seed"])
        self.layout = int(request.get("layout", self.layout))
        self.order = int(request.get("drawer_order", self.order))
        self.timeout = float(request.get("timeout_s", self.timeout))
        if not 0 <= self.order < len(DRAWER_ORDERS) or not math.isfinite(self.timeout) or self.timeout <= 0:
            raise ValueError("Expected drawer_order 0–4 and a positive finite timeout_s")
        self._reset(request.get("video"))
        return {"status": "ok"}

    def handle_episode_result(self, request):
        return {"status": "ok", "result": self.result}

    def shutdown(self):
        self._close_video()
        self.env.close()
        self.app.close()
