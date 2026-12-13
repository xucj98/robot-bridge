"""Synchronized X1Pro queue and observations for a Table-1000 scene batch."""

from collections import defaultdict
import math
import os
from pathlib import Path
import time
from types import SimpleNamespace

import numpy as np
from scipy.spatial.transform import Rotation

from robot_bridge.utils.image import process_images

from ..x1pro.buffers import TimestampedBuffer
from .clock import CommandClock
from .controller import ARMS, CAMERAS
from .frames import GAP_PER_RADIAN, gripper_gap
from .task import DrawerGoal


def stack_states(states):
    return {
        name: stack_states([state[name] for state in states]) if isinstance(value, dict)
        else np.concatenate([state[name] for state in states])
        for name, value in states[0].items()
    }


def camera_settings(spec, resolutions):
    """Render at the native aspect ratio before applying the dataset's stretch."""
    from table_1000.robots.spec import override_cameras

    cameras = {name: spec.cameras[name] for name in CAMERAS}
    sizes = {}
    for name, camera in cameras.items():
        width, height = camera.sensor.resolution
        divisor = math.gcd(width, height)
        aspect_width, aspect_height = width // divisor, height // divisor
        target_height, target_width = resolutions[name]
        scale = max(math.ceil(target_width / aspect_width), math.ceil(target_height / aspect_height))
        sizes[name] = {"resize": (scale * aspect_width, scale * aspect_height)}
    return override_cameras(cameras, sizes)


class EnclosureBounds:
    """Reject impossible Enclosed results using the same collision vertices."""

    def __init__(self, goal):
        from table_1000.experts.predicates.geometry import _piece_points

        def vertices(name, selected=None):
            by_body = defaultdict(list)
            for body, part, transform, kind, data in goal.geometry[name].shapes:
                if selected is None or body == selected or part == selected or part.startswith(selected + "."):
                    by_body[f"{name}:{body}"].append(_piece_points(np.eye(4), transform, kind, data))
            return {body: np.vstack(points) for body, points in by_body.items()}

        self.drawers = {
            drawer: (vertices("cabinet", drawer), vertices(items[0]))
            for drawer, items in goal.assignments.items()
        }

    @staticmethod
    def bounds(vertices, poses):
        lows, highs = [], []
        for body, points in vertices.items():
            frame = poses[body]
            world = points @ frame[:, :3, :3].transpose(0, 2, 1) + frame[:, None, :3, 3]
            lows.append(world.min(axis=1))
            highs.append(world.max(axis=1))
        return np.min(lows, axis=0), np.max(highs, axis=0)

    def candidates(self, poses):
        # Enclosed needs hits in two opposite directions. The midpoint must
        # therefore be within the drawer's world AABB. Include a small numeric
        # margin for its ray tests, then use the original predicates to score.
        allowed = np.ones(len(next(iter(poses.values()))), dtype=bool)
        for drawer, item in self.drawers.values():
            low, high = self.bounds(drawer, poses)
            item_low, item_high = self.bounds(item, poses)
            center = (item_low + item_high) / 2
            allowed &= ((center >= low - 1e-5) & (center <= high + 1e-5)).all(axis=1)
        return allowed


class VectorTable1000:
    """One physics clock for environments receiving synchronized command chunks."""

    def __init__(self, root, assets, initial_states, seeds, order, timeout_s, resolutions, control_hz, video_seeds):
        from table_1000.robots.preview import link_poses
        from table_1000.robots.spec import built_spec
        from table_1000.scenes import load
        from table_1000.scenes.initial import read_states
        from table_1000.scenes.world import check_same_world, world_of_scene
        from table_1000.sim.isaaclab.app import start_app
        from table_1000.sim.isaaclab.render import RT2_ARGS

        self.seeds = tuple(seeds)
        self.order = order
        self.resolutions = resolutions
        self.video_seeds = set(video_seeds)
        self.timing = defaultdict(float)
        self.results = [None] * len(seeds)
        self.active = np.ones(len(seeds), dtype=bool)
        self.count = len(seeds)
        scene = load("000010", root=root)
        spec = built_spec(Path(assets) / scene.ROBOTS["x1pro"]["asset"])
        header, states = read_states(initial_states)
        check_same_world(header["world"], world_of_scene(scene, "x1pro", assets, root), initial_states)
        initial = stack_states([states[seed][1] for seed in seeds])
        self.attempts = [states[seed][0] for seed in seeds]
        cameras = camera_settings(spec, resolutions)
        view = scene.IMAGE_VIEW
        self.views = {view: scene.VIEWS[view] | {"resolution": (320, 240)}} if self.video_seeds else {}
        started = time.perf_counter()
        self.app = start_app(device="cuda", gpu=int(os.environ.get("CUDA_VISIBLE_DEVICES", "0")), extra_args=RT2_ARGS)
        try:
            from table_1000.sim.isaaclab.env import RobotEnv
            from table_1000.sim.isaaclab.render import configure

            configure()
            self.env = RobotEnv(scene, spec, assets, root=root, device="cuda", num_envs=self.count,
                                modes=dict.fromkeys(ARMS, "ee_delta"), cameras=cameras, views=self.views,
                                contact_watch=())
        except BaseException:
            self.app.close(exit_code=1)
            raise

        try:
            self.spec = spec
            self.timing["stage_start_s"] = time.perf_counter() - started
            started = time.perf_counter()
            self.env.env.cfg.decimation = 1
            self.env.reset_to_state(initial)
            # Fabric publishes GPU transforms only after a physics step on a fresh stage.
            # Warm it up before restoring the rollout's initial state and starting its clock.
            self.env.step()
            self.env.reset_to_state(initial)
            self.dt = self.env.env.physics_dt
            self.timeout_ticks = math.ceil(timeout_s / self.dt)
            self.goal_interval = round(.04 / self.dt)
            self.body_joints = (*spec.lift, *spec.head)
            self.base_start = self.env.obs["agent"]["base_pose"].copy()
            self.body_start = self.env.qpos(self.body_joints).copy()
            self.max_base = np.zeros_like(self.base_start)
            self.max_body = np.zeros_like(self.body_start)

            _, zero = link_poses(spec.urdf, {})
            origins = self.env.env.scene.env_origins.cpu().numpy()
            self.world_zero, self.tcp_to_link, self.link_to_tcp = {}, {}, {}
            for side in ARMS:
                arm = spec.arms[side]
                world_zero = self.env.link_pose(arm.mount) @ np.linalg.solve(zero[arm.mount], zero[arm.tcp[0]])
                world_zero[:, :3, 3] += origins
                self.world_zero[side] = world_zero
                offset = np.eye(4)
                offset[:3, 3] = arm.tcp[1]
                offset[:3, :3] = Rotation.from_euler("xyz", arm.tcp_rpy).as_matrix()
                self.link_to_tcp[side] = offset
                self.tcp_to_link[side] = np.linalg.inv(offset)
            self.last_target = None
            self.state = self._state()
            self.initial_state = self.state.copy()
            self.slave = TimestampedBuffer(1000)
            self.slave.append(0., self.state)
            self.clock = CommandClock(self.dt, control_hz, self.state, 1000)
            self.physics_start = self.env.env.sim.get_physics_step_count()
            self.goal = DrawerGoal(SimpleNamespace(privileged=self._scoring_row), scene, assets, order, root=root)
            self.enclosure_bounds = EnclosureBounds(self.goal)
            self.timing["reset_s"] = time.perf_counter() - started
            self._score()
        except BaseException:
            self.close(exit_code=1)
            raise

    def _state(self):
        arms = []
        for side in ARMS:
            arm = self.spec.arms[side]
            world_link = self.env.obs["agent"]["tcp"][side] @ self.tcp_to_link[side]
            pose = np.linalg.solve(self.world_zero[side], world_link)
            good = np.isfinite(pose).all(axis=(1, 2))
            euler = np.full((self.count, 3), np.nan)
            euler[good] = Rotation.from_matrix(pose[good, :3, :3]).as_euler("xyz")
            gap = np.asarray([arm.gap(q) for q in self.env.qpos(arm.fingers)]) / GAP_PER_RADIAN
            arms.append(np.column_stack((pose[:, :3, 3], euler, gap)))
        return np.concatenate(arms, axis=1).astype(np.float32)

    def _step(self, target):
        if target is not self.last_target:
            self.target_pose = {}
            for side, command in zip(ARMS, np.split(target, 2, axis=1), strict=True):
                pose = np.repeat(np.eye(4)[None], self.count, axis=0)
                pose[:, :3, :3] = Rotation.from_euler("xyz", command[:, 3:6]).as_matrix()
                pose[:, :3, 3] = command[:, :3]
                self.target_pose[side] = self.world_zero[side] @ pose @ self.link_to_tcp[side]
            self.last_target = target
        action = {}
        for side, command in zip(ARMS, np.split(target, 2, axis=1), strict=True):
            current = self.env.obs["agent"]["tcp"][side]
            desired = self.target_pose[side]
            translation = np.zeros((self.count, 3))
            rotation = np.zeros_like(translation)
            active = self.active
            translation[active] = desired[active, :3, 3] - current[active, :3, 3]
            relative = desired[active, :3, :3] @ current[active, :3, :3].transpose(0, 2, 1)
            rotation[active] = Rotation.from_matrix(relative).as_rotvec()
            action[side] = np.column_stack((translation, rotation))
            action[f"{side}_gripper"] = gripper_gap(command[:, 6], self.spec.arms[side].max_gap)[:, None]
        started = time.perf_counter()
        self.env.step(action)
        self.timing["lab_step_s"] += time.perf_counter() - started
        self.state = self._state()
        self.slave.append(self.clock.time, self.state)
        np.maximum(self.max_base, np.abs(self.env.obs["agent"]["base_pose"] - self.base_start), out=self.max_base)
        np.maximum(self.max_body, np.abs(self.env.qpos(self.body_joints) - self.body_start), out=self.max_body)
        for index in np.flatnonzero(self.active & ~np.isfinite(self.state).all(axis=1)):
            self._finish(index, "error", error="PhysX returned a non-finite robot state")
        if self.clock.tick % self.goal_interval == 0 or self.clock.tick == self.timeout_ticks:
            self._score()
        if not self.active.any():
            self.clock.clear()
            return False
        return True

    def _scoring_row(self):
        index = slice(self.scoring_index, self.scoring_index + 1)
        return {
            "poses": {name: rows[index] for name, rows in self.scoring_state["poses"].items()},
            "joints": {
                name: {key: rows[index] for key, rows in joints.items()}
                for name, joints in self.scoring_state["joints"].items()
            },
        }

    def _score(self):
        started = time.perf_counter()
        self.scoring_state = self.env.privileged()
        expired = self.clock.tick >= self.timeout_ticks
        candidates = self.active if expired else self.active & self.enclosure_bounds.candidates(self.scoring_state["poses"])
        for index in np.flatnonzero(candidates):
            self.scoring_index = index
            success = self.goal.passed()
            if success or expired:
                self._finish(index, "success" if success else "timeout", drawers=self.goal.details(),
                             max_base_drift_xy_yaw=self.max_base[index].tolist(),
                             max_fixed_joint_drift=dict(zip(self.body_joints, self.max_body[index].tolist())))
        self.timing["score_s"] += time.perf_counter() - started

    def _finish(self, index, status, **fields):
        step_count = self.env.env.sim.get_physics_step_count() - self.physics_start
        if step_count != self.clock.tick:
            raise RuntimeError(f"PhysX advanced {step_count} steps for {self.clock.tick} clock ticks")
        self.active[index] = False
        self.results[index] = {
            "status": status, "seed": self.seeds[index], "layout": 0, "drawer_order": self.order,
            "physics_steps": step_count, "sim_time_s": self.clock.time,
            "initial_attempt": self.attempts[index], "video": None, **fields,
        }

    def observe(self, request):
        """Follow the deployed queue threshold and take one batch of camera observations."""
        if "wait_condition" in request:
            self.clock.advance(request["wait_condition"]["action_queue_remaining"], self._step)
            self.clock.inference_pending = bool(self.active.any())
        indices = np.flatnonzero(self.active)
        if not len(indices):
            return indices, [], {}
        now = self.clock.time
        obs = {
            "slave_state": np.stack([
                self.slave.lookup_nearest(now + dt)[1] for dt in request["slave_state_ts"]
            ], axis=1)
        }
        if "master_state_ts" in request:
            commands = self.clock.commands
            master_time = min(now, commands.latest_ts())
            obs["master_state"] = np.stack([
                commands.lookup_nearest(master_time + dt)[1] for dt in request["master_state_ts"]
            ], axis=1)
        started = time.perf_counter()
        captured = self.env.render((*CAMERAS, *self.views))
        rgb = process_images({name: captured[name]["rgb"] for name in CAMERAS},
                             {"size": self.resolutions, "encoding": "raw"})
        frames = {**rgb, **{name: captured[name]["rgb"] for name in self.views}}
        self.timing["render_s"] += time.perf_counter() - started
        observations = [
            {**{name: batch[index] for name, batch in obs.items()},
             "images": {name: frames[name][index:index+1] for name in CAMERAS}}
            for index in indices
        ]
        return indices, observations, frames

    def execute(self, indices, commands, action_scale):
        initial = self.initial_state[indices]
        if action_scale != 1:
            delta = commands - initial[:, None]
            angles = [3, 4, 5, 10, 11, 12]
            delta[:, :, angles] = (delta[:, :, angles] + np.pi) % (2 * np.pi) - np.pi
            commands = initial[:, None] + np.float32(action_scale) * delta
        valid = np.isfinite(commands).all(axis=(1, 2))
        for index in indices[~valid]:
            self._finish(index, "error", error="OpenPI produced non-finite commands")
        if not self.active.any():
            return
        batch = np.broadcast_to(self.clock.target, (commands.shape[1], *self.state.shape)).copy()
        batch[:, indices[valid]] = commands[valid].transpose(1, 0, 2)
        anchor = self.clock.finish_inference(self._step) if self.clock.inference_pending else None
        if self.active.any():
            self.clock.enqueue(batch, anchor=anchor)

    def close(self, exit_code=0):
        try:
            self.env.close()
        finally:
            self.app.close(exit_code=exit_code)
