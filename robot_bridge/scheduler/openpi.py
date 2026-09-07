"""Real-robot scheduler for openpi checkpoints whose *input* is the
sm2sm state form: sm2sm / smp2smp / native sm2m, and every
project_from_sm2sm variant (the server projects the state after
normalization, so any projected input half works).  Single-half
*outputs* (``*2m`` / ``*2s``) arrive already sliced and execute
directly; see ``_resolve_action_columns``.  Native modes whose input
is a single half (s2s, s2m, m2m) are rejected at startup — this
scheduler only builds the sm2sm state form.

Phase and prompt are optional capabilities activated by checkpoint
metadata (``key_state`` / ``prompts``); plain sm2sm models run with
those features inert — no phase keys, no phase UI.

A pure asynchronous pipeline: execute() is always non-blocking and
each get_obs waits until ``latency_step`` actions remain in the
robot's queue.  ``latency_step`` is the single timing parameter:

    latency_step = 0: synchronous behaviour — the queue drains fully
        before each observation, no future action is known (future
        master/phase padded + mask=1), no predicted steps skipped.
    latency_step > 0: inference overlaps execution.  In steady state,
        the pending min(latency_step, state_future_size) actions serve
        as known future master frames and the first latency_step new
        predictions are skipped (they "execute during inference").
        A fresh autonomous start has no pending chunk, so it executes
        from action 0 instead.

Phase ownership: the master history is a physical quantity and stays
in the robot's action queue (queried via ``master_state_ts``); the
phase is a pure policy concept kept scheduler-side as a **single
scalar** (the openpi training pipeline writes one phase value per
sample window — no per-step phase variation), filled into every row
of the state.  After each executed chunk, the scalar advances to the
prediction of the step that will be executing at the next observation
(chunk index ``end - latency - 1``); a manual override that lands
while a chunk is being inferred invalidates that chunk (epoch check).

Plain sm2sm checkpoints (no key_state metadata) degrade automatically:
no phase column is written.

Keyboard:
    0-9    — digit input: set the phase (one-shot correction; model
             predictions take over again) or select a prompt,
             depending on the digit mode
    p      — toggle digit mode between phase and prompt input (only
             when the checkpoint has both)
    l      — toggle phase lock (ignore model phase, feed manual value)
    [ / ]  — decrease / increase latency_step at runtime
    s      — toggle single-step mode (Enter releases each execute)
    Enter  — release next step in single-step mode
    r      — toggle recording
    h      — homing (slave task reset; phase back to initial)
"""

import base64
import json
import logging
import math
import queue
import threading
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
from scipy.spatial.transform import Rotation as R

from robot_bridge.policy.deployment_metadata import mode_requires_phase, normalize_phase
from robot_bridge.scheduler.base import SchedulerBase
from robot_bridge.utils.keyboard import KeyboardListener

logger = logging.getLogger(__name__)

_ATTENTION_CAMERAS = (
    ("face_view", "base_0_rgb", "HEAD CAMERA"),
    ("left_wrist_view", "left_wrist_0_rgb", "LEFT WRIST"),
    ("right_wrist_view", "right_wrist_0_rgb", "RIGHT WRIST"),
)
_ATTENTION_VIDEO_FPS = 5.0


def interpolate_actions(actions: np.ndarray, factor: int) -> np.ndarray:
    """Interpolate action trajectory to increase density.

    Args:
        actions: (N, 14) where each row is [left(7), right(7)]
                 and 7 = [x,y,z, r,p,y, gripper]
        factor: multiplier (2 = 2x points)

    Returns:
        (M, 14) interpolated actions
    """
    if factor <= 1 or len(actions) < 2:
        return actions

    n = len(actions)
    target_n = (n - 1) * factor + 1
    orig_idx = np.linspace(0, n - 1, n)
    target_idx = np.linspace(0, n - 1, target_n)

    result = np.zeros((target_n, 14), dtype=np.float32)

    for offset in [0, 7]:
        for i in [0, 1, 2, 6]:
            col = offset + i
            result[:, col] = np.interp(target_idx, orig_idx, actions[:, col])

        quats = R.from_euler("xyz", actions[:, offset + 3 : offset + 6]).as_quat()
        interp_quats = np.zeros((target_n, 4))
        for i in range(4):
            interp_quats[:, i] = np.interp(target_idx, orig_idx, quats[:, i])
        norms = np.linalg.norm(interp_quats, axis=1, keepdims=True)
        norms[norms == 0] = 1
        interp_quats /= norms
        result[:, offset + 3 : offset + 6] = R.from_quat(interp_quats).as_euler("xyz")

    return result


class OpenPiScheduler(SchedulerBase):
    """Real-robot async scheduler for phase-augmented sm2sm checkpoints.

    Config params:
        latency_step: pipeline latency in policy steps (0 = sync
            behaviour); adjustable at runtime via [ / ].
        move_steps: predicted steps executed per inference.
        control_hz: robot control frequency (Hz) for interpolation.
        initial_phase: phase fed before the first prediction.
        prompt: initial prompt (default: first training prompt from
            metadata; "" for promptless checkpoints).
        prompts: fallback prompt choices when checkpoint dataset metadata
            does not contain its training task list.
        lift_head_pose: optional operator-controlled lift/head target
            shown in the control UI.  Sending it is independent of
            homing and doesn't alter scheduler execution state.
        image_format: optional image encoding/resize dict.
        debug_iterations: stop after N iterations (0 = run forever).

    Training-time parameters (state_history_size, state_future_size,
    state_step, policy_hz, phase layout) come from policy metadata;
    the state-related ones can be overridden via config.
    """

    def __init__(
        self,
        policy_url: str,
        robot_url: str,
        latency_step: int = 4,
        move_steps: int = 15,
        control_hz: float = 100.0,
        initial_phase: float = 0.0,
        prompt: str = None,
        prompts: list[str] = None,
        state_history_size: int = None,
        state_future_size: int = None,
        state_step: int = None,
        policy_hz: float = None,
        lift_head_pose: dict = None,
        image_format: dict = None,
        attention_video_dir: str = None,
        debug_iterations: int = 0,
        control_port: int = None,
        cli_overrides=(),
    ):
        if latency_step < 0:
            raise ValueError(f"Invalid latency_step: {latency_step}")

        self._latency_step = latency_step
        self._move_steps = move_steps
        self._control_hz = control_hz
        self._initial_phase = initial_phase
        self._prompt_config = prompt
        self._prompts_config = None if prompts is None else list(prompts)
        if self._prompts_config is not None:
            if not self._prompts_config:
                raise ValueError("prompts must not be empty")
            if any(not isinstance(item, str) or not item.strip()
                   for item in self._prompts_config):
                raise ValueError("prompts must contain non-empty strings")
            if len(set(self._prompts_config)) != len(self._prompts_config):
                raise ValueError("prompts must not contain duplicates")
        self._state_history_size = state_history_size
        self._state_future_size = state_future_size
        self._state_step = state_step
        self._policy_hz = policy_hz
        self._lift_head_pose = self._validate_lift_head_pose(lift_head_pose)
        self._applied_lift_head_pose = None
        self._image_format = image_format
        self._attention_lock = threading.Lock()
        self._latest_policy_images: Dict[str, np.ndarray] = {}
        self._latest_policy_prompt = prompt or ""
        self._attention_snapshot: Dict[str, Any] = {
            "available": False,
            "views": {},
            "metadata": {},
        }
        self._attention_video_dir = Path(
            attention_video_dir or "attention_videos"
        ).expanduser()
        self._attention_video_lock = threading.Lock()
        self._attention_video_recording = False
        self._attention_video_queue = None
        self._attention_video_thread = None
        self._attention_video_path = None
        self._attention_video_last_path = None
        self._attention_video_frames = 0
        self._attention_video_error = None
        self._attention_video_metadata = None

        # Interactive state.  Interactive deployments always start
        # paused (single-step mode): nothing executes until the
        # operator releases the first step or turns single-step off.
        # debug_iterations > 0 means an unattended batch run (smoke
        # tests, CI) — no operator, so no pause.
        self._single_step = debug_iterations == 0
        self._step_event = threading.Event()
        self._homing_requested = False

        super().__init__(
            policy_url=policy_url,
            robot_url=robot_url,
            debug_iterations=debug_iterations,
            control_port=control_port,
            cli_overrides=cli_overrides,
        )

    def init_state(self):
        self._state_history_size = self.resolve_param("state_history_size", self._state_history_size)
        self._state_future_size = self.resolve_param("state_future_size", self._state_future_size)
        self._state_step = self.resolve_param("state_step", self._state_step)
        self._policy_hz = float(self.resolve_param("policy_hz", self._policy_hz))
        self._state_seq_len = self._state_history_size + 1 + self._state_future_size
        self._interpolate_factor = int(self._control_hz / self._policy_hz)
        self._image_format = self.resolve_image_format(self._image_format)
        self._action_horizon = self._policy_meta.get("action_horizon", 20)

        self._slave_dim = self._policy_meta.get("slave_state_dim", 14)
        self._state_width = self._policy_meta.get("model_action_dim", 32)

        phase = self._policy_meta.get("phase")
        if phase is None and self._policy_meta.get("key_state") is not None:
            phase = normalize_phase(self._policy_meta["key_state"])
        self._has_phase = phase is not None
        mode = self._policy_meta.get("mode")
        if mode_requires_phase(mode) and not self._has_phase:
            raise ValueError(
                f"Checkpoint mode {mode!r} requires phase metadata; refusing to "
                "run with an implicit zero phase. Refresh or backfill the checkpoint metadata."
            )
        if self._has_phase:
            phase = normalize_phase(phase)
            self._phase_input_col = int(phase["input_dim_index"])
            self._phase_output_col = int(phase["output_dim_index"])
            self._phase_col = self._phase_input_col  # compatibility for extensions
            self._master_end = int(phase.get("base_sm2sm_dim", 2 * self._slave_dim))
            self._default_phase_labels = phase.get("labels") or {}
            self._phase_labels_by_prompt = phase.get("labels_by_prompt") or {}
            self._phase_labels = dict(self._default_phase_labels)
            self._initial_phase = float(phase.get("initial_value", self._initial_phase))
        else:
            self._phase_input_col = None
            self._phase_output_col = None
            self._phase_col = None
            self._master_end = 2 * self._slave_dim
            self._default_phase_labels = {}
            self._phase_labels_by_prompt = {}
            self._phase_labels = {}

        # Which columns of the returned actions execute, resolved from
        # the checkpoint's mode; wire_action_dim is the width the
        # server must return (data-space action dim from metadata).
        self._wire_action_dim = self._policy_meta.get("action_dim")
        self._action_cols = self._resolve_action_columns()

        # Phase state: a single scalar (the training pipeline writes
        # one phase per sample window), plus a lock and an override
        # epoch for invalidating chunks inferred from a stale phase.
        self._phase = float(self._initial_phase)
        self._phase_locked = False
        self._context_epoch = 0
        self._iter_context_epoch = 0
        self._last_logged_phase = None

        self._prompts = list(self._policy_meta.get("prompts") or [])
        if not self._prompts and self._prompts_config is not None:
            # Some self-contained checkpoints predate task-list capture in
            # datasets.json.  A scheduler config can provide the exact
            # training tasks as a deployment-only fallback.
            self._prompts = list(self._prompts_config)
        if self._prompt_config is not None:
            self._prompt = self._prompt_config
            # Legacy checkpoints do not carry datasets.json, so there is no
            # metadata prompt list for the control UI.  Keep an explicitly
            # configured fallback visible/selectable as a single prompt.
            if not self._prompts and self._prompt:
                self._prompts = [self._prompt]
        else:
            self._prompt = self._prompts[0] if self._prompts else ""
        self._phase_labels = self._phase_labels_for_prompt(self._prompt)
        self._latest_policy_prompt = self._prompt
        # Digit keys (0-9) set the phase or select a prompt; `p`
        # toggles between the two when the checkpoint has both.
        self._digit_mode = "phase" if self._has_phase else "prompt"
        if self._prompts:
            for i, prompt in enumerate(self._prompts):
                marker = "*" if prompt == self._prompt else " "
                logger.info("Prompt %d%s %s", i, marker, prompt)

        self._auto_starting = True
        self._iter_auto_starting = True
        self._iter_latency = self._latency_step
        self._iter_future = min(self._iter_latency, self._state_future_size)
        self._anchor_probe = False
        logger.info(
            "latency_step=%d seq_len=%d interpolate_factor=%d has_phase=%s "
            "horizon=%d mode=%s action_cols=[%d,%d)",
            self._latency_step, self._state_seq_len, self._interpolate_factor,
            self._has_phase, self._action_horizon,
            self._policy_meta.get("mode"), *self._action_cols,
        )
        if self._single_step:
            logger.info("Starting PAUSED (single-step) — press Enter / UI 下一步 to "
                        "execute, s to switch to continuous execution")

    def _resolve_action_columns(self):
        """Column range of the executable commands in the returned actions.

        Input and output compatibility are separate questions:

        **Input** — this scheduler always sends the sm2sm state form
        (slave + master + mask).  That is compatible when the
        checkpoint is ``project_from_sm2sm`` (any input half: the
        server projects after normalization) OR its native input part
        is ``sm``/``smp`` (sm2sm, smp2smp, and native sm2m were all
        trained on exactly this form).  Native ``s2*``/``m2*`` models
        were trained on a single half in ``[:slave_dim]`` — refuse at
        startup instead of silently feeding a wrong state.

        **Output** — where the commands sit in the returned row:

        - output ``sm``/``smp``: full data-space action row; the master
          half ``[slave_dim, master_end)`` executes.
        - output ``m``/``s`` (projected *2m/*2s, or native sm2m): the
          server returns that half alone (``(horizon, slave_dim)``,
          via ``ArxOutputs``), so the commands are ``[0, slave_dim)``.

        No mode metadata (mock backend / legacy checkpoints) keeps the
        historical sm2sm behaviour.
        """
        mode = self._policy_meta.get("mode")
        projected = bool(self._policy_meta.get("project_from_sm2sm", False))
        sm_cols = (self._slave_dim, self._master_end)
        if mode is None:
            return sm_cols
        input_part, sep, output_part = str(mode).partition("2")
        if not sep or not output_part:
            raise ValueError(f"Unrecognized policy mode {mode!r}")
        if not projected and input_part not in ("sm", "smp"):
            raise ValueError(
                f"Checkpoint mode {mode!r} without project_from_sm2sm is not "
                "supported: this scheduler always sends sm2sm-form states "
                f"(slave + master + mask), but a native {mode} model was "
                f"trained on the {input_part!r} half alone.  Retrain with "
                "project_from_sm2sm=True or deploy a checkpoint whose input "
                "part is sm/smp."
            )
        if output_part in ("sm", "smp"):
            return sm_cols
        if output_part in ("m", "s"):
            if self._has_phase:
                raise ValueError(
                    f"Mode {mode!r} with key_state (phase) is not supported: "
                    f"the server returns only the {output_part!r} half, "
                    "which carries no phase column."
                )
            return (0, self._slave_dim)
        raise ValueError(f"Unrecognized policy mode {mode!r}")

    # ------------------------------------------------------------------
    # Keyboard interaction
    # ------------------------------------------------------------------
    def setup_keyboard_handlers(self, kl: KeyboardListener):
        if self._has_phase or self._prompts:
            for digit in range(10):
                kl.register(str(digit), lambda d=digit: self._on_digit(d))
        if self._has_phase:
            kl.register("l", self._toggle_phase_lock)
        if self._has_phase and self._prompts:
            kl.register("p", self._toggle_digit_mode)
        kl.register("[", lambda: self._adjust_latency(-1))
        kl.register("]", lambda: self._adjust_latency(+1))
        kl.register("s", self._on_key_s)
        kl.register("enter", self._step_event.set)
        kl.register("r", self._toggle_recording)
        kl.register("h", self._homing)
        digit_help = ""
        if self._has_phase and self._prompts:
            digit_help = "0-9=%s  p=switch-digit-mode  l=phase-lock  " % self._digit_mode
        elif self._has_phase:
            digit_help = "0-9=phase  l=phase-lock  "
        elif self._prompts:
            digit_help = "0-9=prompt  "
        logger.info(
            "Keyboard: %s[/]=latency  s=single-step  Enter=next  r=record  h=homing",
            digit_help,
        )

    def _on_digit(self, digit: int):
        if self._digit_mode == "prompt":
            self._set_prompt(digit)
        else:
            self._set_phase(digit)

    def _toggle_digit_mode(self):
        self._digit_mode = "prompt" if self._digit_mode == "phase" else "phase"
        logger.info("Digit keys (0-9) now set the %s", self._digit_mode)
        if self._digit_mode == "prompt":
            for i, prompt in enumerate(self._prompts):
                marker = "*" if prompt == self._prompt else " "
                logger.info("Prompt %d%s %s", i, marker, prompt)

    def _phase_labels_for_prompt(self, prompt: str) -> dict[str, str]:
        """Return the phase legend for one task, falling back to the default."""
        labels = self._phase_labels_by_prompt.get(prompt, self._default_phase_labels)
        return dict(labels)

    def _set_prompt(self, index: int):
        if index >= len(self._prompts):
            logger.warning(
                "No prompt %d (checkpoint has %d prompts)", index, len(self._prompts)
            )
            return
        if self._prompts[index] == self._prompt:
            return
        self._prompt = self._prompts[index]
        self._phase_labels = self._phase_labels_for_prompt(self._prompt)
        if self._has_phase:
            # Each prompt denotes a separate task progression.  A phase
            # predicted for the previous prompt must not seed the newly
            # selected task; restart it from the checkpoint's initial phase
            # (0 for the supported phase models).
            self._phase = float(self._initial_phase)
            self._last_logged_phase = None
        self._context_epoch += 1
        logger.info(
            "Prompt → %d: %s%s",
            index,
            self._prompt,
            f"; phase → {self._phase:g}" if self._has_phase else "",
        )
        # Same staleness rule as a phase change: a chunk inferred with
        # the old prompt is dropped; release the single-step gate.
        self._step_event.set()

    def _set_phase(self, phase: int):
        self._phase = float(phase)
        self._context_epoch += 1
        label = self._phase_labels.get(str(phase), "")
        logger.info("Manual phase → %d %s", phase, f"({label})" if label else "")
        # A chunk inferred from the pre-override context is now stale;
        # release the single-step gate so it gets dropped and the next
        # inference picks up the new phase immediately.
        self._step_event.set()

    def _toggle_phase_lock(self):
        self._phase_locked = not self._phase_locked
        logger.info(
            "Phase lock %s (phase=%.2f)",
            "ON" if self._phase_locked else "OFF", self._phase,
        )

    def _adjust_latency(self, delta: int):
        max_latency = max(0, self._action_horizon - self._move_steps)
        new = min(max(self._latency_step + delta, 0), max_latency)
        if new != self._latency_step:
            self._latency_step = new
            logger.info("latency_step → %d (takes effect next iteration)", new)
        else:
            logger.info("latency_step unchanged (%d, bounds [0, %d])", new, max_latency)

    def _adjust_move_steps(self, delta: int):
        """Change how many predicted steps execute per inference.

        Shares the horizon with latency_step (latency + move ≤
        action_horizon, mirroring ``_adjust_latency``).  Larger chunks
        ride out network jitter better but run open-loop longer.
        """
        max_move = max(1, self._action_horizon - self._latency_step)
        new = min(max(self._move_steps + delta, 1), max_move)
        if new != self._move_steps:
            self._move_steps = new
            logger.info("move_steps → %d (takes effect next iteration)", new)
        else:
            logger.info("move_steps unchanged (%d, bounds [1, %d])", new, max_move)

    def _on_key_s(self):
        self._single_step = not self._single_step
        if self._single_step:
            logger.info("Single-step ON — press Enter to execute each step")
        else:
            logger.info("Single-step OFF — continuous execution")
            self._step_event.set()

    @staticmethod
    def _validate_lift_head_pose(pose):
        if pose is None:
            return None
        required = ("lift_position_m", "head_pitch_rad", "head_yaw_rad")
        missing = [name for name in required if name not in pose]
        if missing:
            raise ValueError(f"lift_head_pose missing fields: {', '.join(missing)}")
        parsed = {name: float(pose[name]) for name in required}
        invalid = [name for name, value in parsed.items() if not math.isfinite(value)]
        if invalid:
            raise ValueError(f"lift_head_pose fields must be finite: {', '.join(invalid)}")
        return parsed

    def _set_lift_head_pose(self, args):
        """Send an independent lift/head target without task reset semantics."""
        target = self._validate_lift_head_pose(args)
        if target is None:
            raise ValueError("lift/head target is required")
        resp = self._robot_client.call({"cmd": "set_lift_head_pose", **target})
        if resp.get("status") != "ok":
            raise RuntimeError(f"Set lift/head pose failed: {resp.get('message', resp)}")
        applied = resp.get("applied") or target
        self._lift_head_pose = self._validate_lift_head_pose(applied)
        self._applied_lift_head_pose = dict(self._lift_head_pose)
        logger.info("Lift/head pose sent: %s", self._lift_head_pose)

    def _homing(self):
        """Request homing = task reset (keyboard/UI thread).

        Only sets flags: the actual robot call and pipeline reset run
        in the scheduler thread at the next iteration start
        (:meth:`_do_homing`), so no in-flight state is mutated
        concurrently.  Forces pause first; a chunk waiting at the
        single-step gate is released and dropped.
        """
        self._single_step = True
        self._homing_requested = True
        logger.info("Homing requested — pausing; runs at next iteration start")
        self._step_event.set()

    def _do_homing(self):
        """Execute homing and reset the task (scheduler thread).

        Homing is a task reset: the phase restarts from initial_phase,
        the lock is cleared, the next iteration is a fresh autonomous
        start (auto_starting), and the scheduler stays paused until
        the operator releases the first step of the new task.
        """
        self._call_homing()
        # Task reset: phase back to initial, lock cleared, next
        # iteration is a fresh autonomous start.  Prompt and latency
        # are kept.
        self._phase = float(self._initial_phase)
        self._phase_locked = False
        self._context_epoch += 1
        self._auto_starting = True
        self._last_logged_phase = None
        self._homing_requested = False
        logger.info("Task reset — paused; press Enter / UI 下一步 to start")

    def _call_homing(self):
        """The homing robot call itself.  The takeover subclass
        overrides this to home the master arm as well."""
        logger.info("Homing: moving robot to home pose...")
        try:
            resp = self._robot_client.call({"cmd": "homing"})
            if resp.get("status") == "ok":
                logger.info("Homing complete")
            else:
                logger.error("Homing failed: %s", resp)
        except Exception as e:
            logger.error("Homing error: %s", e)

    def _chunk_invalidated(self) -> bool:
        """True when the chunk being computed must be dropped instead
        of executed: a pending homing, or a context change (manual
        phase/prompt) that landed after this chunk's inputs were read
        — its actions belong to the old context.  Subclasses may add
        conditions (e.g. a pending mode switch away from autonomous)."""
        if self._homing_requested:
            return True
        return self._context_epoch != self._iter_context_epoch

    # ------------------------------------------------------------------
    # Control plane (same methods as the keyboard shortcuts)
    # ------------------------------------------------------------------
    def get_status(self) -> Dict[str, Any]:
        status = super().get_status()
        with self._attention_video_lock:
            attention_video = {
                "recording": self._attention_video_recording,
                "fps": _ATTENTION_VIDEO_FPS,
                "frames": self._attention_video_frames,
                "path": str(self._attention_video_path) if self._attention_video_path else None,
                "last_path": self._attention_video_last_path,
                "error": self._attention_video_error,
            }
        status.update({
            "latency_step": self._latency_step,
            "move_steps": self._move_steps,
            "auto_starting": self._auto_starting,
            "single_step": self._single_step,
            "prompt": self._prompt,
            "prompts": self._prompts,
            "has_phase": self._has_phase,
            "phase": int(round(self._phase)) if self._has_phase else None,
            "phase_locked": self._phase_locked,
            "phase_labels": self._phase_labels,
            "digit_mode": self._digit_mode,
            "homing_pending": self._homing_requested,
            "lift_head_pose": (
                dict(self._lift_head_pose) if self._lift_head_pose is not None else None
            ),
            "applied_lift_head_pose": (
                dict(self._applied_lift_head_pose)
                if self._applied_lift_head_pose is not None else None
            ),
            "attention_maps_enabled": bool(
                (self._policy_meta.get("attention_maps") or {}).get("enabled", False)
            ),
            "attention_maps_available": bool(self._attention_snapshot.get("available")),
            "attention_video": attention_video,
        })
        return status

    def get_attention_snapshot(self) -> Dict[str, Any]:
        """Return a JSON-safe copy of the latest attention visualization.

        Kept outside :meth:`get_status` because the source JPEGs and raw maps
        are much larger than the control UI's 500 ms status response.
        """
        with self._attention_lock:
            return {
                "available": bool(self._attention_snapshot["available"]),
                "iteration": self._attention_snapshot.get("iteration"),
                "metadata": dict(self._attention_snapshot.get("metadata") or {}),
                "views": {
                    name: {
                        "visualization_jpeg_base64": item["visualization_jpeg_base64"],
                        "heatmap": [list(row) for row in item["heatmap"]],
                    }
                    for name, item in self._attention_snapshot.get("views", {}).items()
                },
            }

    def _recording_prompt_snapshot(self) -> str:
        """Freeze the selected subtask prompt into recording metadata."""
        return self._prompt

    def control_actions(self) -> Dict[str, Any]:
        actions = super().control_actions()
        actions.update({
            "adjust_latency": lambda args: self._adjust_latency(int(args["delta"])),
            "adjust_move_steps": lambda args: self._adjust_move_steps(int(args["delta"])),
            "toggle_single_step": lambda args: self._on_key_s(),
            "step": lambda args: self._step_event.set(),
            "homing": lambda args: self._homing(),
        })
        if (self._policy_meta.get("attention_maps") or {}).get("enabled", False):
            actions["toggle_attention_video_recording"] = (
                lambda args: self._toggle_attention_video_recording()
            )
        # Keep the legacy configured action for older robot servers.  New X1Pro
        # servers expose the generic capability through SchedulerBase instead.
        if (
            self._lift_head_pose is not None
            and not self._robot_capabilities.get("robot_pose")
        ):
            actions["set_lift_head_pose"] = self._set_lift_head_pose
        if self._has_phase:
            actions["set_phase"] = lambda args: self._set_phase(int(args["phase"]))
            actions["toggle_phase_lock"] = lambda args: self._toggle_phase_lock()
        if self._prompts:
            actions["set_prompt"] = lambda args: self._set_prompt(int(args["index"]))
        if self._has_phase or self._prompts:
            # Same digit-key state machine as the terminal (`p` toggle).
            actions["press_digit"] = lambda args: self._on_digit(int(args["digit"]))
        if self._has_phase and self._prompts:
            actions["toggle_digit_mode"] = lambda args: self._toggle_digit_mode()
        return actions

    # ------------------------------------------------------------------
    # Build requests (subclass interface)
    # ------------------------------------------------------------------
    def build_obs_request(self) -> Dict[str, Any]:
        # Pending homing runs here — the iteration start, in the
        # scheduler thread, before any new observation is taken.
        if self._homing_requested:
            self._do_homing()

        # Snapshot latency for this iteration — the keyboard may change
        # it between calls; obs/act of one iteration must agree.  Fresh
        # autonomous start is snapshotted for the same reason: state,
        # interpolation anchor, and action slice must make one decision.
        self._iter_latency = self._latency_step
        self._iter_auto_starting = self._auto_starting
        self._iter_future = min(self._iter_latency, self._state_future_size)

        dt = self._state_step / self._policy_hz
        history_ts = [-i * dt for i in range(self._state_history_size, 0, -1)] + [0.0]
        future_ts = [(i + 1) * dt for i in range(self._iter_future)]

        req = {
            "cmd": "get_obs",
            "slave_state_ts": history_ts,
            "image_ts": [0.0],
        }

        # First autonomous iteration (startup, post-homing, or a
        # takeover mode switch into auto): the robot queue holds no
        # policy actions, so no master is requested at all — the state
        # is built in training's drop-master form (master := current
        # slave, mask=1) instead of relying on robot-side fallbacks.
        if not self._iter_auto_starting:
            req["master_state_ts"] = history_ts + future_ts
            # Anchor probe: the interpolation anchor in build_act_request
            # must be the command-chain tail — the pose where the new
            # chunk attaches (x2robot_infer_seq anchored at its local
            # ``master_queue[-1]``; here the queue lives on the robot).
            # When the model's future window does not reach the tail
            # (iter_future < iter_latency), fetch one extra master frame
            # for it; build_policy_obs strips it from the model state.
            #
            # The offset is a beyond-the-queue sentinel, NOT the
            # computed ``latency/policy_hz``: master offsets are
            # relative to the obs time base, which the slowest camera
            # drags behind wall clock (~100ms on x1), so a computed
            # offset lands short of the tail by exactly that lag.  Any
            # offset past the queue end clamps to the tail in the
            # robot's nearest-lookup — which is precisely the frame the
            # anchor wants, with no dependence on camera latency.
            self._anchor_probe = self._iter_future < self._iter_latency
            if self._anchor_probe:
                req["master_state_ts"] = req["master_state_ts"] + [60.0]
            req["wait_condition"] = {
                "action_queue_remaining": self._iter_latency * self._interpolate_factor,
            }
        else:
            self._anchor_probe = False

        if self._image_format is not None:
            req["image_format"] = self._image_format

        return req

    def build_policy_obs(self, robot_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Build (state_seq_len, state_width) state from the robot obs.

        Layout: [slave, master, ..., phase@phase_col, ..., mask@-1].
        Master comes from the robot's action queue; the phase is the
        scheduler-side scalar, filled into every row.  On the first
        autonomous iteration no master exists — the state takes
        training's drop-master form (master := current slave, mask=1
        on every row).
        """
        slave_seq = np.asarray(robot_obs["slave_state"], dtype=np.float32)
        slave_seq = np.concatenate(
            [slave_seq, np.repeat(slave_seq[-1:], self._state_future_size, axis=0)]
        )

        state = np.zeros((self._state_seq_len, self._state_width), dtype=np.float32)
        state[:, : self._slave_dim] = slave_seq

        if not self._iter_auto_starting:
            if "master_state" not in robot_obs:
                raise ValueError(
                    "master_state missing during steady autonomous execution"
                )
            master_seq = np.asarray(robot_obs["master_state"], dtype=np.float32)
            if self._anchor_probe:
                # Last frame is the anchor probe (queue tail) for
                # build_act_request — not part of the model state.
                master_seq = master_seq[:-1]
            master_pad = self._state_seq_len - len(master_seq)
            if master_pad > 0:
                master_seq = np.concatenate(
                    [master_seq, np.repeat(master_seq[-1:], master_pad, axis=0)]
                )
            state[:, self._slave_dim : self._master_end] = master_seq
            # Mask padded (inpainting) master frames
            if master_pad > 0:
                state[self._state_seq_len - master_pad :, -1] = 1.0
        else:
            # Training-style drop-master: every row's master is the
            # current slave pose.  The mask bit mirrors the training
            # augmentation: only checkpoints trained with
            # random_drop_master > 0 ever saw mask=1 — for one trained
            # without it (e.g. an s2m with dm=0) a set mask is an
            # out-of-distribution input that produces garbage first
            # chunks (measured at rest: 0.29m instantaneous jump with
            # mask=1 vs 0.003m with mask=0).  Metadata absent (legacy
            # checkpoints / mock) keeps the historical mask=1.
            current_slave = slave_seq[self._state_history_size]
            state[:, self._slave_dim : self._master_end] = current_slave
            dm = self._policy_meta.get("random_drop_master")
            if dm is None or dm > 0:
                state[:, -1] = 1.0

        # Snapshot the context epoch together with the inputs — if a
        # manual phase/prompt change lands while this chunk is being
        # inferred, the chunk's context is stale and it is dropped at
        # act time.
        self._iter_context_epoch = self._context_epoch

        if self._has_phase:
            # One phase for the whole window.
            state[:, self._phase_input_col] = self._phase
            self._log_phase_transition(self._phase)

        images = robot_obs["images"]
        if self._image_format is not None and self._image_format.get("encoding") == "jpeg":
            from robot_bridge.utils.image import decode_jpeg
            images = {name: decode_jpeg(data) for name, data in images.items()}

        policy_images = {
            "left_wrist_view": np.asarray(images["left_wrist_view"][-1], dtype=np.uint8),
            "face_view": np.asarray(images["face_view"][-1], dtype=np.uint8),
            "right_wrist_view": np.asarray(images["right_wrist_view"][-1], dtype=np.uint8),
        }
        # These arrays are newly decoded/selected for this inference and stay
        # valid until build_act_request pairs them with the returned maps.
        self._latest_policy_images = policy_images
        policy_prompt = self._prompt
        self._latest_policy_prompt = policy_prompt

        return {
            "images": policy_images,
            "prompt": policy_prompt,
            "state": state,
        }

    def _capture_attention_snapshot(self, policy_result: Dict[str, Any]):
        heatmaps = policy_result.get("action_attention_heatmaps")
        if not heatmaps:
            return

        from robot_bridge.utils.image import encode_jpeg

        views: Dict[str, Any] = {}
        overlays: Dict[str, np.ndarray] = {}
        for view_name, map_name, camera_label in _ATTENTION_CAMERAS:
            if map_name not in heatmaps or view_name not in self._latest_policy_images:
                continue
            heatmap = np.asarray(heatmaps[map_name], dtype=np.float32)
            if heatmap.ndim != 2:
                logger.warning("Ignoring %s attention map with shape %s", map_name, heatmap.shape)
                continue
            heatmap = np.nan_to_num(heatmap, nan=0.0, posinf=1.0, neginf=0.0)
            heatmap = np.clip(heatmap, 0.0, 1.0)
            image = self._latest_policy_images[view_name]
            overlay = self._render_attention_overlay(image, heatmap, camera_label)
            overlays[view_name] = overlay
            jpeg = encode_jpeg(overlay[None, ...], quality=88)[0]
            views[view_name] = {
                "visualization_jpeg_base64": base64.b64encode(jpeg).decode("ascii"),
                "heatmap": heatmap.tolist(),
            }

        if not views:
            return
        with self._attention_lock:
            self._attention_snapshot = {
                "available": True,
                "iteration": self._iteration,
                "metadata": dict(policy_result.get("action_attention_metadata") or {}),
                "views": views,
            }
        self._enqueue_attention_video_frame(overlays)

    @staticmethod
    def _render_attention_overlay(
        image: np.ndarray,
        heatmap: np.ndarray,
        camera_label: str,
    ) -> np.ndarray:
        """Render a labelled 60/40 RGB + JET overlay like OVIR-3D.

        OVIR-3D builds inspectable OpenCV panels server-side before handing a
        finished RGB image to its Web viewer. Doing the same here gives every
        browser identical interpolation, colour mapping and alpha blending.
        """
        import cv2

        rgb = np.asarray(image, dtype=np.uint8)
        h, w = rgb.shape[:2]
        smooth = cv2.resize(
            np.asarray(heatmap, dtype=np.float32),
            (w, h),
            interpolation=cv2.INTER_CUBIC,
        )
        heat_u8 = np.rint(np.clip(smooth, 0.0, 1.0) * 255.0).astype(np.uint8)
        heat_bgr = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)
        heat_rgb = cv2.cvtColor(heat_bgr, cv2.COLOR_BGR2RGB)
        overlay = cv2.addWeighted(rgb, 0.6, heat_rgb, 0.4, 0.0)

        # A translucent header keeps the camera identity readable in both the
        # live UI and the saved mosaic video, independent of scene brightness.
        header_height = min(34, h)
        header = overlay[:header_height].copy()
        black = np.zeros_like(header)
        overlay[:header_height] = cv2.addWeighted(header, 0.35, black, 0.65, 0.0)
        origin = (10, min(24, max(12, h - 4)))
        cv2.putText(
            overlay, camera_label, origin, cv2.FONT_HERSHEY_SIMPLEX,
            0.58, (0, 0, 0), 3, cv2.LINE_AA,
        )
        cv2.putText(
            overlay, camera_label, origin, cv2.FONT_HERSHEY_SIMPLEX,
            0.58, (255, 255, 255), 1, cv2.LINE_AA,
        )
        return overlay

    def _toggle_attention_video_recording(self):
        with self._attention_video_lock:
            recording = self._attention_video_recording
        if recording:
            self._stop_attention_video_recording(reason="operator")
        else:
            self._start_attention_video_recording()

    def _start_attention_video_recording(self):
        with self._attention_video_lock:
            if self._attention_video_recording:
                return
            self._attention_video_dir.mkdir(parents=True, exist_ok=True)
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
            path = self._attention_video_dir / f"{stamp}_{self._model_name()}_attention.mp4"
            frame_queue = queue.Queue()
            metadata = {
                "fps": _ATTENTION_VIDEO_FPS,
                "frame_semantics": "one_frame_per_policy_chunk_no_repeats",
                "video_prompt_semantics": "selected_prompt_per_policy_chunk",
                "camera_order": [name for name, _, _ in _ATTENTION_CAMERAS],
                "camera_labels": [label for _, _, label in _ATTENTION_CAMERAS],
                "model_name": self._model_name(),
                "policy_dir": self._policy_meta.get("policy_dir"),
                "prompt_at_start": self._prompt,
                "attention": dict(self._policy_meta.get("attention_maps") or {}),
                "started_at": datetime.now().isoformat(timespec="milliseconds"),
            }
            self._attention_video_recording = True
            self._attention_video_queue = frame_queue
            self._attention_video_path = path
            self._attention_video_frames = 0
            self._attention_video_error = None
            self._attention_video_metadata = metadata
            thread = threading.Thread(
                target=self._attention_video_worker,
                args=(frame_queue, path, metadata),
                name="attention-video-writer",
                daemon=True,
            )
            self._attention_video_thread = thread
            thread.start()
        logger.info(
            "Attention video recording started: %s (one frame/chunk, %.1f FPS)",
            path, _ATTENTION_VIDEO_FPS,
        )

    def _stop_attention_video_recording(self, *, reason=""):
        with self._attention_video_lock:
            frame_queue = self._attention_video_queue
            thread = self._attention_video_thread
            if frame_queue is None:
                self._attention_video_recording = False
                return
            self._attention_video_recording = False
            self._attention_video_queue = None
        frame_queue.put(None)
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=10.0)
            if thread.is_alive():
                logger.warning("Attention video writer did not stop within 10 seconds")
        if reason:
            logger.info("Attention video recording stopped (%s)", reason)

    def _enqueue_attention_video_frame(self, overlays: Dict[str, np.ndarray]):
        with self._attention_video_lock:
            if not self._attention_video_recording or self._attention_video_queue is None:
                return
            frame_queue = self._attention_video_queue

        ordered = []
        target_shape = None
        for view_name, _, _ in _ATTENTION_CAMERAS:
            frame = overlays.get(view_name)
            if frame is None:
                logger.warning("Attention video skipped chunk: missing %s", view_name)
                return
            if target_shape is None:
                target_shape = frame.shape[:2]
            elif frame.shape[:2] != target_shape:
                import cv2
                frame = cv2.resize(
                    frame, (target_shape[1], target_shape[0]), interpolation=cv2.INTER_AREA
                )
            ordered.append(frame)

        # Exactly one queue item per policy result; the writer has no timer and
        # never duplicates the latest frame. Capture the prompt in the same
        # queue item so a UI prompt switch labels the very next inferred chunk.
        frame_queue.put((
            np.hstack(ordered),
            getattr(self, "_latest_policy_prompt", self._prompt),
        ))

    @staticmethod
    def _add_attention_video_prompt_header(
        image: np.ndarray,
        prompt: str,
    ) -> np.ndarray:
        """Add the prompt associated with this chunk above its camera mosaic."""
        import cv2

        rgb = np.asarray(image, dtype=np.uint8)
        height, width = rgb.shape[:2]
        font = cv2.FONT_HERSHEY_SIMPLEX
        font_scale = min(0.8, max(0.35, width * 0.8 / 1800.0))
        thickness = 1 if font_scale < 0.6 else 2
        text = f"PROMPT: {prompt or '(empty)'}"
        available_width = max(1, width - 24)

        # Keep the complete prompt when it fits. For unusually narrow output,
        # truncate only the rendered title; the full value remains in JSON.
        if cv2.getTextSize(text, font, font_scale, thickness)[0][0] > available_width:
            suffix = "..."
            while text and cv2.getTextSize(
                text + suffix, font, font_scale, thickness
            )[0][0] > available_width:
                text = text[:-1]
            text += suffix

        text_size, baseline = cv2.getTextSize(text, font, font_scale, thickness)
        header_height = max(36, text_size[1] + baseline + 20)
        output = np.zeros((height + header_height, width, 3), dtype=np.uint8)
        output[header_height:] = rgb
        origin = (12, (header_height + text_size[1]) // 2)
        cv2.putText(
            output, text, origin, font, font_scale,
            (255, 255, 255), thickness, cv2.LINE_AA,
        )
        return output

    def _attention_video_worker(self, frame_queue, path: Path, metadata: Dict[str, Any]):
        import cv2

        writer = None
        frames = 0
        error = None
        try:
            while True:
                item = frame_queue.get()
                if item is None:
                    break
                rgb, prompt = item
                rgb = self._add_attention_video_prompt_header(rgb, prompt)
                height, width = rgb.shape[:2]
                if writer is None:
                    writer = cv2.VideoWriter(
                        str(path),
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        _ATTENTION_VIDEO_FPS,
                        (width, height),
                    )
                    if not writer.isOpened():
                        raise RuntimeError(f"Unable to create attention video: {path}")
                writer.write(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                frames += 1
                with self._attention_video_lock:
                    self._attention_video_frames = frames
        except Exception as exc:
            error = str(exc)
            logger.exception("Attention video writer failed")
        finally:
            if writer is not None:
                writer.release()
            completed_at = datetime.now().isoformat(timespec="milliseconds")
            if frames:
                sidecar = {
                    **metadata,
                    "completed_at": completed_at,
                    "frames": frames,
                    "video_path": str(path),
                }
                try:
                    path.with_suffix(".json").write_text(
                        json.dumps(sidecar, ensure_ascii=False, indent=2) + "\n",
                        encoding="utf-8",
                    )
                except Exception:
                    logger.exception("Writing attention video metadata failed")
            with self._attention_video_lock:
                # Do not let a timed-out old writer clobber a newer recording.
                if self._attention_video_thread is threading.current_thread():
                    self._attention_video_recording = False
                    self._attention_video_thread = None
                    self._attention_video_path = None
                    self._attention_video_metadata = None
                if self._attention_video_queue is frame_queue:
                    self._attention_video_queue = None
                self._attention_video_error = error
                if frames:
                    self._attention_video_last_path = str(path)
            if frames:
                logger.info(
                    "Attention video saved: %s (%d chunk frames @ %.1f FPS)",
                    path, frames, _ATTENTION_VIDEO_FPS,
                )

    def _shutdown(self):
        self._stop_attention_video_recording(reason="scheduler shutdown")
        super()._shutdown()

    def _log_phase_transition(self, current_phase: float):
        rounded = int(round(current_phase))
        if rounded != self._last_logged_phase:
            label = self._phase_labels.get(str(rounded), "")
            source = "locked" if self._phase_locked else "model"
            logger.info(
                "Phase %s → %d %s(%s)",
                self._last_logged_phase, rounded,
                f"({label}) " if label else "", source,
            )
            self._last_logged_phase = rounded

    def build_act_request(self, policy_result: Dict[str, Any], robot_obs: Dict[str, Any]) -> Dict[str, Any]:
        """Skip latency steps, record phases, interpolate, execute.

        Non-blocking: the next get_obs's wait_condition provides the
        pipeline timing.
        """
        self._capture_attention_snapshot(policy_result)
        actions = np.asarray(policy_result["actions"], dtype=np.float32)

        # The returned width must match the checkpoint's declared
        # data-space action dim — a mismatch means the mode/projection
        # resolution above is out of sync with what the server actually
        # does, and any slice of it would execute garbage.
        if self._wire_action_dim is not None and actions.shape[-1] != self._wire_action_dim:
            raise ValueError(
                f"Policy returned actions of width {actions.shape[-1]}, but "
                f"checkpoint metadata declares action_dim="
                f"{self._wire_action_dim} (mode={self._policy_meta.get('mode')!r})."
            )
        lo, hi = self._action_cols
        if actions.shape[-1] < hi:
            raise ValueError(
                f"Policy returned actions of width {actions.shape[-1]}, too "
                f"narrow for the executable columns [{lo}, {hi})."
            )

        # Latency skipping is only valid while an older chunk executes
        # during inference.  Fresh auto (startup, post-homing, or a
        # takeover→auto transition) has no older chunk and holds still,
        # so its first executable prediction is action 0.
        start = 0 if self._iter_auto_starting else self._iter_latency
        end = start + self._move_steps
        master_actions = actions[start:end, lo:hi]

        # Interpolation anchor: the command-chain tail — the pose where
        # this chunk attaches (x2robot_infer_seq's ``master_queue[-1]``).
        # The last fetched master frame is exactly that: either the
        # anchor probe (iter_future < iter_latency, see
        # build_obs_request) or the last future frame (which reaches
        # the tail when iter_future == iter_latency).  On the first
        # autonomous iteration there is no master — the robot rests at
        # the measured slave pose, so anchor there.
        if not self._iter_auto_starting:
            if "master_state" not in robot_obs:
                raise ValueError(
                    "master_state missing during steady autonomous execution"
                )
            anchor = np.asarray(robot_obs["master_state"], dtype=np.float32)[-1]
        else:
            anchor = np.asarray(robot_obs["slave_state"], dtype=np.float32)[-1]

        if self._iter_auto_starting:
            action0 = actions[0, lo:hi]
            latency_index = min(self._iter_latency, len(actions) - 1)
            latency_action = actions[latency_index, lo:hi]

            def _position_delta(target):
                return (
                    float(np.linalg.norm(target[:3] - anchor[:3])),
                    float(np.linalg.norm(target[7:10] - anchor[7:10])),
                )

            a0_left, a0_right = _position_delta(action0)
            al_left, al_right = _position_delta(latency_action)
            logger.info(
                "Fresh autonomous boundary: drop-master state, anchor=measured_slave, "
                "start=action[0]; position delta action[0]=(L %.3fm, R %.3fm), "
                "action[%d]=(L %.3fm, R %.3fm)",
                a0_left, a0_right, latency_index, al_left, al_right,
            )
        interp_input = np.concatenate([[anchor], master_actions])

        if self._interpolate_factor > 1:
            exec_actions = interpolate_actions(interp_input, self._interpolate_factor)[1:]
        else:
            exec_actions = master_actions

        # A stale context (pending homing/mode switch, or a manual
        # phase override that landed mid-inference) invalidates this
        # chunk.  Checked both before and after the single-step gate
        # (the request may arrive while waiting there; requesters set
        # the step event to release the gate).
        if self._chunk_invalidated():
            logger.info("Dropping computed chunk (stale context)")
            return None

        if self._single_step:
            logger.info("Single-step: press Enter to execute")
            self._step_event.clear()
            self._step_event.wait()
            if self._chunk_invalidated():
                logger.info("Dropping computed chunk (stale context)")
                return None

        # Advance the phase to the prediction of the step that will be
        # executing at the next observation (end - latency - 1); only
        # for chunks that actually execute — a dropped chunk never
        # touches the phase.  While locked, the manual value stays.
        if self._has_phase and not self._phase_locked:
            cur_at_next_obs = max(end - self._iter_latency - 1, start)
            self._phase = float(actions[cur_at_next_obs, self._phase_output_col])

        self._auto_starting = False

        return {"cmd": "execute", "actions": {"arms": exec_actions}, "blocking": False}
