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

import logging
import threading
import time
from typing import Any, Dict

import numpy as np
from scipy.spatial.transform import Rotation as R

from robot_bridge.scheduler.base import SchedulerBase
from robot_bridge.utils.keyboard import KeyboardListener

logger = logging.getLogger(__name__)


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
        state_history_size: int = None,
        state_future_size: int = None,
        state_step: int = None,
        policy_hz: float = None,
        image_format: dict = None,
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
        self._state_history_size = state_history_size
        self._state_future_size = state_future_size
        self._state_step = state_step
        self._policy_hz = policy_hz
        self._image_format = image_format

        # Interactive state.  Interactive deployments always start
        # paused (single-step mode): nothing executes until the
        # operator releases the first step or turns single-step off.
        # debug_iterations > 0 means an unattended batch run (smoke
        # tests, CI) — no operator, so no pause.
        self._single_step = debug_iterations == 0
        self._step_event = threading.Event()
        self._homing_requested = False
        self._back_lock = threading.RLock()
        self._back_state = {"phase": "idle", "operation_id": None}
        self._back_results = {}
        self._back_cancelled = threading.Event()
        self._back_invalidating = False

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

        key_state = self._policy_meta.get("key_state")
        self._has_phase = key_state is not None
        if self._has_phase:
            self._phase_col = int(key_state["phase_dim_index"])
            self._master_end = int(key_state.get("base_sm2sm_dim", 2 * self._slave_dim))
            self._phase_labels = key_state.get("phase_labels") or {}
        else:
            self._phase_col = None
            self._master_end = 2 * self._slave_dim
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
        if self._prompt_config is not None:
            self._prompt = self._prompt_config
        else:
            self._prompt = self._prompts[0] if self._prompts else ""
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

    def _set_prompt(self, index: int):
        if not 0 <= index < len(self._prompts):
            logger.warning(
                "No prompt %d (checkpoint has %d prompts)", index, len(self._prompts)
            )
            return
        self._apply_prompt(self._prompts[index])

    def _set_prompt_text(self, prompt: str):
        """Set the literal policy instruction, independent of training metadata."""
        if not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 2000:
            raise ValueError("prompt must be nonempty text (maximum 2000 characters)")
        self._apply_prompt(prompt.strip())

    def _apply_prompt(self, prompt: str):
        if prompt == self._prompt:
            return
        self._prompt = prompt
        self._context_epoch += 1
        logger.info("Prompt → %s", self._prompt)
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

    def _homing(self):
        """Request homing = task reset (keyboard/UI thread).

        Only sets flags: the actual robot call and pipeline reset run
        in the scheduler thread at the next iteration start
        (:meth:`_do_homing`), so no in-flight state is mutated
        concurrently.  Forces pause first; a chunk waiting at the
        single-step gate is released and dropped.
        """
        if self._back_pending():
            raise RuntimeError("cancel back before homing")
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
        if self._homing_requested or self._back_pending() or self._back_invalidating:
            return True
        return self._context_epoch != self._iter_context_epoch

    def _back_pending(self):
        return self._back_state["phase"] in {"queued", "running"}

    def _back(self, args):
        from uuid import uuid4
        operation_id = args.get("operation_id") or uuid4().hex
        if not isinstance(operation_id, str) or len(operation_id) > 128:
            raise ValueError("invalid back operation_id")
        with self._back_lock:
            if self._back_state.get("operation_id") == operation_id:
                return {"back": dict(self._back_state)}
            if operation_id in self._back_results:
                return {"back": dict(self._back_results[operation_id])}
            if self._homing_requested or self._back_pending() or self._controller_gain_busy or self._controller_gain_fault:
                raise RuntimeError("another recovery or controller operation is in progress")
            if self._back_state.get("operation_id"):
                self._back_results[self._back_state["operation_id"]] = dict(self._back_state)
            self._single_step = True
            self._context_epoch += 1
            self._back_invalidating = True
            self._back_cancelled.clear()
            self._back_state = {"phase": "queued", "operation_id": operation_id}
            self._step_event.set()  # Release and discard any paused prediction.
            return {"back": dict(self._back_state)}

    def _cancel_back(self, args):
        # Signal first even if dispatch is awaiting its acknowledgement. The
        # lock orders that dispatch before the caller's subsequent queue cut.
        operation_id = args.get("operation_id")
        if not operation_id or operation_id == self._back_state.get("operation_id"):
            self._back_cancelled.set()
        with self._back_lock:
            operation_id = args.get("operation_id")
            if operation_id and operation_id != self._back_state.get("operation_id"):
                raise ValueError("stale back operation_id")
            self._single_step = True
            self._back_invalidating = True
            self._context_epoch += 1
            self._back_cancelled.set()
            if self._back_state["phase"] == "queued":
                self._back_state = {**self._back_state, "phase": "cancelled", "error": "back cancelled"}
            self._step_event.set()
            return {"back": dict(self._back_state)}

    def _do_back(self):
        """Run at the iteration boundary; RPCs are short, recovery is polled."""
        with self._back_lock:
            if self._back_state["phase"] != "queued" or self._back_cancelled.is_set():
                return
            operation_id = self._back_state["operation_id"]
            self._back_state = {**self._back_state, "phase": "running"}
        failure_details = {}
        try:
            with self._back_lock:
                if self._back_cancelled.is_set():
                    raise RuntimeError("back cancelled")
                response = self._robot_client.call({"cmd": "back", "operation_id": operation_id,
                                                    "policy_hz": self._policy_hz})
            if response.get("status") != "ok":
                raise RuntimeError(str(response))
            deadline = time.monotonic() + 600
            while True:
                if self._back_cancelled.is_set():
                    raise RuntimeError("back cancelled")
                response = self._robot_client.call({"cmd": "back_status"})
                state = response.get("back", {})
                if response.get("status") != "ok" or state.get("operation_id") != operation_id:
                    raise RuntimeError(f"invalid back status: {response}")
                if state.get("phase") in {"completed", "failed", "cancelled"}:
                    if state["phase"] != "completed":
                        failure_details = {key: state[key] for key in ("error_code", "diagnostics") if key in state}
                        raise RuntimeError(state.get("error", "back failed"))
                    self._phase = float(self._initial_phase)
                    self._phase_locked = False
                    self._context_epoch += 1
                    self._auto_starting = True
                    self._last_logged_phase = None
                    with self._back_lock:
                        if self._back_cancelled.is_set():
                            raise RuntimeError("back cancelled")
                        self._back_state = dict(state)
                    break
                if time.monotonic() >= deadline:
                    raise RuntimeError("back timed out")
                self._back_cancelled.wait(0.05)
        except Exception as exc:
            try:
                self._robot_client.call({"cmd": "clear_actions"})
            except Exception:
                logger.exception("Failed to clear actions after back failure")
            self._back_state = {"phase": "cancelled" if self._back_cancelled.is_set() else "failed",
                                "operation_id": operation_id, "error": str(exc), **failure_details}
            logger.error("Back failed: %s", exc)
        finally:
            self._single_step = True
            self._step_event.clear()

    # ------------------------------------------------------------------
    # Control plane (same methods as the keyboard shortcuts)
    # ------------------------------------------------------------------
    def get_status(self) -> Dict[str, Any]:
        status = super().get_status()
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
            "back": dict(self._back_state),
        })
        return status

    def control_actions(self) -> Dict[str, Any]:
        actions = super().control_actions()
        actions.update({
            "set_prompt_text": lambda args: self._set_prompt_text(args.get("prompt")),
            "adjust_latency": lambda args: self._adjust_latency(int(args["delta"])),
            "adjust_move_steps": lambda args: self._adjust_move_steps(int(args["delta"])),
            "toggle_single_step": lambda args: self._on_key_s(),
            "step": lambda args: self._step_event.set(),
            "homing": lambda args: self._homing(),
        })
        if self._robot_capabilities.get("back"):
            actions["back"] = self._back
            actions["cancel_back"] = self._cancel_back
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
        if self._back_pending():
            self._do_back()
        # Keep cancelled requests invalidating until this boundary too. An
        # observation built concurrently with request+cancel can otherwise
        # snapshot the new epoch and make its old prediction look current.
        self._back_invalidating = False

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
            state[:, self._phase_col] = self._phase
            self._log_phase_transition(self._phase)

        images = robot_obs["images"]
        if self._image_format is not None and self._image_format.get("encoding") == "jpeg":
            from robot_bridge.utils.image import decode_jpeg
            images = {name: decode_jpeg(data) for name, data in images.items()}

        return {
            "images": {
                "left_wrist_view": np.asarray(images["left_wrist_view"][-1], dtype=np.uint8),
                "face_view": np.asarray(images["face_view"][-1], dtype=np.uint8),
                "right_wrist_view": np.asarray(images["right_wrist_view"][-1], dtype=np.uint8),
            },
            "prompt": self._prompt,
            "state": state,
        }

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
            self._phase = float(actions[cur_at_next_obs, self._phase_col])

        self._auto_starting = False

        return {"cmd": "execute", "actions": {"arms": exec_actions}, "blocking": False}
