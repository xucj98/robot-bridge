"""Offline dataset controller — replays recorded episodes for evaluation.

Pretends to be a physical robot by serving observations from recorded
data and collecting predicted actions for pred-vs-GT comparison.

Dataset format (per episode directory)::

    episode_name/
    ├── episode_name.json       # frame data (master/follow poses, grippers)
    ├── anno/subtask_human.json # optional phase key-frame annotation
    ├── faceImg.mp4             # face camera
    ├── leftImg.mp4             # left wrist camera
    └── rightImg.mp4            # right wrist camera

Frame rate:  the raw episodes may be recorded at a higher rate (e.g.
30 fps) than the model was trained on (e.g. 20 fps).  ``control_hz``
defines the replay ("target") timeline; every episode gets a
target→source frame mapping (same algorithm as openpi's
``x2robot_offline_test.py``) and all frame pointers, ``*_ts`` offsets
and action steps live on the target timeline.  ``control_hz`` is
normally pushed by the scheduler via the ``configure`` command
(taken from the policy checkpoint metadata); if unset, the source
frame rate is used.

Phase (key-state) support:  when a ``key_state`` spec is configured
(also pushed via ``configure``), each episode's key-frame annotation
is parsed into phase boundaries; ``get_obs`` can then serve a
``phase_ts`` query and ``execute`` accepts a predicted ``phase``
sequence which is evaluated against the ground truth.

Execution model:  ``execute`` pushes actions into a virtual queue.
``blocking=True`` drains the queue immediately (sync simulation).
With ``blocking=False`` the queue is drained lazily by the next
``get_obs`` whose ``wait_condition {"action_queue_remaining": N}``
leaves N actions in the queue (async simulation) — those remaining
actions represent the not-yet-executed future, and can be served as
future master states.  Each drained action advances the target frame
pointer by one and is recorded for pred-vs-GT comparison.

Context sources (configure params):
    master_source / phase_source: "dataset" or "last_infer".
      - dataset:    master/phase served from ground-truth frames
                    (idealized context).
      - last_infer: served from previously executed predictions
                    (past) and the pending queue (future), simulating
                    the real deployment where the model consumes its
                    own outputs and errors accumulate.  Frames before
                    the first prediction fall back to GT master
                    (the master arm's real initial pose) and phase 0.

The controller iterates through episodes sequentially; on episode end
a pred-vs-GT plot and metrics are saved and ``metrics.json`` is
updated.  When no episodes remain, ``get_obs`` returns
``{"offline_dataset_status": "dataset_done"}``.

Requires ``opencv-python`` and ``matplotlib`` (lazy-imported).
"""

import glob
import itertools
import json
import logging
import os
from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

from robot_bridge.robot.controllers.base import RobotControllerBase

logger = logging.getLogger(__name__)


# Raw-memory sidecars are shared, immutable conversion artifacts.  A launcher
# creates one controller per recorded episode, so retain one parsed view per
# process instead of reparsing a large sidecar for every episode/model pair.
_MEMORY_SIDECAR_CACHE: dict[Path, tuple[tuple[int, int], dict[str, Mapping[str, Any]]]] = {}


def _sidecar_entries(path: str | Path) -> dict[str, Mapping[str, Any]]:
    source = Path(path).expanduser().resolve()
    stat = source.stat()
    stamp = (stat.st_mtime_ns, stat.st_size)
    cached = _MEMORY_SIDECAR_CACHE.get(source)
    if cached is not None and cached[0] == stamp:
        return cached[1]

    payload = json.loads(source.read_text(encoding="utf-8"))
    episodes = payload.get("episodes") if isinstance(payload, Mapping) else None
    if not isinstance(episodes, list):
        raise ValueError(f"Memory sidecar {source} has no episodes list")
    entries: dict[str, Mapping[str, Any]] = {}
    for entry in episodes:
        if not isinstance(entry, Mapping):
            raise ValueError(f"Memory sidecar {source} has a non-mapping episode entry")
        source_episode = entry.get("source_episode_path")
        if not isinstance(source_episode, str) or not source_episode:
            raise ValueError(f"Memory sidecar {source} episode has no source_episode_path")
        name = Path(source_episode).name
        if not name or name in entries:
            raise ValueError(f"Memory sidecar {source} repeats or has an invalid source episode name")
        entries[name] = entry
    _MEMORY_SIDECAR_CACHE[source] = (stamp, entries)
    return entries


def _integer_vector(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a non-empty list of integer indices")
    if any(isinstance(item, bool) or not isinstance(item, int) for item in value):
        raise ValueError(f"{name} must contain only integer indices")
    return np.asarray(value, dtype=np.int64)


def _memory_sidecar_timeline(
    entry: Mapping[str, Any], episode_name: str, *, source_frame_count: int | None = None
) -> tuple[np.ndarray, np.ndarray, Mapping[str, Any], float]:
    """Validate the converter's one clock for observations, actions, and memory."""

    memory = entry.get("memory")
    if not isinstance(memory, Mapping):
        raise ValueError(f"Memory sidecar entry for {episode_name} has no memory mapping")
    alignment = memory.get("time_alignment")
    if not isinstance(alignment, Mapping):
        raise ValueError(f"Memory sidecar entry for {episode_name} has no time_alignment mapping")

    selected = _integer_vector(entry.get("video_source_frame_indices"), "video_source_frame_indices")
    query = _integer_vector(alignment.get("source_frame_indices"), "memory.time_alignment.source_frame_indices")
    action = _integer_vector(
        alignment.get("action_source_frame_indices"), "memory.time_alignment.action_source_frame_indices"
    )
    if len(selected) != len(query) + 1 or not np.array_equal(query, selected[:-1]):
        raise ValueError(f"Memory sidecar entry for {episode_name} does not share the observation query clock")
    if len(action) != len(query) or not np.array_equal(action, selected[1:]):
        raise ValueError(f"Memory sidecar entry for {episode_name} does not preserve next-observation action alignment")
    if np.any(np.diff(selected) <= 0):
        raise ValueError(f"Memory sidecar entry for {episode_name} source frames must be strictly increasing")
    if source_frame_count is not None and (selected[0] < 0 or selected[-1] >= source_frame_count):
        raise ValueError(f"Memory sidecar entry for {episode_name} references a source frame outside the raw episode")

    target_fps = alignment.get("target_fps")
    if isinstance(target_fps, bool) or not isinstance(target_fps, (int, float)) or target_fps <= 0:
        raise ValueError(f"Memory sidecar entry for {episode_name} has an invalid target_fps")
    return selected, action, memory, float(target_fps)


def memory_sidecar_episode_summary(path: str | Path, episode_names: List[str]) -> list[dict[str, Any]]:
    """Validate selected entries without loading a policy or touching raw videos."""

    entries = _sidecar_entries(path)
    summary = []
    for name in episode_names:
        if name not in entries:
            raise ValueError(f"Memory sidecar {Path(path)} has no entry for {name}")
        selected, _action, _memory, target_fps = _memory_sidecar_timeline(entries[name], name)
        summary.append(
            {
                "episode": name,
                "query_count": len(selected) - 1,
                "target_fps": target_fps,
                "first_source_frame": int(selected[0]),
                "terminal_source_frame": int(selected[-1]),
            }
        )
    return summary


class _MemoryV1OfflineEvaluation:
    """Training-sample GT for offline metrics; it is never exposed to policy input."""

    def __init__(
        self,
        memory_config: Mapping[str, Any],
        sidecar_path: str | Path,
        episode_name: str,
        source_frame_count: int,
    ):
        try:
            from openpi_client.memory_config import EpisodeMemoryData, load_memory_config
        except ImportError as exc:  # pragma: no cover - environment failure
            raise RuntimeError(
                "Memory v1 offline evaluation requires the light openpi_client package"
            ) from exc

        entries = _sidecar_entries(sidecar_path)
        if episode_name not in entries:
            raise ValueError(f"Memory sidecar {sidecar_path} has no entry for {episode_name}")
        selected, action_sources, memory, target_fps = _memory_sidecar_timeline(
            entries[episode_name], episode_name, source_frame_count=source_frame_count
        )
        resolved = load_memory_config(memory_config)
        spec = resolved.compile_model_spec()
        series = memory.get("series")
        if not isinstance(series, Mapping):
            raise ValueError(f"Memory sidecar entry for {episode_name} has no memory series")
        canonical = resolved.to_dict()
        robot_key = canonical["protocol"]["action"]["robot_target"]["key"]
        if robot_key not in series or len(series[robot_key]) != len(selected):
            raise ValueError(
                f"Memory sidecar entry for {episode_name} must contain an M+1 {robot_key!r} series"
            )
        if any(len(values) != len(selected) for values in series.values()):
            raise ValueError(f"Memory sidecar entry for {episode_name} series do not share its M+1 clock")
        referenced_series = {
            field["reference"]["key"]
            for field in canonical["memory"]
            if field["reference"]["kind"] == "series"
        }
        availability = memory.get("availability") or {}
        if not isinstance(availability, Mapping):
            raise ValueError(f"Memory sidecar entry for {episode_name} availability must be a mapping")

        self.spec = spec
        self.target_fps = target_fps
        self.source_timeline = selected
        self.action_source_indices = action_sources
        self._resolved = resolved
        self._episode = EpisodeMemoryData(
            series=series,
            availability={key: value for key, value in availability.items() if key in referenced_series},
            constants=memory.get("constants") or {},
            events=memory.get("events") or {},
            tail=memory.get("tail"),
        )
        self._samples: dict[int, Any] = {}

    @property
    def query_count(self) -> int:
        return len(self.source_timeline) - 1

    @property
    def prediction_shape(self) -> tuple[int, int]:
        rows = self.spec.action_horizon if self.spec.target_layout == "action_rows" else 1
        return rows, len(self.spec.field_names)

    def sample(self, query_index: int) -> Any:
        if not 0 <= query_index < self.query_count:
            raise ValueError(f"Memory query index {query_index} is outside this episode")
        if query_index not in self._samples:
            # Training's random lag only affects input conditioning.  Targets,
            # masks, and action rows below are independent of this seed.
            self._samples[query_index] = self._resolved.make_training_sample(
                self._episode, query_index, np.random.default_rng(0)
            )
        return self._samples[query_index]


@dataclass(frozen=True)
class _MemoryV1QueueRecord:
    """One action row plus the semantic prediction that produced it."""

    query_index: int
    model_row: int
    prediction_ids: np.ndarray


def _build_slave_state(frame: dict) -> np.ndarray:
    """Build (14,) slave_state from a frame dict."""
    return np.concatenate([
        frame["follow_left_position"], frame["follow_left_rotation"],
        [frame["follow_left_gripper"]],
        frame["follow_right_position"], frame["follow_right_rotation"],
        [frame["follow_right_gripper"]],
    ]).astype(np.float32)


def _build_master_state(frame: dict) -> np.ndarray:
    """Build (14,) master_state (GT action) from a frame dict."""
    return np.concatenate([
        frame["master_left_position"], frame["master_left_rotation"],
        [frame["master_left_gripper"]],
        frame["master_right_position"], frame["master_right_rotation"],
        [frame["master_right_gripper"]],
    ]).astype(np.float32)


def source_indices_for_target_frames(
    source_frame_count: int,
    source_fps: float,
    target_fps: float,
) -> np.ndarray:
    """Map the target (training-rate) timeline to raw frame indices.

    Same algorithm as openpi's x2robot_offline_test.py so offline e2e
    results are comparable.
    """
    target_frame_count = int(np.ceil(source_frame_count * target_fps / source_fps))
    target_indices = np.arange(target_frame_count, dtype=np.float64)
    source_indices = np.rint(target_indices * source_fps / target_fps).astype(np.int64)
    return np.clip(source_indices, 0, source_frame_count - 1)


def _phase_ids_for_indices(frame_indices: np.ndarray, phase_boundaries: tuple) -> np.ndarray:
    boundaries = np.asarray(phase_boundaries, dtype=np.int64)
    phase_ids = np.searchsorted(boundaries, frame_indices, side="right") - 1
    return np.clip(phase_ids, 0, len(boundaries) - 1).astype(np.float32)


def _load_phase_boundaries(
    annotation_path: Path,
    ordered_key_frame_specs: List[List[Any]],
) -> tuple:
    """Parse a key-frame annotation into monotonic phase boundaries.

    Boundaries are source frame indices, unclamped — clamp to the
    episode length when the episode is loaded.
    """
    annotation = json.loads(annotation_path.read_text(encoding="utf-8"))
    boundaries = []
    for spec in ordered_key_frame_specs:
        if not isinstance(spec, (list, tuple)) or len(spec) != 2:
            raise ValueError(f"invalid ordered key frame spec: {spec!r}")
        key, index = str(spec[0]), int(spec[1])
        values = annotation.get(key)
        if not isinstance(values, list) or len(values) <= index:
            raise ValueError(f"missing key frame: {key}[{index}]")
        try:
            frame_index = round(float(values[index]))
        except (TypeError, ValueError) as exc:
            raise ValueError(f"invalid key frame: {key}[{index}]={values[index]!r}") from exc
        boundaries.append(max(frame_index, 0))
    if not boundaries:
        raise ValueError("ordered_key_frame_specs is empty")
    if any(left > right for left, right in itertools.pairwise(boundaries)):
        raise ValueError(f"key frames are not monotonic: {boundaries}")
    return tuple(boundaries)


def _drawer_memory_targets(ep_path: Path, memory: dict, source_indices: np.ndarray):
    """Reproduce drawer v2 supervision; annotations are evaluation-only."""
    fields = memory["fields"]
    if [f["name"] for f in fields] != ["completed_layers", "drawer_target"]:
        raise ValueError("S2M offline evaluation requires drawer v2 memory fields")
    spec = fields[1]["annotation"]
    if spec["range_semantics"] != "half_open":
        raise ValueError("Drawer annotations must use half-open source-frame intervals")
    annotation = json.loads((ep_path / spec["relative_path"]).read_text())
    intervals = []
    for kind in ("observe", "execution"):
        for key, label in spec[f"{kind}_labels"].items():
            if key in annotation:
                start, end = annotation[key]
                if not 0 <= start < end:
                    raise ValueError(f"Invalid drawer interval: {key}")
                intervals.append((start, end, kind, fields[1]["labels"].index(label)))
    executions = sorted(i for i in intervals if i[2] == "execution")
    targets = np.zeros((int(source_indices[-1]) + 1, 2), dtype=np.int32)
    valid = np.ones_like(targets, dtype=bool)
    events = {}
    for start, end, kind, item in intervals:
        events.setdefault(start, []).append((1, kind, item, end))
        if kind == "execution":
            events.setdefault(end, []).append((0, kind, item, end))
    current = 0
    for frame in range(len(targets)):
        for order, kind, item, end in sorted(events.get(frame, [])):
            if order == 0:
                if current == item:
                    current = 0
            else:
                if kind == "execution" and current != item:
                    valid[frame:end, 1] = False
                current = item
        targets[frame, 1] = current
    for rank, (start, end, _, item) in enumerate(executions):
        targets[end:, 0] = rank + 1
        targets[start:end] = [rank, item]
    return targets[source_indices], valid[source_indices]


def _plot_pred_vs_gt(
    pred: np.ndarray,
    gt: np.ndarray,
    title: str,
    output_path: str,
    target_fps: float,
    pred_phase: Optional[np.ndarray] = None,
    gt_phase: Optional[np.ndarray] = None,
    memory_plot=None,
):
    """Plot pred-vs-GT: left/right xyz, rpy, gripper (+ phase row)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    has_phase = pred_phase is not None and gt_phase is not None
    rows = 2 + int(has_phase) + int(memory_plot is not None)
    columns = max(3, len(memory_plot[3]) if memory_plot is not None else 0)
    fig, axes = plt.subplots(rows, columns, figsize=(6 * columns, 5 * rows), squeeze=False)
    fig.suptitle(f"Episode: {title}", fontsize=16)
    time_axis = np.arange(len(gt)) / target_fps

    configs = [
        (0, 0, [0, 1, 2], "Left Arm XYZ", "Position"),
        (0, 1, [3, 4, 5], "Left Arm RPY", "Rotation"),
        (0, 2, [6], "Left Gripper", "Gripper"),
        (1, 0, [7, 8, 9], "Right Arm XYZ", "Position"),
        (1, 1, [10, 11, 12], "Right Arm RPY", "Rotation"),
        (1, 2, [13], "Right Gripper", "Gripper"),
    ]

    labels = {3: ["X", "Y", "Z"], 1: [""]}

    for row, col, indices, subtitle, ylabel in configs:
        ax = axes[row][col]
        lbls = labels[len(indices)]
        for i, idx in enumerate(indices):
            ax.plot(time_axis, gt[:, idx], "--", alpha=0.7, label=f"GT {lbls[i]}")
            ax.plot(time_axis, pred[:, idx], "-", alpha=0.7, label=f"Pred {lbls[i]}")
        ax.set_title(subtitle)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, alpha=0.3)

    if has_phase:
        ax = axes[2][0]
        ax.step(time_axis, gt_phase, where="post", linestyle="--", label="GT")
        ax.plot(time_axis, pred_phase, alpha=0.8, label="Pred")
        ax.set_title("Key State")
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Phase ID")
        ax.legend()
        ax.grid(True, alpha=0.3)
        for col in range(1, columns):
            axes[2][col].axis("off")

    if memory_plot is not None:
        indices, predicted, expected, fields = memory_plot
        for col, field in enumerate(fields):
            ax = axes[-1][col]
            ax.step(indices / target_fps, expected[:, col], where="post", label="GT")
            ax.step(indices / target_fps, predicted[:, col], where="post", label="Pred")
            ax.set_title(field["name"])
            ax.set_xlabel("Supervision time (s)")
            ax.set_yticks(range(len(field["labels"])), field["labels"])
            ax.legend()
        for col in range(len(fields), columns):
            axes[-1][col].axis("off")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


class X2RobotOfflineController(RobotControllerBase):
    """Replays recorded episodes for offline evaluation.

    Config params:
        dataset_dir: path to dataset directory containing episode subdirs.
        output_dir: directory for pred-vs-GT plots and metrics
            (default: "logs/offline_test_results").
        num_episodes: limit number of episodes (None = all).
        control_hz: target (replay/training) frame rate.  Usually pushed
            by the scheduler via ``configure``; None = source frame rate.

    Configure command params (scheduler handshake, all optional):
        control_hz: target frame rate (from policy metadata).
        key_state: phase spec dict — ``annotation_relative_path``,
            ``ordered_key_frame_specs``, ``phase_labels``, optional
            ``fallback_annotation_relative_path``.
        memory_config: resolved checkpoint Memory v1 schema.  Together with
            ``memory_sidecar`` it owns replay timing and evaluation targets.
        master_source: "dataset" | "last_infer" (default "dataset").
        phase_source: "dataset" | "last_infer" (default "dataset").
    """

    control_hz = None  # None = use each episode's source fps

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._dataset_dir = config["dataset_dir"]
        self._output_dir = Path(config.get("output_dir", "logs/offline_test_results"))
        self._output_dir.mkdir(parents=True, exist_ok=True)
        self._num_episodes = config.get("num_episodes")

        # Configure-pushed settings (defaults until configure arrives)
        self._key_state: Optional[Dict[str, Any]] = config.get("key_state")
        self._memory: Optional[Dict[str, Any]] = config.get("memory")
        self._memory_config: Optional[Mapping[str, Any]] = config.get("memory_config")
        memory_sidecar = config.get("memory_sidecar")
        self._memory_sidecar: Optional[Path] = (
            Path(memory_sidecar).expanduser().resolve() if memory_sidecar is not None else None
        )
        self._master_source = config.get("master_source", "dataset")
        self._phase_source = config.get("phase_source", "dataset")

        # Episode discovery is deferred to the first get_obs/execute so
        # the scheduler's configure command can arrive first.
        self._initialized = False
        self._episodes: List[str] = []
        self._ep_idx = 0
        self._ep_name = ""
        self._dataset_done = False
        self._ep_init = True

        # Per-episode state (target timeline)
        self._frames: List[dict] = []
        self._source_fps = 0.0
        self._target_fps = 0.0
        self._source_timeline: np.ndarray = np.zeros(0, dtype=np.int64)
        self._phase_timeline: Optional[np.ndarray] = None
        self._memory_v1_evaluation: Optional[_MemoryV1OfflineEvaluation] = None
        self._total_target_frames = 0
        self._current_frame = 0
        self._videos: Dict[str, Any] = {}

        # Virtual action queue + executed-prediction history
        self._queue: deque = deque()  # rows of (master(14,), phase float|nan)
        self._exec_master: np.ndarray = np.zeros((0, 14), dtype=np.float32)
        self._exec_phase: np.ndarray = np.zeros(0, dtype=np.float32)
        self._exec_valid: np.ndarray = np.zeros(0, dtype=bool)

        # Pred-vs-GT recording
        self._preds: List[np.ndarray] = []
        self._gts: List[np.ndarray] = []
        self._pred_phases: List[float] = []
        self._gt_phases: List[float] = []
        self._memory_v1_records: List[tuple[int, int, np.ndarray, int]] = []
        self._episode_metrics: List[Dict[str, Any]] = []

    # ------------------------------------------------------------------
    # Configuration
    # ------------------------------------------------------------------
    def handle_configure(self, request: Dict[str, Any]) -> Dict[str, Any]:
        if self._initialized:
            return {
                "status": "error",
                "message": "configure must be sent before the first get_obs/execute",
            }
        applied: Dict[str, Any] = {}
        if request.get("control_hz") is not None:
            self.control_hz = float(request["control_hz"])
            applied["control_hz"] = self.control_hz
        if request.get("key_state") is not None:
            self._key_state = request["key_state"]
            applied["key_state"] = {
                k: self._key_state.get(k)
                for k in ("annotation_relative_path", "phase_labels")
            }
        if request.get("memory") is not None:
            self._memory = request["memory"]
            applied["memory"] = {
                "representation": self._memory.get("representation"),
                "episodes": len(self._memory.get("episode_names") or []),
            }
        if request.get("memory_config") is not None:
            memory_config = request["memory_config"]
            if not isinstance(memory_config, Mapping):
                return {"status": "error", "message": "memory_config must be a mapping"}
            self._memory_config = memory_config
            applied["memory_config"] = {"id": memory_config.get("id")}
        for key in ("master_source", "phase_source"):
            if request.get(key) is not None:
                value = request[key]
                if value not in ("dataset", "last_infer"):
                    return {"status": "error", "message": f"invalid {key}: {value}"}
                setattr(self, f"_{key}", value)
                applied[key] = value
        logger.info("Configured: %s", applied)
        return {"status": "ok", "applied": applied}

    def get_metadata(self) -> Dict[str, Any]:
        return {
            "capabilities": {
                "execution_progress": {
                    "observation": "execution_progress",
                    "completed": "completed",
                    "queued": "queued",
                    "unit": "policy_rows",
                },
            },
        }

    def _ensure_initialized(self):
        if self._initialized:
            return
        self._initialized = True
        self._episodes = self._find_episodes()
        if not self._episodes:
            raise RuntimeError(f"No usable episodes found in {self._dataset_dir}")
        if self._num_episodes:
            self._episodes = self._episodes[: self._num_episodes]
        logger.info(
            "Found %d episodes in %s (control_hz=%s, key_state=%s, "
            "master_source=%s, phase_source=%s)",
            len(self._episodes), self._dataset_dir, self.control_hz,
            self._key_state is not None, self._master_source, self._phase_source,
        )
        self._load_episode(self._ep_idx)

    # ------------------------------------------------------------------
    # Episode loading
    # ------------------------------------------------------------------
    def _find_episodes(self) -> List[str]:
        episodes = []
        skipped_missing = 0
        skipped_invalid = 0
        allowed_memory_episodes = set((self._memory or {}).get("episode_names") or [])
        self._episode_boundaries: Dict[str, tuple] = {}
        for p in sorted(glob.glob(os.path.join(self._dataset_dir, "*"))):
            if not os.path.isdir(p):
                continue
            if allowed_memory_episodes and os.path.basename(p) not in allowed_memory_episodes:
                continue
            if not glob.glob(os.path.join(p, "*.mp4")):
                continue
            if self._key_state is not None:
                annotation_path = self._resolve_annotation_path(Path(p))
                if annotation_path is None:
                    skipped_missing += 1
                    continue
                try:
                    self._episode_boundaries[p] = _load_phase_boundaries(
                        annotation_path,
                        self._key_state["ordered_key_frame_specs"],
                    )
                except (OSError, KeyError, TypeError, ValueError, json.JSONDecodeError) as exc:
                    skipped_invalid += 1
                    logger.warning("Skipping episode %s: %s", os.path.basename(p), exc)
                    continue
            episodes.append(p)
        if skipped_missing or skipped_invalid:
            logger.info(
                "Skipped %d episodes without phase annotation and %d with invalid annotations",
                skipped_missing, skipped_invalid,
            )
        if allowed_memory_episodes:
            logger.info(
                "Shared-memory checkpoint selected %d/%d recorded episodes",
                len(episodes), len(allowed_memory_episodes),
            )
        return episodes

    def _resolve_annotation_path(self, ep_path: Path) -> Optional[Path]:
        candidates = [self._key_state["annotation_relative_path"]]
        fallback = self._key_state.get("fallback_annotation_relative_path")
        if fallback:
            candidates.append(fallback)
        for rel in candidates:
            path = ep_path / rel
            if path.is_file():
                return path
        return None

    def _load_episode(self, ep_idx: int):
        ep_path = self._episodes[ep_idx]
        self._ep_name = os.path.basename(ep_path)

        for cap in self._videos.values():
            if hasattr(cap, "release"):
                cap.release()

        json_path = os.path.join(ep_path, f"{self._ep_name}.json")
        with open(json_path, "r") as f:
            episode_data = json.load(f)
        self._frames = episode_data["data"]
        self._source_fps = float(episode_data.get("fps", 30.0))
        self._target_fps = float(self.control_hz) if self.control_hz else self._source_fps

        import cv2

        self._videos = {
            k: cv2.VideoCapture(os.path.join(ep_path, f"{k}Img.mp4"))
            for k in ["left", "face", "right"]
        }
        video_frame_counts = [
            int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) for cap in self._videos.values()
        ]
        total_source_frames = min([len(self._frames), *video_frame_counts])
        if total_source_frames < 2:
            raise RuntimeError(f"Episode {self._ep_name} has fewer than two synchronized frames")

        self._memory_v1_evaluation = None
        if self._memory_sidecar is not None or self._memory_config is not None:
            if self._memory_sidecar is None:
                raise ValueError("Memory v1 offline evaluation requires controller memory_sidecar")
            if self._memory_config is None:
                raise ValueError("memory_sidecar requires checkpoint memory_config before the first observation")
            self._memory_v1_evaluation = _MemoryV1OfflineEvaluation(
                self._memory_config,
                self._memory_sidecar,
                self._ep_name,
                total_source_frames,
            )
            if self.control_hz is not None and not np.isclose(
                self._target_fps, self._memory_v1_evaluation.target_fps
            ):
                raise ValueError(
                    "Checkpoint policy_hz does not match the converted Memory v1 sidecar: "
                    f"{self._target_fps} != {self._memory_v1_evaluation.target_fps}"
                )
            self._target_fps = self._memory_v1_evaluation.target_fps
            self._source_timeline = self._memory_v1_evaluation.source_timeline
        else:
            self._source_timeline = source_indices_for_target_frames(
                total_source_frames, self._source_fps, self._target_fps
            )
        self._total_target_frames = len(self._source_timeline)

        self._phase_timeline = None
        self._prompt = None
        if self._key_state is not None:
            boundaries = tuple(
                min(b, len(self._frames) - 1) for b in self._episode_boundaries[ep_path]
            )
            self._phase_timeline = _phase_ids_for_indices(self._source_timeline, boundaries)
            prompt_rel = self._key_state.get("prompt_relative_path")
            if prompt_rel:
                prompt_path = Path(ep_path) / prompt_rel
                if prompt_path.is_file():
                    self._prompt = prompt_path.read_text().strip()
                else:
                    logger.warning(
                        "Episode %s has no prompt file (%s) — scheduler falls "
                        "back to its default prompt", self._ep_name, prompt_rel,
                    )

        self._drawer_targets = None
        self._drawer_records = []
        if (self._memory or {}).get("dense_layout", {}).get("mode") == "s2m":
            self._drawer_targets, self._drawer_valid = _drawer_memory_targets(
                Path(ep_path), self._memory, self._source_timeline
            )
        self._current_frame = 0
        self._queue.clear()
        self._exec_master = np.zeros((self._total_target_frames, 14), dtype=np.float32)
        self._exec_phase = np.zeros(self._total_target_frames, dtype=np.float32)
        self._exec_valid = np.zeros(self._total_target_frames, dtype=bool)

        self._preds = []
        self._gts = []
        self._pred_phases = []
        self._gt_phases = []
        self._memory_v1_records = []

        logger.info(
            "Loaded episode %d/%d: %s (%d source frames @%.1ffps → %d target frames @%.1ffps%s)",
            ep_idx + 1, len(self._episodes), self._ep_name,
            total_source_frames, self._source_fps,
            self._total_target_frames, self._target_fps,
            (
                ", with Memory v1 sidecar"
                if self._memory_v1_evaluation is not None
                else ", with phase" if self._phase_timeline is not None else ""
            ),
        )

    # ------------------------------------------------------------------
    # Frame access helpers (target timeline)
    # ------------------------------------------------------------------
    def _frame_at_offset(self, offset: float) -> int:
        """Convert a time offset (seconds) to a clamped target frame index."""
        frame_idx = self._current_frame + int(round(offset * self._target_fps))
        return max(0, min(frame_idx, self._total_target_frames - 1))

    def _gt_frame(self, target_idx: int) -> dict:
        return self._frames[int(self._source_timeline[target_idx])]

    def _read_image(self, key: str, target_idx: int) -> np.ndarray:
        import cv2

        source_idx = int(self._source_timeline[target_idx])
        cap = self._videos[key]
        cap.set(cv2.CAP_PROP_POS_FRAMES, source_idx)
        ret, frame = cap.read()
        if not ret:
            logger.warning("Failed to read frame %d from %s", source_idx, key)
            return np.zeros((224, 224, 3), dtype=np.uint8)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def _master_at_offset(self, offset: float) -> np.ndarray:
        idx = self._frame_at_offset(offset)
        if self._master_source == "dataset":
            return _build_master_state(self._gt_frame(idx))
        if idx <= self._current_frame:
            if self._exec_valid[idx]:
                return self._exec_master[idx]
            # Before the first prediction: the master arm's real pose.
            return _build_master_state(self._gt_frame(idx))
        # Future: pending predictions in the queue.
        queue_pos = idx - self._current_frame - 1
        if not self._queue:
            logger.warning("Future master requested but queue is empty (offset=%.3f)", offset)
            return self._master_at_offset(0.0)
        queue_pos = min(queue_pos, len(self._queue) - 1)
        return self._queue[queue_pos][0]

    def _phase_at_offset(self, offset: float) -> float:
        idx = self._frame_at_offset(offset)
        if self._phase_source == "dataset":
            if self._phase_timeline is None:
                raise RuntimeError("phase requested but no key_state configured")
            return float(self._phase_timeline[idx])
        if idx <= self._current_frame:
            if self._exec_valid[idx]:
                return float(self._exec_phase[idx])
            return 0.0  # before the first prediction
        queue_pos = idx - self._current_frame - 1
        if not self._queue:
            return self._phase_at_offset(0.0)
        queue_pos = min(queue_pos, len(self._queue) - 1)
        phase = self._queue[queue_pos][1]
        return float(phase) if phase is not None else 0.0

    # ------------------------------------------------------------------
    # Virtual execution
    # ------------------------------------------------------------------
    def _drain_one(self) -> bool:
        """Execute one queued action: advance the frame pointer and record."""
        if not self._queue:
            return False
        target = self._current_frame + 1
        if target >= self._total_target_frames:
            # Episode exhausted — remaining queued actions are dropped.
            self._queue.clear()
            return False
        entry = self._queue.popleft()
        master, phase = entry[:2]
        if len(entry) == 3:
            evaluation = entry[2]
            if isinstance(evaluation, _MemoryV1QueueRecord):
                self._memory_v1_records.append(
                    (
                        evaluation.query_index,
                        evaluation.model_row,
                        evaluation.prediction_ids.copy(),
                        target,
                    )
                )
            else:
                self._drawer_records.append((*evaluation, target))

        self._exec_master[target] = master
        self._exec_valid[target] = True
        if phase is not None:
            self._exec_phase[target] = phase

        self._preds.append(master.copy())
        self._gts.append(_build_master_state(self._gt_frame(target)))
        if self._phase_timeline is not None and phase is not None:
            self._pred_phases.append(float(phase))
            self._gt_phases.append(float(self._phase_timeline[target]))

        self._current_frame = target
        return True

    def _drain_until(self, remaining: int):
        while len(self._queue) > remaining:
            if not self._drain_one():
                break

    def handle_execute(self, request: Dict[str, Any]) -> Dict[str, Any]:
        """Keep Memory v1 evaluation types local to the offline RPC adapter."""
        if self._memory_config is None:
            return super().handle_execute(request)
        actions = request["actions"]
        if not isinstance(actions, dict):
            return {"status": "error", "message": "actions must be a dict"}
        # Robot commands retain the float32 contract; semantic evaluation IDs,
        # row indices and the scalar query are validated unchanged by execute.
        actions = dict(actions)
        for name in ("arms", "phase"):
            if name in actions:
                actions[name] = np.asarray(actions[name], dtype=np.float32)
        self.execute(actions, blocking=bool(request.get("blocking", False)))
        return {"status": "ok", "queued": len(actions["arms"])}

    def execute(self, actions: Dict[str, np.ndarray], blocking: bool = False):
        """Queue predicted actions; optionally drain immediately.

        Args:
            actions: dict with "arms" (N, 14) and optionally "phase"
                (N,) — the predicted phase per policy step.
            blocking: True = drain the whole queue now (sync mode);
                False = leave draining to the next get_obs
                wait_condition (async mode).
        """
        self._ensure_initialized()
        if self._dataset_done:
            return

        arms = np.asarray(actions["arms"], dtype=np.float32)
        if arms.ndim != 2 or arms.shape[1] != 14:
            raise ValueError(f"arms must have shape (rows, 14), got {arms.shape}")
        phases = None
        if "phase" in actions:
            phases = np.asarray(actions["phase"], dtype=np.float32).reshape(-1)
            if len(phases) != len(arms):
                raise ValueError(
                    f"phase length {len(phases)} does not match arms length {len(arms)}"
                )

        evaluation = None
        if self._memory_v1_evaluation is not None:
            if "memory_prediction_ids" not in actions:
                raise ValueError("Memory v1 execute payload is missing memory_prediction_ids")
            if "memory_query_target_index" not in actions or "memory_model_rows" not in actions:
                raise ValueError("Memory v1 execute payload is missing query or model-row indices")
            raw_prediction = np.asarray(actions["memory_prediction_ids"])
            if not np.issubdtype(raw_prediction.dtype, np.integer):
                raise ValueError("Memory v1 prediction IDs must be integers")
            prediction = raw_prediction.astype(np.int32, copy=False)
            query_value = actions["memory_query_target_index"]
            if isinstance(query_value, bool) or not isinstance(query_value, (int, np.integer)):
                raise ValueError("Memory v1 query target index must be an integer")
            query = int(query_value)
            raw_rows = np.asarray(actions["memory_model_rows"])
            if raw_rows.shape != (len(arms),) or not np.issubdtype(raw_rows.dtype, np.integer):
                raise ValueError("Memory v1 model rows must be one integer per action")
            model_rows = raw_rows.astype(np.int64, copy=False)
            if prediction.shape != self._memory_v1_evaluation.prediction_shape:
                raise ValueError(
                    "Memory v1 prediction shape does not match checkpoint schema: "
                    f"{prediction.shape} != {self._memory_v1_evaluation.prediction_shape}"
                )
            if query != self._current_frame:
                raise ValueError("Memory v1 query index does not match the current replay frame")
            if np.any(model_rows < 0) or np.any(model_rows >= self._memory_v1_evaluation.spec.action_horizon):
                raise ValueError("Memory v1 model rows are outside the action horizon")
            prediction_rows = (
                model_rows
                if self._memory_v1_evaluation.spec.target_layout == "action_rows"
                else np.zeros(len(model_rows), dtype=np.int64)
            )
            evaluation = [
                _MemoryV1QueueRecord(query, int(row), prediction[prediction_row].copy())
                for row, prediction_row in zip(model_rows, prediction_rows, strict=True)
            ]
        elif self._drawer_targets is not None:
            indices = np.asarray(actions["prediction_target_indices"], dtype=np.int64)
            memory = np.asarray(actions["memory_prediction"])
            query = int(actions["query_target_index"])
            dense = self._memory["representation"] == "full_state"
            expected_shape = (len(arms), 6) if dense else (1, 2)
            if arms.shape != (len(arms), 14) or memory.shape != expected_shape:
                raise ValueError("Drawer action/memory shape does not match schema")
            if indices.shape != (len(arms),) or query != self._current_frame:
                raise ValueError("Drawer prediction indices do not match observation")
            if np.any(indices < query) or np.any(np.diff(indices) != 1):
                raise ValueError("Drawer prediction indices must be consecutive from query")
            evaluation = [(query, int(idx), memory[i if dense else 0].copy())
                          for i, idx in enumerate(indices)]
        for i in range(len(arms)):
            entry = (arms[i].copy(), None if phases is None else float(phases[i]))
            self._queue.append(entry if evaluation is None else (*entry, evaluation[i]))

        if blocking:
            self._drain_until(0)

    def is_idle(self) -> bool:
        return len(self._queue) == 0

    def clear_actions(self) -> int:
        """Drop the pending queue without executing it.

        The real controller's cut-on-mode-transition, in virtual terms:
        the dropped predictions never execute, so the frame pointer does
        not advance for them.
        """
        dropped = len(self._queue)
        self._queue.clear()
        return dropped

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    def get_obs(
        self,
        slave_state_ts: Optional[List[float]] = None,
        master_state_ts: Optional[List[float]] = None,
        image_ts: Optional[List[float]] = None,
        image_format: Optional[Dict[str, Any]] = None,
        wait_condition: Optional[Dict[str, Any]] = None,
        *,
        phase_ts: Optional[List[float]] = None,
    ) -> Dict[str, Any]:
        """Query observations by timestamp offset (target timeline).

        Each *_ts offset is relative to the current frame (offset 0 =
        current frame).  ``wait_condition {"action_queue_remaining": N}``
        drains the virtual queue down to N pending actions before
        serving (simulating the async wait on a real robot).

        ``phase_ts`` is a controller-specific extension (keyword-only,
        after the base signature): phase values on the target timeline,
        served from GT annotation or last-infer depending on
        ``phase_source``.
        """
        self._ensure_initialized()

        if self._dataset_done:
            return {"offline_dataset_status": "dataset_done"}

        if wait_condition is not None:
            remaining = wait_condition.get("action_queue_remaining")
            if remaining is not None:
                self._drain_until(int(remaining))

        if self._current_frame >= self._total_target_frames - 1:
            self._finish_episode()
            self._ep_idx += 1
            if self._ep_idx >= len(self._episodes):
                logger.info("All episodes processed.")
                self._write_metrics()
                self._dataset_done = True
                return {"offline_dataset_status": "dataset_done"}
            self._load_episode(self._ep_idx)
            self._ep_init = True

        result: Dict[str, Any] = {
            "execution_progress": {
                "completed": int(self._current_frame),
                "queued": len(self._queue),
            },
        }

        if slave_state_ts is not None:
            result["slave_state"] = np.stack([
                _build_slave_state(self._gt_frame(self._frame_at_offset(o)))
                for o in slave_state_ts
            ])

        if master_state_ts is not None:
            result["master_state"] = np.stack([
                self._master_at_offset(o) for o in master_state_ts
            ])

        if phase_ts is not None:
            result["phase"] = np.asarray(
                [self._phase_at_offset(o) for o in phase_ts], dtype=np.float32
            )

        if image_ts is not None:
            image_keys = {
                "face_view": "face",
                "left_wrist_view": "left",
                "right_wrist_view": "right",
            }
            images: Dict[str, List[np.ndarray]] = {k: [] for k in image_keys}
            for offset in image_ts:
                idx = self._frame_at_offset(offset)
                for name, key in image_keys.items():
                    images[name].append(self._read_image(key, idx))

            from robot_bridge.utils.image import process_images
            result["images"] = process_images(images, image_format)

        if self._prompt is not None:
            result["prompt"] = self._prompt

        status = "ep_init" if self._ep_init else "running"
        self._ep_init = False
        result["offline_dataset_status"] = status
        if self._drawer_targets is not None or self._memory_v1_evaluation is not None:
            result["offline_target_index"] = self._current_frame
            result["offline_source_index"] = int(self._source_timeline[self._current_frame])

        return result

    # ------------------------------------------------------------------
    # Evaluation output
    # ------------------------------------------------------------------
    def _finish_episode(self):
        if not self._preds:
            return

        preds = np.array(self._preds)
        gts = np.array(self._gts)
        has_phase = bool(self._pred_phases)
        pred_phase = np.array(self._pred_phases) if has_phase else None
        gt_phase = np.array(self._gt_phases) if has_phase else None

        metrics: Dict[str, Any] = {
            "episode": self._ep_name,
            "frames": len(preds),
            "robot_mae": float(np.mean(np.abs(preds - gts))),
        }
        if has_phase:
            metrics["phase_mae"] = float(np.mean(np.abs(pred_phase - gt_phase)))
            phase_labels = (self._key_state or {}).get("phase_labels")
            max_phase = (len(phase_labels) - 1) if phase_labels else int(np.max(gt_phase))
            rounded = np.clip(np.rint(pred_phase), 0, max_phase)
            metrics["phase_accuracy"] = float(np.mean(rounded == gt_phase))
        memory_plot = None
        if self._memory_v1_records:
            memory_plot, gts = self._evaluate_memory_v1(preds, metrics)
        elif self._drawer_records:
            memory_plot, gts = self._evaluate_drawer(preds, metrics)
        self._episode_metrics.append(metrics)

        output_path = str(self._output_dir / f"{self._ep_name}.jpg")
        _plot_pred_vs_gt(
            preds, gts, self._ep_name, output_path, self._target_fps,
            pred_phase=pred_phase, gt_phase=gt_phase, memory_plot=memory_plot,
        )
        self._write_metrics()
        logger.info("Saved plot: %s  metrics=%s", output_path, metrics)

    def _evaluate_memory_v1(self, actions: np.ndarray, metrics: Dict[str, Any]):
        """Score only rows that reached the virtual robot queue drain."""

        evaluator = self._memory_v1_evaluation
        if evaluator is None:
            raise RuntimeError("Memory v1 execution records have no configured evaluator")
        if len(actions) != len(self._memory_v1_records):
            raise RuntimeError("Memory v1 action and execution record counts differ")

        query = np.asarray([record[0] for record in self._memory_v1_records], dtype=np.int64)
        model_rows = np.asarray([record[1] for record in self._memory_v1_records], dtype=np.int64)
        prediction = np.stack([record[2] for record in self._memory_v1_records]).astype(np.int32, copy=False)
        execution = np.asarray([record[3] for record in self._memory_v1_records], dtype=np.int64)
        samples = [evaluator.sample(int(index)) for index in query]

        action_gt = np.stack(
            [np.asarray(sample.robot_targets[int(row)], dtype=np.float32) for sample, row in zip(samples, model_rows)]
        )
        action_valid = np.asarray(
            [bool(np.asarray(sample.robot_target_mask)[int(row)]) for sample, row in zip(samples, model_rows)],
            dtype=bool,
        )
        if action_gt.shape != actions.shape:
            raise ValueError(
                "Memory v1 robot targets do not match executed action shape: "
                f"{action_gt.shape} != {actions.shape}"
            )
        metrics["action_supervision_samples"] = int(action_valid.sum())
        metrics["action_supervision_mae"] = (
            float(np.mean(np.abs(actions[action_valid] - action_gt[action_valid]))) if action_valid.any() else 0.0
        )

        selected = np.arange(len(query), dtype=np.int64)
        if evaluator.spec.target_layout == "query":
            seen_queries: set[int] = set()
            selected = np.asarray(
                [
                    index
                    for index, value in enumerate(query.tolist())
                    if not (int(value) in seen_queries or seen_queries.add(int(value)))
                ],
                dtype=np.int64,
            )
        memory_query = query[selected]
        memory_rows = model_rows[selected]
        memory_execution = execution[selected]
        memory_prediction = prediction[selected]
        memory_target_rows = (
            memory_rows
            if evaluator.spec.target_layout == "action_rows"
            else np.zeros(len(selected), dtype=np.int64)
        )
        memory_gt = np.stack(
            [
                np.asarray(sample.target_ids[int(row)], dtype=np.int32)
                for sample, row in zip((samples[i] for i in selected), memory_target_rows)
            ]
        )
        memory_valid = np.stack(
            [
                np.asarray(sample.target_mask[int(row)], dtype=bool)
                for sample, row in zip((samples[i] for i in selected), memory_target_rows)
            ]
        )
        fields = [
            {"name": name, "labels": list(values)}
            for name, values in zip(evaluator.spec.field_names, evaluator.spec.field_values, strict=True)
        ]
        for column, field in enumerate(fields):
            valid = memory_valid[:, column]
            correct = memory_prediction[:, column] == memory_gt[:, column]
            metrics[f"{field['name']}_samples"] = int(valid.sum())
            metrics[f"{field['name']}_accuracy"] = float(correct[valid].mean()) if valid.any() else 0.0
            transitions = np.r_[False, np.diff(memory_gt[:, column]) != 0] & valid
            metrics[f"{field['name']}_transition_count"] = int(transitions.sum())
            metrics[f"{field['name']}_transition_accuracy"] = (
                float(correct[transitions].mean()) if transitions.any() else 0.0
            )

        np.savez_compressed(
            self._output_dir / f"{self._ep_name}.npz",
            actions=actions,
            action_gt=action_gt,
            action_valid=action_valid,
            action_query_target_indices=query,
            action_query_source_indices=self._source_timeline[query],
            action_model_row_indices=model_rows,
            action_execution_target_indices=execution,
            action_execution_source_indices=self._source_timeline[execution],
            memory_prediction=memory_prediction,
            memory_ids=memory_prediction,
            memory_gt=memory_gt,
            memory_valid=memory_valid,
            memory_query_target_indices=memory_query,
            memory_query_source_indices=self._source_timeline[memory_query],
            memory_model_row_indices=memory_rows,
            memory_execution_target_indices=memory_execution,
            memory_execution_source_indices=self._source_timeline[memory_execution],
        )
        return (memory_query, memory_prediction, memory_gt, fields), action_gt

    def _evaluate_drawer(self, actions, metrics):
        query, supervision, memory, execution = map(np.asarray, zip(*self._drawer_records))
        # Keep execution timing intact; score training targets at query + offset.
        action_gt = np.stack([_build_master_state(self._gt_frame(i)) for i in supervision])
        metrics["action_supervision_mae"] = float(np.mean(np.abs(actions - action_gt)))
        dense = self._memory["representation"] == "full_state"
        selected = np.arange(len(query)) if dense else np.unique(query, return_index=True)[1]
        memory = memory[selected]
        indices = supervision[selected] if dense else query[selected]
        expected = self._drawer_targets[indices]
        fields = self._memory["fields"]
        predicted = memory.astype(np.int32) if not dense else np.empty_like(expected)
        for col, field in enumerate(fields):
            if dense:
                lo, hi = self._memory["dense_layout"]["memory_fields"][field["name"]]
                origin = self._memory["dense_layout"]["memory_dim"][0]
                values = memory[:, lo - origin:hi - origin]
                # Nearest implicit-zero one-hot prototype (zero below 0.5).
                predicted[:, col] = np.where(values.max(axis=1) > .5, values.argmax(axis=1) + 1, 0)
                encoded = np.eye(len(field["labels"]))[expected[:, col], 1:]
                valid = self._drawer_valid[indices, col]
                metrics[f"{field['name']}_mae"] = (
                    float(np.mean(np.abs(values[valid] - encoded[valid]))) if valid.any() else 0.0
                )
            else:
                valid = np.ones(len(indices), dtype=bool)
            metrics[f"{field['name']}_samples"] = int(valid.sum())
            correct = predicted[:, col] == expected[:, col]
            metrics[f"{field['name']}_accuracy"] = float(correct[valid].mean()) if valid.any() else 0.0
            transitions = np.r_[False, np.diff(expected[:, col]) != 0] & valid
            metrics[f"{field['name']}_transition_count"] = int(transitions.sum())
            metrics[f"{field['name']}_transition_accuracy"] = (
                float(correct[transitions].mean()) if transitions.any() else 0.0
            )
        np.savez_compressed(
            self._output_dir / f"{self._ep_name}.npz", actions=actions, action_gt=action_gt,
            execution_action_gt=np.asarray(self._gts),
            query_target_indices=query, supervision_target_indices=supervision,
            execution_target_indices=execution, query_source_indices=self._source_timeline[query],
            supervision_source_indices=self._source_timeline[supervision],
            execution_source_indices=self._source_timeline[execution],
            memory_prediction=memory, memory_ids=predicted, memory_gt=expected,
            memory_target_indices=indices, memory_source_indices=self._source_timeline[indices],
            memory_valid=self._drawer_valid[indices] if dense else np.ones_like(expected, dtype=bool),
        )
        return (indices, predicted, expected, fields), action_gt

    def _write_metrics(self):
        if not self._episode_metrics:
            return
        summary: Dict[str, Any] = {
            "master_source": self._master_source,
            "phase_source": self._phase_source,
            "episodes": self._episode_metrics,
        }
        if self._memory_v1_evaluation is not None:
            summary["memory_v1"] = {
                "config_id": self._memory_v1_evaluation.spec.config_id,
                "sidecar": str(self._memory_sidecar),
            }
        metric_names = list(
            dict.fromkeys(
                key
                for metric in self._episode_metrics
                for key in metric
                if key not in ("episode", "frames")
            )
        )
        aggregate: Dict[str, Any] = {}
        for name in metric_names:
            values = [metric[name] for metric in self._episode_metrics if name in metric]
            if len(values) != len(self._episode_metrics):
                continue
            if name.endswith(("_samples", "_count")):
                aggregate[name] = int(sum(values))
                continue
            if name.endswith("_transition_accuracy"):
                count_name = name.removesuffix("_transition_accuracy") + "_transition_count"
            elif name.endswith("_accuracy"):
                count_name = name.removesuffix("_accuracy") + "_samples"
            else:
                count_name = None
            weights = np.asarray(
                [metric.get(count_name, metric["frames"]) for metric in self._episode_metrics], dtype=np.float64
            )
            aggregate[name] = float(np.average(values, weights=weights)) if weights.sum() else 0.0
        summary["aggregate"] = aggregate
        path = self._output_dir / "metrics.json"
        path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    def homing(self):
        pass

    def shutdown(self):
        """Release the per-episode video capture handles."""
        for cap in self._videos.values():
            if hasattr(cap, "release"):
                cap.release()
        self._videos = {}
