"""Offline dataset controller — replays recorded episodes for evaluation.

Pretends to be a physical robot by serving observations from recorded
data and collecting predicted actions for pred-vs-GT comparison.

Dataset format (per episode directory)::

    episode_name/
    ├── episode_name.json     # frame data (master/follow poses, grippers)
    ├── faceImg.mp4           # face camera
    ├── leftImg.mp4           # left wrist camera
    └── rightImg.mp4          # right wrist camera

The controller iterates through episodes sequentially.  For each episode:
  1. ``get_obs`` returns images + slave_state at the current frame.
  2. ``execute_one_step`` records the predicted action and advances.
  3. When the episode ends, a pred-vs-GT plot is saved and the next
     episode is loaded on the next ``get_obs`` call.
  4. When no episodes remain, ``get_obs`` raises ``StopIteration``.

Requires ``opencv-python`` and ``matplotlib`` (lazy-imported).
"""

import glob
import json
import logging
import os
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

from robot_bridge.robot.controllers.base import RobotControllerBase

logger = logging.getLogger(__name__)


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


def _plot_pred_vs_gt(pred: np.ndarray, gt: np.ndarray, title: str, output_path: str):
    """Plot 6 subplots: left/right xyz, rpy, gripper."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle(f"Episode: {title}", fontsize=16)

    configs = [
        (0, 0, [0, 1, 2], "Left Arm XYZ", "Position"),
        (0, 1, [3, 4, 5], "Left Arm RPY", "Rotation"),
        (0, 2, [6], "Left Gripper", "Gripper"),
        (1, 0, [7, 8, 9], "Right Arm XYZ", "Position"),
        (1, 1, [10, 11, 12], "Right Arm RPY", "Rotation"),
        (1, 2, [13], "Right Gripper", "Gripper"),
    ]

    labels = {3: ["R", "P", "Y"], 1: [""], "default": ["X", "Y", "Z"]}

    for row, col, indices, subtitle, ylabel in configs:
        ax = axes[row][col]
        lbls = labels.get(len(indices), labels["default"])
        for i, idx in enumerate(indices):
            ax.plot(gt[:, idx], "--", alpha=0.7, label=f"GT {lbls[i]}")
            ax.plot(pred[:, idx], "-", alpha=0.7, label=f"Pred {lbls[i]}")
        ax.set_title(subtitle)
        ax.set_xlabel("Frame")
        ax.set_ylabel(ylabel)
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close()


class X2RobotOfflineController(RobotControllerBase):
    """Replays recorded episodes for offline evaluation.

    Config params:
        dataset_dir: path to dataset directory containing episode subdirs.
        output_dir: directory for pred-vs-GT plots (default: "logs/offline_test_results").
        num_episodes: limit number of episodes (None = all).
    """

    control_hz = 99999.0

    def __init__(self, config: Dict[str, Any]):
        super().__init__(config)
        self._dataset_dir = config["dataset_dir"]
        self._output_dir = Path(config.get("output_dir", "logs/offline_test_results"))
        self._output_dir.mkdir(parents=True, exist_ok=True)

        self._episodes = self._find_episodes()
        if not self._episodes:
            raise RuntimeError(f"No episodes found in {self._dataset_dir}")

        num_episodes = config.get("num_episodes")
        if num_episodes:
            self._episodes = self._episodes[:num_episodes]

        logger.info("Found %d episodes in %s", len(self._episodes), self._dataset_dir)

        self._ep_idx = 0
        self._frames: List[dict] = []
        self._current_frame = 0
        self._total_frames = 0
        self._videos: Dict[str, Any] = {}
        self._ep_name = ""

        self._preds: List[np.ndarray] = []
        self._gts: List[np.ndarray] = []

        self._dataset_done = False
        self._ep_init = True

        self._load_episode(self._ep_idx)

    def _find_episodes(self) -> List[str]:
        episodes = []
        for p in sorted(glob.glob(os.path.join(self._dataset_dir, "*"))):
            if not os.path.isdir(p):
                continue
            if not glob.glob(os.path.join(p, "*.mp4")):
                continue
            episodes.append(p)
        return episodes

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
        self._total_frames = len(self._frames)
        self._current_frame = 0

        import cv2

        self._videos = {
            k: cv2.VideoCapture(os.path.join(ep_path, f"{k}Img.mp4"))
            for k in ["left", "face", "right"]
        }

        self._preds = []
        self._gts = []

        logger.info(
            "Loaded episode %d/%d: %s (%d frames)",
            ep_idx + 1, len(self._episodes), self._ep_name, self._total_frames,
        )

    def _read_image(self, key: str, frame_idx: int) -> np.ndarray:
        import cv2

        cap = self._videos[key]
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            logger.warning("Failed to read frame %d from %s", frame_idx, key)
            return np.zeros((224, 224, 3), dtype=np.uint8)
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

    def get_obs(self) -> Dict[str, Any]:
        if self._dataset_done:
            return {"offline_dataset_status": "dataset_done"}

        if self._current_frame >= self._total_frames:
            self._finish_episode()
            self._ep_idx += 1
            if self._ep_idx >= len(self._episodes):
                logger.info("All episodes processed.")
                self._dataset_done = True
                return {"offline_dataset_status": "dataset_done"}
            self._load_episode(self._ep_idx)
            self._ep_init = True

        frame = self._frames[self._current_frame]
        images = {
            "face_view": self._read_image("face", self._current_frame),
            "left_wrist_view": self._read_image("left", self._current_frame),
            "right_wrist_view": self._read_image("right", self._current_frame),
        }
        slave_state = _build_slave_state(frame)
        grippers = np.array(
            [frame["follow_left_gripper"], frame["follow_right_gripper"]],
            dtype=np.float32,
        )

        status = "ep_init" if self._ep_init else "running"
        self._ep_init = False

        return {
            "images": images,
            "slave_state": slave_state,
            "grippers": grippers,
            "offline_dataset_status": status,
        }

    def execute_one_step(self, action: Dict[str, np.ndarray]):
        if self._current_frame >= self._total_frames:
            return

        arms = action["arms"]
        self._preds.append(arms.copy())

        gt_idx = min(self._current_frame + 1, self._total_frames - 1)
        gt = _build_master_state(self._frames[gt_idx])
        self._gts.append(gt)

        self._current_frame += 1

    def _finish_episode(self):
        if not self._preds:
            return

        preds = np.array(self._preds)
        gts = np.array(self._gts)

        output_path = str(self._output_dir / f"{self._ep_name}.jpg")
        _plot_pred_vs_gt(preds, gts, self._ep_name, output_path)
        logger.info("Saved plot: %s (%d frames)", output_path, len(preds))

    def homing(self):
        pass
