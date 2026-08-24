"""OpenPI backend — loads an openpi policy checkpoint directly in-process.

Requires the ``openpi`` package (installed in the openpi Python
environment with JAX + CUDA).  All openpi imports are lazy so this
module can be imported without openpi installed.

The training config is loaded from the checkpoint itself
(``<policy_dir>/metadata/train_config.yaml``, written at training
time).  ``policy_config`` is only needed as a legacy fallback for
checkpoints that predate config saving.
"""


import logging
from typing import Any, Dict

import numpy as np

from robot_bridge.policy.backends.base import PolicyBackend

logger = logging.getLogger(__name__)


class OpenPiBackend(PolicyBackend):
    """Loads an openpi policy checkpoint and calls ``policy.infer()`` directly.

    Config params:
        policy_dir: Checkpoint directory path.
        policy_config: Optional training config name (e.g.
            ``"pick_sm2sm"``).  Only used as a fallback for legacy
            checkpoints without saved metadata.
        policy_hz: Optional fallback training fps for legacy
            checkpoints without dataset metadata.  Ignored (with a
            warning) when it conflicts with the checkpoint metadata.
        default_prompt: Optional default prompt string.
    """

    def __init__(self, config: Dict[str, Any]):
        policy_dir = config["policy_dir"]
        policy_config = config.get("policy_config")
        default_prompt = config.get("default_prompt")
        # Manual fallback for legacy checkpoints whose metadata lacks
        # the training fps (no datasets.json).
        self._policy_hz_override = config.get("policy_hz")

        from openpi.policies import policy_config as _policy_config
        from openpi.training import checkpoint_metadata as _checkpoint_metadata

        self._datasets_metadata: Dict[str, Any] = {}
        try:
            cfg = _checkpoint_metadata.load_train_config(policy_dir)
            logger.info("Loaded train config from checkpoint metadata: %s", policy_dir)
            if policy_config and policy_config != cfg.name:
                logger.warning(
                    "Config policy_config=%r differs from the checkpoint's saved "
                    "config %r — using the checkpoint metadata.",
                    policy_config, cfg.name,
                )
        except FileNotFoundError:
            if not policy_config:
                raise ValueError(
                    f"Checkpoint {policy_dir} has no saved metadata; "
                    "pass policy_config for legacy checkpoints."
                ) from None
            from openpi.training import config as _config
            logger.info("No checkpoint metadata, falling back to policy_config=%s", policy_config)
            cfg = _config.get_config(policy_config)

        try:
            self._datasets_metadata = _checkpoint_metadata.load_datasets(policy_dir)
        except (FileNotFoundError, ValueError) as e:
            # Legacy checkpoint: fps/key_state are unavailable.  The
            # training-config fields (state layout etc.) still come from
            # the train config; policy_hz can be given via config.
            logger.warning("No dataset metadata in checkpoint: %s", e)

        self._train_config = cfg
        self._policy_dir = str(policy_dir)
        logger.info("Loading policy: dir=%s (config=%s)", policy_dir, cfg.name)
        self._policy = _policy_config.create_trained_policy(
            cfg, policy_dir, default_prompt=default_prompt
        )
        logger.info("Policy loaded. metadata=%s", self._policy.metadata)

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        result = self._policy.infer(obs)
        # Keep the infer dictionary extensible. In particular, serial-memory
        # policies return key_state_prediction/logits for the scheduler to own
        # and feed back on its next request. The backend remains stateless.
        output = dict(result)
        output["actions"] = np.asarray(result["actions"], dtype=np.float32)
        return output

    def get_metadata(self) -> Dict[str, Any]:
        """Expose training-time parameters for scheduler auto-configuration.

        Returns (fields absent when unknown):
            mode: x2robot policy mode ("s2s", "sm2sm", ...).
            project_from_sm2sm: True when the checkpoint projects the
                full sm2sm data into `mode` server-side (client keeps
                sending sm2sm-form states; returned actions are already
                sliced to the mode's output half).  Absent/False for
                native-mode checkpoints.
            state_history_size / state_future_size / state_step:
                state sequence layout.
            slave_state_dim: dimension of the slave part of the state.
            action_dim: data-space action dim — the width of the
                actions the server returns over the wire (28 = sm2sm,
                29 = 28 + phase, 14 = a single s/m half).  NOT the
                model's padded width (that is model_action_dim).
            action_horizon: model prediction horizon (policy steps).
            policy_hz: training dataset frame rate (policy step rate).
            image_resolutions: ``{view_name: [H, W]}`` — the per-camera
                resolution of the training LeRobot dataset.  The
                conversion resizes raw frames to this without
                preserving aspect ratio, so schedulers must apply the
                same stretch at inference time.
            key_state: phase/key-state spec from the training dataset
                (phase_dim_index, ordered_key_frame_specs,
                annotation_relative_path, phase_labels, ...).
            memory: shared-memory schema and representation. This is
                descriptive metadata only; recurrent values remain owned
                by the scheduler and travel in the ordinary infer dict.
            prompts: distinct training prompts in first-appearance
                order (absent for promptless checkpoints).
            policy_dir: the loaded checkpoint directory — a fact
                about this server instance (not training-time), used
                e.g. by the scheduler to stamp recording names.
        """
        meta: Dict[str, Any] = {"policy_dir": self._policy_dir}
        data_cfg = self._train_config.data
        policy_metadata = self._policy.metadata or {}
        # project_from_sm2sm: the checkpoint was trained on the full
        # sm2sm dataset with a server-side projection into `mode`
        # (state is projected after normalization, actions are
        # returned already sliced to the output half).  Legacy configs
        # predate the field — absent means a native-mode checkpoint.
        # random_drop_*: training-time augmentation rates.  The
        # scheduler needs random_drop_master to decide whether the
        # first-iteration drop-master form may set the mask bit — a
        # checkpoint trained with rate 0 never saw mask=1, and feeding
        # it one produces out-of-distribution garbage (measured on a
        # dm=0 s2m: 0.29m instantaneous jump from rest).
        for field in ("mode", "project_from_sm2sm", "state_history_size",
                      "state_future_size", "state_step", "slave_state_dim",
                      "action_dim", "random_drop_master",
                      "random_drop_future", "random_drop_history"):
            value = getattr(data_cfg, field, None)
            if value is not None:
                meta[field] = value
        x2robot_meta = policy_metadata.get("x2robot") or {}
        for field in ("mode", "state_history_size", "state_future_size", "state_step", "slave_state_dim"):
            if field not in meta and x2robot_meta.get(field) is not None:
                meta[field] = x2robot_meta[field]
        action_horizon = getattr(self._train_config.model, "action_horizon", None)
        if action_horizon is not None:
            meta["action_horizon"] = action_horizon
        model_action_dim = getattr(self._train_config.model, "action_dim", None)
        if model_action_dim is not None:
            meta["model_action_dim"] = model_action_dim

        datasets = self._datasets_metadata.get("datasets", [])
        if datasets:
            fps = datasets[0].get("fps")
            if fps is not None:
                meta["policy_hz"] = float(fps)
            features = datasets[0].get("features") or {}
            resolutions = {
                name: [int(spec["shape"][0]), int(spec["shape"][1])]
                for name, spec in features.items()
                if spec.get("dtype") in ("video", "image")
            }
            if resolutions:
                meta["image_resolutions"] = resolutions
            key_state = datasets[0].get("key_state")
            if key_state is not None:
                # Distinct training prompts in first-appearance order —
                # the scheduler's 0-9 prompt selection indexes this list.
                prompts = []
                for ep in key_state.get("episodes") or []:
                    prompt = ep.get("prompt")
                    if prompt and prompt not in prompts:
                        prompts.append(prompt)
                if prompts:
                    meta["prompts"] = prompts
                if key_state.get("encoding") == "shared_memory":
                    episodes = key_state.get("episodes") or []
                    memory = {k: v for k, v in key_state.items() if k != "episodes"}
                    memory["representation"] = policy_metadata.get(
                        "representation", getattr(data_cfg, "representation", None)
                    )
                    memory["schema"] = policy_metadata.get("memory_schema") or []
                    memory["episode_names"] = [
                        episode["source_episode"]
                        for episode in episodes
                        if episode.get("source_episode")
                    ]
                    meta["memory"] = memory
                    robot_dim = int(memory.get("dense_layout", {}).get("robot_dim", 28))
                    memory_dim_range = memory.get("dense_layout", {}).get("memory_dim", [robot_dim, robot_dim])
                    representation = str(memory.get("representation") or "")
                    meta["action_dim"] = (
                        int(memory_dim_range[1]) if representation == "full_state" else robot_dim
                    )
                else:
                    # Drop the bulky per-episode list — phase-aware controllers
                    # resolve episodes from raw annotations instead.
                    meta["key_state"] = {k: v for k, v in key_state.items() if k != "episodes"}

        if meta.get("memory") is not None and not meta.get("prompts"):
            # RMBench checkpoints snapshot the conversion config beside the
            # portable train/dataset metadata. Use its task prompt when the
            # LeRobot dataset metadata does not carry per-episode prompts.
            from pathlib import Path
            import yaml

            snapshot = Path(self._policy_dir) / "metadata" / "rmbench_data_meta" / "key_state_config.yaml"
            if snapshot.is_file():
                payload = yaml.safe_load(snapshot.read_text(encoding="utf-8")) or {}
                prompt = (payload.get("dataset") or {}).get("task_prompt")
                if prompt:
                    meta["prompts"] = [str(prompt)]
        if self._policy_hz_override is not None:
            override = float(self._policy_hz_override)
            if "policy_hz" not in meta:
                meta["policy_hz"] = override
            elif meta["policy_hz"] != override:
                logger.warning(
                    "Config policy_hz=%.1f differs from checkpoint metadata "
                    "fps=%.1f — using the checkpoint value.",
                    override, meta["policy_hz"],
                )
        return meta
