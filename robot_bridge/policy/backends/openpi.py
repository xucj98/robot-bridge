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
from robot_bridge.policy.deployment_metadata import (
    load_manifest,
    mode_requires_phase,
    normalize_phase,
    runtime_metadata,
)

logger = logging.getLogger(__name__)


def _parse_prompt_catalogs(value: Any) -> Dict[str, list[str]]:
    """Validate deployment fallbacks keyed by LeRobot dataset repo_id."""
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError("prompt_catalogs must be a mapping of repo_id to prompt lists")
    catalogs: Dict[str, list[str]] = {}
    for raw_repo_id, raw_prompts in value.items():
        if not isinstance(raw_repo_id, str) or not raw_repo_id.strip():
            raise ValueError("prompt_catalogs repo_id keys must be non-empty strings")
        if not isinstance(raw_prompts, list) or not raw_prompts:
            raise ValueError(f"prompt_catalogs[{raw_repo_id!r}] must be a non-empty list")
        prompts = []
        for prompt in raw_prompts:
            if not isinstance(prompt, str) or not prompt.strip():
                raise ValueError(
                    f"prompt_catalogs[{raw_repo_id!r}] must contain non-empty strings"
                )
            if prompt in prompts:
                raise ValueError(f"prompt_catalogs[{raw_repo_id!r}] contains duplicates")
            prompts.append(prompt)
        catalogs[raw_repo_id.strip()] = prompts
    return catalogs


def _prompts_from_datasets(
    datasets: list[Dict[str, Any]], catalogs: Dict[str, list[str]]
) -> list[str]:
    """Resolve prompts from checkpoint metadata, then deployment fallbacks."""
    prompts: list[str] = []

    def append(prompt: Any) -> None:
        if isinstance(prompt, str) and prompt and prompt not in prompts:
            prompts.append(prompt)

    # New checkpoints snapshot LeRobot's ordered task list directly.  Older
    # phase-annotated checkpoints only carry prompts on key-state episodes.
    for dataset in datasets:
        for prompt in dataset.get("tasks") or []:
            append(prompt)
        for episode in (dataset.get("key_state") or {}).get("episodes") or []:
            append(episode.get("prompt"))
    if prompts:
        return prompts

    # Checkpoints written before task-list capture need a deployment-side
    # catalog.  Match by repo_id so switching models cannot leak prompts from
    # one task family into another.
    for dataset in datasets:
        for prompt in catalogs.get(dataset.get("repo_id"), []):
            append(prompt)
    return prompts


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
        prompt_catalogs: Optional mapping from dataset repo_id to the exact
            ordered training prompts.  Used only when checkpoint metadata
            predates direct task-list capture.
        attention_maps: Optional JAX attention-map configuration.  When
            enabled, ``layer`` and ``head`` select the transformer layer/head
            whose action-to-image attention is returned by a patched openpi.
    """

    def __init__(self, config: Dict[str, Any]):
        policy_dir = config["policy_dir"]
        policy_config = config.get("policy_config")
        default_prompt = config.get("default_prompt")
        self._prompt_catalogs = _parse_prompt_catalogs(config.get("prompt_catalogs"))
        # Manual fallback for legacy checkpoints whose metadata lacks
        # the training fps (no datasets.json).
        self._policy_hz_override = config.get("policy_hz")
        attention = config.get("attention_maps") or {}
        self._attention_config = {
            "enabled": bool(attention.get("enabled", False)),
            "layer": int(attention.get("layer", 12)),
            "head": int(attention.get("head", 3)),
        }
        if self._attention_config["layer"] < 0 or self._attention_config["head"] < 0:
            raise ValueError("attention_maps layer/head must be non-negative")
        self._attention_missing_logged = False

        # Read and validate the lightweight deployment contract before JAX
        # allocates GPU memory or the large parameter tree is loaded.
        self._deployment_manifest = load_manifest(policy_dir)

        from openpi.policies import policy_config as _policy_config

        # Newer openpi checkpoints carry their training config and dataset
        # metadata with the checkpoint.  Older openpi revisions do not have
        # the checkpoint_metadata module at all, so keep the explicit
        # policy_config fallback usable with those installations.
        try:
            from openpi.training import checkpoint_metadata as _checkpoint_metadata
        except ImportError:
            _checkpoint_metadata = None

        self._datasets_metadata: Dict[str, Any] = {}
        cfg = None
        if _checkpoint_metadata is not None:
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
                pass

        if cfg is None:
            if not policy_config:
                raise ValueError(
                    f"Checkpoint {policy_dir} has no readable saved metadata; "
                    "pass policy_config for legacy checkpoints."
                ) from None
            from openpi.training import config as _config

            if _checkpoint_metadata is None:
                logger.info(
                    "Installed openpi has no checkpoint_metadata module; "
                    "falling back to policy_config=%s",
                    policy_config,
                )
            else:
                logger.info("No checkpoint metadata, falling back to policy_config=%s", policy_config)
            cfg = _config.get_config(policy_config)

        if _checkpoint_metadata is not None:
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
        if self._attention_config["enabled"]:
            # The companion openpi JAX patch consumes this deployment-only
            # key before running the normal input transforms.
            obs = dict(obs)
            obs["_attention_config"] = dict(self._attention_config)
        result = self._policy.infer(obs)
        output = {
            "actions": np.asarray(result["actions"], dtype=np.float32),
            "policy_timing": result.get("policy_timing", {}),
        }
        heatmaps = result.get("action_attention_heatmaps")
        if heatmaps is not None:
            output["action_attention_heatmaps"] = {
                str(name): np.asarray(value, dtype=np.float32)
                for name, value in heatmaps.items()
            }
            output["action_attention_metadata"] = dict(
                result.get("action_attention_metadata") or {}
            )
        elif self._attention_config["enabled"] and not self._attention_missing_logged:
            logger.warning(
                "Attention maps are enabled, but openpi returned none. Apply the "
                "JAX attention patch shipped with robot-bridge and restart the policy server."
            )
            self._attention_missing_logged = True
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
            prompts: distinct training prompts in first-appearance
                order (absent for promptless checkpoints).
            policy_dir: the loaded checkpoint directory — a fact
                about this server instance (not training-time), used
                e.g. by the scheduler to stamp recording names.
        """
        meta: Dict[str, Any] = {
            "policy_dir": self._policy_dir,
            "attention_maps": dict(self._attention_config),
        }
        data_cfg = self._train_config.data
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
                # Drop the bulky per-episode list — schedulers/controllers
                # resolve episodes from raw annotations instead.
                meta["key_state"] = {k: v for k, v in key_state.items() if k != "episodes"}
            prompts = _prompts_from_datasets(datasets, self._prompt_catalogs)
            if prompts:
                meta["prompts"] = prompts

        # New checkpoints carry one portable manifest that both Policy Manager
        # and this backend can consume without guessing from directory names.
        # It is generated from the resolved training config, so it wins over
        # redundant legacy fields while mismatches remain visible in logs.
        if self._deployment_manifest is not None:
            for key, value in runtime_metadata(self._deployment_manifest).items():
                if key in meta and meta[key] != value:
                    logger.warning(
                        "Checkpoint deployment metadata %s=%r differs from legacy "
                        "metadata %r — using deployment.json.", key, value, meta[key]
                    )
                meta[key] = value

        # A phase is exposed independently from prompts.  Legacy key_state
        # metadata is normalized into the new runtime shape so old checkpoints
        # remain usable during migration.
        if "phase" not in meta and "key_state" in meta:
            meta["phase"] = normalize_phase(meta["key_state"])
        if mode_requires_phase(meta.get("mode")) and "phase" not in meta:
            raise ValueError(
                f"Checkpoint mode {meta.get('mode')!r} requires phase metadata, "
                "but metadata/deployment.json (or legacy key_state) does not define it."
            )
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
