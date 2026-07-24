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
        logger.info("Loading policy: dir=%s (config=%s)", policy_dir, cfg.name)
        self._policy = _policy_config.create_trained_policy(
            cfg, policy_dir, default_prompt=default_prompt
        )
        logger.info("Policy loaded. metadata=%s", self._policy.metadata)

        # Locate the Normalize transform in the inference pipeline so we
        # can patch its norm_stats when the scheduler sends a wider state
        # than the stats were computed on (e.g. 32-dim vs 14-dim).
        self._normalize_transform = self._find_normalize_transform()

    # ------------------------------------------------------------------
    # Infer
    # ------------------------------------------------------------------
    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        state = obs.get("state")
        norm_t = self._normalize_transform

        if state is not None and norm_t is not None:
            stats = norm_t.norm_stats
            if stats is not None and "state" in stats:
                state_dim = state.shape[-1]
                stats_dim = stats["state"].q01.shape[-1]
                if state_dim > stats_dim:
                    # Pad norm_stats so the pipeline's Normalize can
                    # broadcast across the full state width.
                    padded = dict(stats)
                    padded["state"] = self._pad_norm_stats(stats["state"], state_dim)
                    object.__setattr__(norm_t, "norm_stats", padded)
                    try:
                        result = self._policy.infer(obs)
                    finally:
                        object.__setattr__(norm_t, "norm_stats", stats)
                    return {
                        "actions": np.asarray(result["actions"], dtype=np.float32),
                        "policy_timing": result.get("policy_timing", {}),
                    }

        result = self._policy.infer(obs)
        return {
            "actions": np.asarray(result["actions"], dtype=np.float32),
            "policy_timing": result.get("policy_timing", {}),
        }

    # ------------------------------------------------------------------
    # NormStats helpers
    # ------------------------------------------------------------------
    def _find_normalize_transform(self):
        """Return the Normalize transform instance from the policy pipeline."""
        import openpi.transforms as _transforms

        transforms = getattr(self._policy, "_input_transform", None)
        if transforms is None:
            return None
        for t in getattr(transforms, "transforms", []):
            if isinstance(t, _transforms.Normalize):
                return t
        return None

    @staticmethod
    def _pad_norm_stats(stats, target_dim: int):
        """Pad a NormStats from its native dim to *target_dim*.

        Repeats the original stats to fill every native-dim chunk,
        leaving the remainder (padding region) as identity.
        """
        import dataclasses
        import numpy as np

        native_dim = stats.q01.shape[-1]
        n_full = target_dim // native_dim

        def _pad(arr):
            a = np.asarray(arr)
            chunks = [a] * n_full
            remainder = target_dim - n_full * native_dim
            if remainder > 0:
                chunks.append(np.zeros(remainder, dtype=a.dtype))
            return np.concatenate(chunks)

        def _pad_ones(arr):
            a = np.asarray(arr)
            chunks = [a] * n_full
            remainder = target_dim - n_full * native_dim
            if remainder > 0:
                chunks.append(np.ones(remainder, dtype=a.dtype))
            return np.concatenate(chunks)

        return dataclasses.replace(
            stats,
            mean=_pad(stats.mean),
            std=_pad_ones(stats.std),
            q01=_pad(stats.q01),
            q99=_pad_ones(stats.q99),
        )

    def get_metadata(self) -> Dict[str, Any]:
        """Expose training-time parameters for scheduler auto-configuration.

        Returns (fields absent when unknown):
            mode: x2robot policy mode ("s2s", "sm2sm", ...).
            state_history_size / state_future_size / state_step:
                state sequence layout.
            slave_state_dim: dimension of the slave part of the state.
            action_dim: data action dim (e.g. 29 = 28 + phase).
            action_horizon: model prediction horizon (policy steps).
            policy_hz: training dataset frame rate (policy step rate).
            key_state: phase/key-state spec from the training dataset
                (phase_dim_index, ordered_key_frame_specs,
                annotation_relative_path, phase_labels, ...).
        """
        meta: Dict[str, Any] = {}
        data_cfg = self._train_config.data
        for field in ("mode", "state_history_size", "state_future_size",
                      "state_step", "slave_state_dim", "action_dim"):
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
            key_state = datasets[0].get("key_state")
            if key_state is not None:
                # Drop the bulky per-episode list — schedulers/controllers
                # resolve episodes from raw annotations instead.
                meta["key_state"] = {k: v for k, v in key_state.items() if k != "episodes"}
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
