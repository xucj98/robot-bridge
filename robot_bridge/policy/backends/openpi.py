"""OpenPI backend — loads an openpi policy checkpoint directly in-process.

Requires the ``openpi`` package (installed in the openpi Python
environment with JAX + CUDA).  All openpi imports are lazy so this
module can be imported without openpi installed.

The training config is loaded from the checkpoint itself
(``<policy_dir>/metadata/train_config.yaml``, written at training
time).  ``policy_config`` is only needed as a legacy fallback for
checkpoints that predate config saving.
"""


import dataclasses
import hashlib
import importlib.metadata
import json
import logging
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from robot_bridge.policy.backends.base import PolicyBackend

logger = logging.getLogger(__name__)

_RMBENCH_KEY_STATE_SNAPSHOT = Path("metadata/rmbench_data_meta/key_state_config.yaml")


def _load_rmbench_key_state_snapshot(policy_dir: str | Path) -> dict[str, Any] | None:
    """Load RMBench's portable, safe-YAML key-state snapshot when present."""
    path = Path(policy_dir) / _RMBENCH_KEY_STATE_SNAPSHOT
    if not path.is_file():
        return None
    try:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise ValueError(f"Invalid RMBench key-state snapshot at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise TypeError(f"RMBench key-state snapshot at {path} must be a mapping")
    return payload


def _memory_initial_ids(fields: list[dict[str, Any]]) -> list[int]:
    values = []
    for field in fields:
        labels = field.get("labels") or []
        initial = field.get("initial_value")
        if not isinstance(labels, list) or initial not in labels:
            raise ValueError(
                f"Shared-memory field {field.get('name', '<unnamed>')!r} has no valid initial_value"
            )
        values.append(labels.index(initial))
    return values


def _snapshot_fields(snapshot: dict[str, Any], source: str, *, dense: bool) -> list[dict[str, Any]]:
    container = snapshot.get(source)
    raw_fields = container.get("fields") if isinstance(container, dict) else None
    if not isinstance(raw_fields, list) or not raw_fields:
        raise ValueError(f"RMBench snapshot has no {source}.fields")

    dimensions: dict[str, list[int]] = {}
    if dense:
        candidates = [snapshot.get("phase"), *(snapshot.get("attributes") or []), *(snapshot.get("execution") or [])]
        for candidate in candidates:
            if not isinstance(candidate, dict):
                continue
            name, dim = candidate.get("name"), candidate.get("dim")
            if isinstance(name, str) and isinstance(dim, list) and len(dim) == 2:
                dimensions[name] = [int(dim[0]), int(dim[1])]

    fields = []
    for raw in raw_fields:
        if not isinstance(raw, dict):
            raise TypeError(f"RMBench {source}.fields must contain mappings")
        field = dict(raw)
        if dense:
            name = field.get("name")
            if name not in dimensions:
                raise ValueError(f"RMBench full-state field {name!r} has no dense dimensions")
            field["dim"] = dimensions[name]
        fields.append(field)
    return fields


def _merge_memory_fields(
    key_state: dict[str, Any], policy_metadata: dict[str, Any]
) -> list[dict[str, Any]]:
    """Combine dataset schema with train-time dense encodings by field name."""
    raw_fields = key_state.get("fields") or []
    schema = policy_metadata.get("memory_schema") or []
    if not isinstance(raw_fields, list) or not isinstance(schema, list):
        raise TypeError("Shared-memory fields and memory_schema must be lists")
    schema_by_name = {
        field.get("name"): field
        for field in schema
        if isinstance(field, dict) and isinstance(field.get("name"), str)
    }
    fields = []
    for raw in raw_fields:
        if not isinstance(raw, dict):
            raise TypeError("Shared-memory fields must contain mappings")
        field = dict(raw)
        configured = schema_by_name.get(field.get("name"))
        if configured is not None:
            field.update(configured)
        fields.append(field)
    if not fields:
        fields = [dict(field) for field in schema if isinstance(field, dict)]
    if not fields:
        raise ValueError("Shared-memory metadata has no fields")
    return fields


def _rmbench_metadata_from_snapshot(
    snapshot: dict[str, Any], *, key_state_token_mode: str
) -> dict[str, Any]:
    """Build inference metadata for rearrange checkpoints without datasets.json."""
    dataset = snapshot.get("dataset")
    state_layout = snapshot.get("state_layout")
    if not isinstance(dataset, dict) or not isinstance(state_layout, dict):
        raise TypeError("RMBench key-state snapshot requires dataset and state_layout mappings")
    fps = dataset.get("fps")
    robot_dim = state_layout.get("robot_dim")
    if not isinstance(fps, int | float) or not isinstance(robot_dim, int):
        raise TypeError("RMBench key-state snapshot requires numeric dataset.fps and state_layout.robot_dim")

    if key_state_token_mode not in {"disabled", "serial"}:
        raise ValueError(
            "RMBench simulation supports dense or serial key-state checkpoints, "
            f"got key_state_token_mode={key_state_token_mode!r}"
        )
    token_mode = key_state_token_mode == "serial"
    fields = _snapshot_fields(
        snapshot,
        "structured_state_tokens" if token_mode else "semantic_memory",
        dense=not token_mode,
    )
    memory: dict[str, Any] = {
        "encoding": "shared_memory",
        "representation": "state_token_serial_soft" if token_mode else "full_state",
        "fields": fields,
        "schema": fields,
        "initial_ids": _memory_initial_ids(fields),
    }
    if token_mode:
        token_spec = snapshot.get("structured_state_tokens")
        stride = token_spec.get("query_stride") if isinstance(token_spec, dict) else None
        action_dim = robot_dim
    else:
        dimensions = [field["dim"] for field in fields]
        memory_start = min(dim[0] for dim in dimensions)
        memory_stop = max(dim[1] for dim in dimensions)
        if memory_start != robot_dim:
            raise ValueError(
                f"RMBench dense memory starts at {memory_start}, expected robot_dim={robot_dim}"
            )
        memory["dense_layout"] = {"robot_dim": robot_dim, "memory_dim": [memory_start, memory_stop]}
        stride = None
        action_dim = memory_stop

    return {
        "policy_hz": float(fps),
        "query_stride": int(stride) if isinstance(stride, int | float) else 20,
        "action_dim": action_dim,
        "memory": memory,
        "rmbench_task": dataset.get("task"),
    }


def _shared_memory_layout(
    key_state: dict[str, Any], data_config: Any, policy_metadata: dict[str, Any]
) -> dict[str, Any]:
    """Normalize dense layouts from both old SM2SM and S2M-v2 metadata."""
    raw_layout = key_state.get("dense_layout") or {}
    if not isinstance(raw_layout, dict):
        raw_layout = {}
    layout = dict(raw_layout)
    robot_dim = raw_layout.get("robot_dim")
    if not isinstance(robot_dim, int):
        robot_range = raw_layout.get("robot_action_dim") or raw_layout.get("robot_state_dim")
        if isinstance(robot_range, list | tuple) and len(robot_range) == 2:
            robot_dim = int(robot_range[1])
        else:
            robot_dim = int(getattr(data_config, "robot_state_dim", 28))

    memory_range = raw_layout.get("memory_dim")
    if not (isinstance(memory_range, list | tuple) and len(memory_range) == 2):
        ranges = []
        for value in (raw_layout.get("memory_fields") or {}).values():
            if isinstance(value, list | tuple) and len(value) == 2:
                ranges.append([int(value[0]), int(value[1])])
        if not ranges:
            for field in policy_metadata.get("memory_schema") or []:
                encoding = field.get("dense_encoding") if isinstance(field, dict) else None
                dim = encoding.get("dims") if isinstance(encoding, dict) else None
                if isinstance(dim, list | tuple) and len(dim) == 2:
                    ranges.append([int(dim[0]), int(dim[1])])
        memory_range = [min(value[0] for value in ranges), max(value[1] for value in ranges)] if ranges else [robot_dim, robot_dim]

    layout["robot_dim"] = robot_dim
    layout["memory_dim"] = [int(memory_range[0]), int(memory_range[1])]
    return layout


def _openpi_provenance(module, checkpoint: Path, cfg, policy) -> dict:
    """Read actual loaded source and small runtime identities once, never weights."""
    module_path = Path(module.__file__).resolve(strict=True)
    root = Path(subprocess.check_output(
        ["git", "-C", str(module_path.parent), "rev-parse", "--show-toplevel"], text=True
    ).strip())
    def git(*args):
        return subprocess.check_output(["git", "-C", str(root), *args], env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    def identity(path):
        path = path.resolve(strict=True)
        return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    digest = hashlib.sha256()
    gitlinks = {}
    for entry in git("ls-files", "--stage", "-z").split(b"\0"):
        if not entry:
            continue
        header, name = entry.split(b"\t", 1)
        mode, commit, stage = header.split()
        if mode == b"160000":
            if stage != b"0":
                raise ValueError("Unmerged OpenPI submodule: " + os.fsdecode(name))
            path = root / os.fsdecode(name)
            state = {"index_commit": commit.decode(), "checkout_commit": None,
                     "state": "uninitialized" if path.is_dir() else "missing", "status_porcelain_hex": None}
            if path.is_symlink():
                raise ValueError("OpenPI submodule path is a symlink: " + str(path))
            if (path / ".git").exists():
                state["checkout_commit"] = git("-C", str(path), "rev-parse", "HEAD").decode().strip()
                status = git("-C", str(path), "status", "--porcelain=v1", "-z", "--untracked-files=all", "--ignore-submodules=none")
                state.update(state="dirty" if status else "clean", status_porcelain_hex=status.hex())
            gitlinks[os.fsdecode(name)] = state
    names = git("ls-files", "-z", "--cached", "--others", "--exclude-standard")
    for name in sorted(set(names.split(b"\0")) - {b""}):
        path = root / os.fsdecode(name)
        if os.fsdecode(name) in gitlinks:
            content = json.dumps(gitlinks[os.fsdecode(name)], sort_keys=True, separators=(",", ":")).encode()
            digest.update(name + b"\0gitlink\0" + hashlib.sha256(content).digest())
            continue
        if not path.exists() and not path.is_symlink():
            continue
        content = os.fsencode(os.readlink(path)) if path.is_symlink() else path.read_bytes()
        mode = b"symlink" if path.is_symlink() else b"executable" if path.stat().st_mode & 0o111 else b"file"
        digest.update(name + b"\0" + mode + b"\0" + hashlib.sha256(content).digest())
    def describe(value):
        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        if isinstance(value, (list, tuple)):
            return [describe(item) for item in value]
        if isinstance(value, dict):
            return {str(key): describe(item) for key, item in value.items()}
        if isinstance(value, np.ndarray):
            return value.tolist() if value.size <= 64 else {"shape": list(value.shape), "dtype": str(value.dtype)}
        fields = {field.name: describe(getattr(value, field.name)) for field in dataclasses.fields(value)
                  if field.name not in {"norm_stats", "tokenizer"}} if dataclasses.is_dataclass(value) else {}
        return {"type": type(value).__module__ + "." + type(value).__qualname__, "params": fields}
    return {
        "source": {"root": str(root), "module_path": str(module_path),
                   "commit": git("rev-parse", "HEAD").decode().strip(),
                   "content_sha256": digest.hexdigest(), "scope": ".", "method": "git-visible-name-mode-sha256+gitlink-state-v1", "gitlinks": gitlinks},
        "interpreter": {"executable": sys.executable, "prefix": sys.prefix, "base_prefix": sys.base_prefix,
                        "python_version": sys.version, "binary": identity(Path(sys.executable)),
                        "lock": identity(root / "uv.lock"),
                        "packages": {d.metadata["Name"]: d.version for d in importlib.metadata.distributions()}},
        "checkpoint": {"actual_path": str(checkpoint),
                       "step": int(checkpoint.name) if checkpoint.name.isdecimal() else None,
                       "step_source": "checkpoint directory basename"},
        "effective_settings": {"config_name": cfg.name, "model_config": describe(cfg.model),
                               "input_transforms": describe(policy._input_transform),
                               "output_transforms": describe(policy._output_transform),
                               "sample_kwargs": describe(policy._sample_kwargs)},
    }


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

    def __init__(self, config: dict[str, Any]):
        from openpi.shared import download

        policy_dir = Path(download.maybe_download(str(config["policy_dir"]))).resolve(strict=True)
        policy_config = config.get("policy_config")
        default_prompt = config.get("default_prompt")
        # Manual fallback for legacy checkpoints whose metadata lacks
        # the training fps (no datasets.json).
        self._policy_hz_override = config.get("policy_hz")

        from openpi.policies import policy_config as _policy_config
        from openpi.training import checkpoint_metadata as _checkpoint_metadata

        self._datasets_metadata: dict[str, Any] = {}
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
        self._provenance = _openpi_provenance(_policy_config, policy_dir, cfg, self._policy)
        logger.info("Policy loaded. metadata=%s", self._policy.metadata)

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        result = self._policy.infer(obs)
        # Keep the infer dictionary extensible. In particular, serial-memory
        # policies return key_state_prediction/logits for the scheduler to own
        # and feed back on its next request. The backend remains stateless.
        output = dict(result)
        output["actions"] = np.asarray(result["actions"], dtype=np.float32)
        return output

    def reset(self) -> None:
        """Keep RM recurrence in the scheduler, so the backend has no state to clear."""
        return

    def get_metadata(self) -> dict[str, Any]:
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
            memory_config: canonical resolved Memory v1 configuration saved
                with a new checkpoint.  This is passed through without
                interpreting or translating it; schedulers validate it with
                openpi_client.memory_config when that capability is present.
            prompts: distinct training prompts in first-appearance
                order (absent for promptless checkpoints).
            policy_dir: the loaded checkpoint directory — a fact
                about this server instance (not training-time), used
                e.g. by the scheduler to stamp recording names.
        """
        meta: dict[str, Any] = {"policy_dir": self._policy_dir}
        if hasattr(self, "_provenance"):
            meta["provenance"] = self._provenance
        data_cfg = self._train_config.data
        policy_metadata = self._policy.metadata or {}
        if not isinstance(policy_metadata, dict):
            raise TypeError("OpenPI policy metadata must be a mapping")
        # Memory v1 is self-contained in checkpoint metadata.  Keep this
        # opaque here: parser and validation ownership belongs to
        # openpi_client.memory_config, which lets old checkpoints continue
        # through the established metadata path unchanged.
        if "memory_config" in policy_metadata:
            meta["memory_config"] = policy_metadata["memory_config"]
        snapshot = _load_rmbench_key_state_snapshot(self._policy_dir)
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
        if not isinstance(x2robot_meta, dict):
            raise TypeError("policy_metadata.x2robot must be a mapping")
        for field in (
            "mode",
            "state_history_size",
            "state_future_size",
            "state_step",
            "slave_state_dim",
            "query_stride",
            "source_fps",
            "target_fps",
            "latency_step",
            "master_action_dim",
        ):
            if field not in meta and x2robot_meta.get(field) is not None:
                meta[field] = x2robot_meta[field]
        if x2robot_meta:
            meta["x2robot"] = dict(x2robot_meta)
        if meta.get("query_stride") is None and policy_metadata.get("query_stride") is not None:
            meta["query_stride"] = int(policy_metadata["query_stride"])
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
                if isinstance(spec, dict)
                and spec.get("dtype") in ("video", "image")
                and isinstance(spec.get("shape"), list | tuple)
                and len(spec["shape"]) >= 2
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
                    memory["fields"] = _merge_memory_fields(key_state, policy_metadata)
                    memory["schema"] = [dict(field) for field in memory["fields"]]
                    memory["initial_ids"] = _memory_initial_ids(memory["fields"])
                    memory["dense_layout"] = _shared_memory_layout(
                        key_state, data_cfg, policy_metadata
                    )
                    memory["episode_names"] = [
                        episode["source_episode"]
                        for episode in episodes
                        if isinstance(episode, dict) and episode.get("source_episode")
                    ]
                    meta["memory"] = memory
                    robot_dim = int(memory["dense_layout"]["robot_dim"])
                    memory_dim_range = memory["dense_layout"]["memory_dim"]
                    representation = str(memory.get("representation") or "")
                    meta["action_dim"] = (
                        int(memory_dim_range[1]) if representation == "full_state" else robot_dim
                    )
                    if key_state.get("query_stride") is not None:
                        meta["query_stride"] = int(key_state["query_stride"])
                else:
                    # Drop the bulky per-episode list — phase-aware controllers
                    # resolve episodes from raw annotations instead.
                    meta["key_state"] = {k: v for k, v in key_state.items() if k != "episodes"}

        if meta.get("memory") is None and snapshot is not None:
            meta.update(
                _rmbench_metadata_from_snapshot(
                    snapshot,
                    key_state_token_mode=str(
                        getattr(self._train_config.model, "key_state_token_mode", "disabled")
                    ),
                )
            )

        if meta.get("memory") is not None and not meta.get("prompts") and snapshot is not None:
            # Rearrange snapshots deliberately carry no prompt. A task prompt
            # is only a fallback for datasets that explicitly recorded one;
            # the simulation scheduler otherwise uses episode_info.prompt.
            dataset = snapshot.get("dataset") or {}
            prompt = dataset.get("task_prompt") if isinstance(dataset, dict) else None
            if prompt:
                meta["prompts"] = [str(prompt)]
        if "policy_hz" not in meta and meta.get("target_fps") is not None:
            meta["policy_hz"] = float(meta["target_fps"])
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
