"""Portable deployment metadata stored next to an OpenPI checkpoint.

``metadata/deployment.json`` is intentionally independent of OpenPI's Python
types.  Policy Manager can inspect it without importing JAX/OpenPI, while the
policy backend turns the same document into its runtime ``get_metadata``
response.  The training config remains the source of truth; this file is a
materialized, immutable deployment contract generated when a checkpoint is
saved.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

DEPLOYMENT_FILENAME = "deployment.json"
SCHEMA_VERSION = 1


def mode_requires_phase(mode: Any) -> bool:
    """Whether either side of an x2robot mode carries a phase channel."""
    if not isinstance(mode, str):
        return False
    input_part, separator, output_part = mode.partition("2")
    return bool(separator and (input_part.endswith("p") or output_part.endswith("p")))


def normalize_phase(value: Any) -> dict[str, Any] | None:
    """Normalize canonical or legacy key-state phase metadata."""
    if value is None:
        return None
    if not isinstance(value, dict):
        raise TypeError("phase must be an object")
    input_index = value.get("input_dim_index", value.get("phase_dim_index"))
    if input_index is None:
        raise ValueError("phase.input_dim_index is required")
    output_index = value.get("output_dim_index", input_index)
    try:
        input_index = int(input_index)
        output_index = int(output_index)
    except (TypeError, ValueError) as exc:
        raise ValueError("phase input/output indexes must be integers") from exc
    if input_index < 0 or output_index < 0:
        raise ValueError("phase input/output indexes must be non-negative")

    labels = value.get("labels", value.get("phase_labels", {})) or {}
    if not isinstance(labels, dict):
        raise TypeError("phase.labels must be an object")
    labels_by_prompt = value.get("labels_by_prompt", {}) or {}
    if not isinstance(labels_by_prompt, dict):
        raise TypeError("phase.labels_by_prompt must be an object")
    normalized_labels_by_prompt: dict[str, dict[str, str]] = {}
    for prompt, prompt_labels in labels_by_prompt.items():
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("phase.labels_by_prompt keys must be non-empty prompts")
        if not isinstance(prompt_labels, dict) or not prompt_labels:
            raise ValueError(
                f"phase.labels_by_prompt[{prompt!r}] must be a non-empty object"
            )
        normalized_labels_by_prompt[prompt] = {
            str(key): str(label) for key, label in prompt_labels.items()
        }
    normalized: dict[str, Any] = {
        "type": value.get("type", "autoregressive_scalar"),
        "input_dim_index": input_index,
        "output_dim_index": output_index,
        "initial_value": float(value.get("initial_value", 0.0)),
        "labels": {str(key): str(label) for key, label in labels.items()},
    }
    if normalized_labels_by_prompt:
        normalized["labels_by_prompt"] = normalized_labels_by_prompt
    base_dim = value.get("base_sm2sm_dim")
    if base_dim is not None:
        normalized["base_sm2sm_dim"] = int(base_dim)
    return normalized


def validate_manifest(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise TypeError("deployment metadata must be an object")
    if payload.get("schema_version") != SCHEMA_VERSION:
        raise ValueError(
            f"unsupported deployment metadata schema: {payload.get('schema_version')}"
        )
    model = payload.get("model") or {}
    data = payload.get("data") or {}
    if not isinstance(model, dict) or not isinstance(data, dict):
        raise TypeError("deployment model/data must be objects")

    prompts = payload.get("prompts")
    if prompts is not None:
        if not isinstance(prompts, dict) or not isinstance(prompts.get("values"), list):
            raise ValueError("deployment prompts.values must be a list")
        values = prompts["values"]
        if any(not isinstance(item, str) or not item.strip() for item in values):
            raise ValueError("deployment prompts must contain non-empty strings")
        if len(values) != len(set(values)):
            raise ValueError("deployment prompts must not contain duplicates")

    phase = normalize_phase(payload.get("phase"))
    if mode_requires_phase(data.get("mode")) and phase is None:
        raise ValueError(
            f"deployment mode {data.get('mode')!r} requires phase metadata"
        )
    if phase is not None:
        action_dim = data.get("action_dim")
        if action_dim is not None and phase["output_dim_index"] >= int(action_dim):
            raise ValueError(
                "phase.output_dim_index must be smaller than data.action_dim"
            )
        model_dim = model.get("model_action_dim")
        if model_dim is not None and phase["input_dim_index"] >= int(model_dim):
            raise ValueError(
                "phase.input_dim_index must be smaller than model.model_action_dim"
            )
        labels_by_prompt = phase.get("labels_by_prompt") or {}
        if labels_by_prompt:
            prompt_values = (prompts or {}).get("values") or []
            if not prompt_values:
                raise ValueError(
                    "phase.labels_by_prompt requires deployment prompts.values"
                )
            unknown = set(labels_by_prompt) - set(prompt_values)
            if unknown:
                raise ValueError(
                    "phase.labels_by_prompt contains unknown prompts: "
                    + ", ".join(sorted(unknown))
                )
            if not phase["labels"]:
                missing = set(prompt_values) - set(labels_by_prompt)
                if missing:
                    raise ValueError(
                        "phase.labels_by_prompt is missing prompts and no default "
                        "phase.labels exists: " + ", ".join(sorted(missing))
                    )
    return payload


def load_manifest(checkpoint_dir: str | Path) -> dict[str, Any] | None:
    path = Path(checkpoint_dir) / "metadata" / DEPLOYMENT_FILENAME
    if not path.is_file():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError) as exc:
        raise ValueError(f"cannot read deployment metadata {path}: {exc}") from exc
    return validate_manifest(payload)


def runtime_metadata(payload: dict[str, Any]) -> dict[str, Any]:
    """Flatten the portable manifest into the Policy Server API shape."""
    validate_manifest(payload)
    result: dict[str, Any] = {}
    for key, value in (payload.get("data") or {}).items():
        if value is not None:
            result[key] = value
    for key, value in (payload.get("model") or {}).items():
        if key != "family" and value is not None:
            result[key] = value
    prompts = payload.get("prompts") or {}
    if prompts.get("values"):
        result["prompts"] = list(prompts["values"])
    phase = normalize_phase(payload.get("phase"))
    if phase is not None:
        result["phase"] = phase
    return result


def summary(payload: dict[str, Any]) -> dict[str, Any]:
    """Small JSON-safe card summary for Policy Manager."""
    runtime = runtime_metadata(payload)
    phase = runtime.get("phase")
    phase_label_sets = []
    if phase is not None:
        phase_label_sets.append(phase.get("labels") or {})
        phase_label_sets.extend((phase.get("labels_by_prompt") or {}).values())
    return {
        key: runtime[key]
        for key in ("mode", "policy_hz", "action_horizon", "state_history_size", "state_future_size")
        if key in runtime
    } | {
        "family": (payload.get("model") or {}).get("family"),
        "prompt_count": len(runtime.get("prompts") or []),
        "has_phase": phase is not None,
        "phase_count": max((len(labels) for labels in phase_label_sets), default=0),
    }
