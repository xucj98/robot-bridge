"""Config loading utilities.

Loads a YAML config file and applies env + CLI overrides.

Config file format::

    backend: openpi       # or "controller", "scheduler"
    params:
      key1: value1
      key2: value2

Override precedence (low → high)::

    code default < config yaml < env var < CLI --overrides

Env var overrides are passed as a ``{config_key: env_name}`` mapping
and only applied if the env var is set.  CLI overrides use the
``key=value`` syntax with YAML-parsed values::

    --overrides params.debug_iterations=3 params.tags="[a, b]"
"""

# The x1 robot server runs on the Python 3.8 pinned by ROS Noetic
# inside the robot's container; keep this module's signatures
# import-safe there.
from __future__ import annotations

import os

import yaml


def load_config(path: str) -> dict:
    """Load a YAML config file."""
    with open(path) as f:
        return yaml.safe_load(f)


def _set_nested(config: dict, dotted_key: str, value):
    """Set a nested value using dot notation (e.g. params.sdk_url)."""
    keys = dotted_key.split(".")
    d = config
    for k in keys[:-1]:
        if k not in d:
            d[k] = {}
        d = d[k]
    d[keys[-1]] = value


def apply_overrides(
    config: dict,
    overrides: list[str] = None,
    env_map: dict[str, str] = None,
) -> dict:
    """Apply env + CLI overrides to a config dict.

    Args:
        config: Config dict loaded from YAML.
        env_map: Mapping of config key → env var name
            (e.g. {"params.sdk_url": "RB_X1PRO_SDK_URL"}).
            Only applied if the env var is set.
        overrides: List of "key=value" strings (CLI).

    Returns:
        Updated config dict (modified in place).
    """
    # 1. Env vars (skip if not set)
    if env_map:
        for config_key, env_name in env_map.items():
            env_value = os.environ.get(env_name)
            if env_value is not None:
                _set_nested(config, config_key, yaml.safe_load(env_value))

    # 2. CLI overrides (highest priority)
    if overrides:
        for override in overrides:
            if "=" not in override:
                raise ValueError(f"Invalid override (expected key=value): {override}")
            key, value = override.split("=", 1)
            _set_nested(config, key, yaml.safe_load(value))

    return config
