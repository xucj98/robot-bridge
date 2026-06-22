"""Config loading utilities.

Loads a YAML config file and applies CLI overrides.

Config file format::

    backend: openpi       # or "controller", "scheduler"
    params:
      key1: value1
      key2: value2

CLI override syntax::

    --params.key1=value1 --params.key2=value2

Nested keys use dot notation.
"""

import yaml


def load_config(path: str) -> dict:
    """Load a YAML config file."""
    with open(path) as f:
        return yaml.safe_load(f)


def apply_overrides(config: dict, overrides: list[str]) -> dict:
    """Apply CLI overrides to a config dict.

    Args:
        config: Config dict loaded from YAML.
        overrides: List of "key=value" strings (e.g. ["params.policy_dir=/foo"]).

    Returns:
        Updated config dict (modified in place).
    """
    for override in overrides:
        # Strip leading -- or ---
        override = override.lstrip("-")
        if "=" not in override:
            raise ValueError(f"Invalid override (expected key=value): {override}")
        key, value = override.split("=", 1)
        keys = key.split(".")
        d = config
        for k in keys[:-1]:
            if k not in d:
                d[k] = {}
            d = d[k]
        d[keys[-1]] = _parse_value(value)
    return config


def _parse_value(value: str):
    """Parse a string value into the appropriate Python type."""
    if value.lower() in ("true", "yes"):
        return True
    if value.lower() in ("false", "no"):
        return False
    if value.lower() in ("null", "none", ""):
        return None
    try:
        return int(value)
    except ValueError:
        pass
    try:
        return float(value)
    except ValueError:
        pass
    return value
