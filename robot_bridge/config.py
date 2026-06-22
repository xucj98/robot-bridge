"""Config loading utilities.

Loads a YAML config file and applies CLI overrides.

Config file format::

    backend: openpi       # or "controller", "scheduler"
    params:
      key1: value1
      key2: value2

CLI override syntax::

    --overrides params.key1=value1 params.key2=value2

Values are parsed as YAML, so dicts, lists, ints, floats, bools, null
all work naturally::

    --overrides params.debug_iterations=3 params.tags="[a, b]"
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
        overrides: List of "key=value" strings (e.g. ["params.debug_iterations=3"]).

    Returns:
        Updated config dict (modified in place).
    """
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Invalid override (expected key=value): {override}")
        key, value = override.split("=", 1)
        value = yaml.safe_load(value)
        keys = key.split(".")
        d = config
        for k in keys[:-1]:
            if k not in d:
                d[k] = {}
            d = d[k]
        d[keys[-1]] = value
    return config
