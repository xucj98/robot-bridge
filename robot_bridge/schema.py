"""Schema utilities for mock backends and controllers.

A schema is a dict that describes the expected format of a value::

    __type__: np.ndarray   # or str, int, float, bool
    shape: [H, W, 3]       # only for np.ndarray, null for flexible dims
    dtype: uint8           # only for np.ndarray
"""

from typing import Any, Dict

import numpy as np


def check_schema(value: Any, schema: Dict[str, Any], name: str = ""):
    """Validate a value against a schema.  Raises ValueError on mismatch."""
    expected_type = schema.get("__type__", "np.ndarray")

    if expected_type == "np.ndarray":
        if not isinstance(value, np.ndarray):
            raise ValueError(f"{name}: expected np.ndarray, got {type(value).__name__}")
        if "shape" in schema:
            expected = schema["shape"]
            if len(expected) != len(value.shape):
                raise ValueError(f"{name}: expected {len(expected)} dims, got {len(value.shape)}")
            for i, (e, a) in enumerate(zip(expected, value.shape)):
                if e is not None and e != a:
                    raise ValueError(f"{name}: dim {i} expected {e}, got {a}")
        if "dtype" in schema and value.dtype != np.dtype(schema["dtype"]):
            raise ValueError(f"{name}: expected dtype {schema['dtype']}, got {value.dtype}")
    elif expected_type == "str":
        if not isinstance(value, str):
            raise ValueError(f"{name}: expected str, got {type(value).__name__}")
    elif expected_type == "int":
        if not isinstance(value, int):
            raise ValueError(f"{name}: expected int, got {type(value).__name__}")
    elif expected_type == "float":
        if not isinstance(value, (int, float)):
            raise ValueError(f"{name}: expected float, got {type(value).__name__}")
    elif expected_type == "bool":
        if not isinstance(value, bool):
            raise ValueError(f"{name}: expected bool, got {type(value).__name__}")
    else:
        raise ValueError(f"{name}: unknown schema __type__: {expected_type!r}")


def check_dict(data: Dict[str, Any], schema: Dict[str, Any], name: str = ""):
    """Validate a dict against a schema dict.

    Schema values can be either a schema (has '__type__' key) or a nested dict
    of schemas (e.g. images: {face_view: {...}, ...}).
    """
    for key, sub_schema in schema.items():
        if key not in data:
            raise ValueError(f"{name}: missing key '{key}'")
        value = data[key]
        if isinstance(sub_schema, dict) and "__type__" not in sub_schema:
            # Nested dict
            check_dict(value, sub_schema, f"{name}.{key}")
        else:
            check_schema(value, sub_schema, f"{name}.{key}" if name else key)


def generate_from_schema(schema: Dict[str, Any]) -> Any:
    """Generate a zero/empty value matching the schema."""
    expected_type = schema.get("__type__", "np.ndarray")

    if expected_type == "np.ndarray":
        shape = tuple(s if s is not None else 1 for s in schema.get("shape", [1]))
        return np.zeros(shape, dtype=np.dtype(schema.get("dtype", "float32")))
    if expected_type == "str":
        return ""
    if expected_type == "int":
        return 0
    if expected_type == "float":
        return 0.0
    if expected_type == "bool":
        return False
    raise ValueError(f"unknown schema __type__: {expected_type!r}")


def generate_dict(schema: Dict[str, Any]) -> Dict[str, Any]:
    """Generate a dict of zero/empty values matching a schema dict."""
    result = {}
    for key, sub_schema in schema.items():
        if isinstance(sub_schema, dict) and "__type__" not in sub_schema:
            result[key] = generate_dict(sub_schema)
        else:
            result[key] = generate_from_schema(sub_schema)
    return result
