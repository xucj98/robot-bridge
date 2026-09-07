"""Check the isolated robot-bridge worktree environment without a GPU."""

import json
from pathlib import Path

import cv2
import lz4.frame
import mcap
import msgpack
import numpy as np
import scipy
import websockets
import yaml
import zstandard

import robot_bridge
from robot_bridge.config import apply_overrides
from robot_bridge.transport.codec import packb, unpackb


ROOT = Path(__file__).resolve().parents[1]
source = Path(robot_bridge.__file__).resolve()
if ROOT not in source.parents:
    raise RuntimeError(f"robot_bridge resolved outside this worktree: {source}")

round_trip = unpackb(packb({"state": np.arange(6, dtype=np.float32)}))
state = round_trip["state"]
if not np.array_equal(state, np.arange(6, dtype=np.float32)):
    raise RuntimeError("transport codec ndarray round-trip failed")

config = apply_overrides({"params": {"value": 1}}, ["params.value=2"])
if config["params"]["value"] != 2:
    raise RuntimeError("config override smoke failed")

print(
    json.dumps(
        {
            "cv2": cv2.__version__,
            "lz4": lz4.__version__,
            "mcap": str(Path(mcap.__file__).resolve()),
            "msgpack": msgpack.__version__,
            "robot_bridge": str(source),
            "scipy": scipy.__version__,
            "websockets": websockets.__version__,
            "yaml": yaml.__version__,
            "zstandard": zstandard.__version__,
        },
        sort_keys=True,
    )
)
