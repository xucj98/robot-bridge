"""DM05 proxy for an OpenDM service in its own model environment."""

from __future__ import annotations

import base64
import io
import json
from collections.abc import Mapping
from typing import Any
from urllib.request import Request, urlopen

import numpy as np
from PIL import Image

from robot_bridge.policy.backends.base import PolicyBackend


def _encode_image(image: Any) -> str:
    """Match OpenDM's lightweight client encoding without importing its package."""
    if isinstance(image, str):
        return image
    if isinstance(image, (bytes, bytearray, memoryview)):
        return base64.b64encode(bytes(image)).decode("ascii")
    stream = io.BytesIO()
    source = image if isinstance(image, Image.Image) else Image.fromarray(np.asarray(image))
    source.convert("RGB").save(stream, format="JPEG", quality=95)
    return base64.b64encode(stream.getvalue()).decode("ascii")


def _request(base_url: str, timeout: float, method: str, endpoint: str, payload: dict | None = None) -> dict:
    base_url = base_url.rstrip("/")
    url = (
        base_url.rsplit("/", 1)[0] + "/" + endpoint
        if base_url.endswith(("/v1/infer", "/v1/info"))
        else base_url + "/v1/" + endpoint
    )
    body = None if payload is None else json.dumps(payload).encode("utf-8")
    request = Request(url, data=body, method=method, headers={"Content-Type": "application/json"} if body else {})
    with urlopen(request, timeout=timeout) as response:
        result = json.loads(response.read().decode("utf-8"))
    if not isinstance(result, dict):
        raise TypeError(f"OpenDM {method} returned non-object JSON")
    return result


class DM05Backend(PolicyBackend):
    """Translate bridge observations without loading OpenDM into bridge Python."""

    _CAMERAS = ("head_camera", "left_camera", "right_camera")
    _PROMPTS = ("Head", "Left wrist", "Right wrist")

    def __init__(self, config: dict[str, Any]):
        self._camera_keys = tuple(str(value) for value in config.get("camera_keys", self._CAMERAS))
        self._camera_prompts = tuple(str(value) for value in config.get("camera_prompts", self._PROMPTS))
        if len(self._camera_keys) != 3 or len(self._camera_prompts) != 3:
            raise ValueError("DM05 requires exactly three cameras and camera prompts")
        self._base_url = str(config.get("base_url", "http://127.0.0.1:7891/v1/infer"))
        self._timeout = float(config.get("request_timeout", 120.0))
        self._service_info = self._load_service_contract()
        contract_horizon = int(self._service_info["policy"]["action"]["horizon"])
        configured_horizon = config.get("action_horizon")
        self._action_horizon = contract_horizon if configured_horizon is None else int(configured_horizon)
        if not 0 < self._action_horizon <= contract_horizon:
            raise ValueError(f"DM05 action_horizon must be in [1, {contract_horizon}]")

    def _load_service_contract(self) -> dict[str, Any]:
        info = _request(self._base_url, self._timeout, "GET", "info")
        policy = info.get("policy")
        if not isinstance(policy, Mapping):
            raise TypeError("OpenDM info response has no policy contract")
        action, images, state, history = (policy.get(key) for key in ("action", "images", "state", "history"))
        if not all(isinstance(value, Mapping) for value in (action, images, state, history)):
            raise ValueError("OpenDM policy contract is incomplete")
        if int(action.get("dim", -1)) != 14 or int(action.get("horizon", 0)) <= 0:
            raise ValueError("DM05 policy contract must expose 14-D actions and a positive horizon")
        if tuple(images.get("prompts") or ()) != self._camera_prompts:
            raise ValueError(f"DM05 cameras differ from {self._camera_prompts}: {images.get('prompts')}")
        if not state.get("default_robot_type") or int(history.get("max_frames", -1)) < 0:
            raise ValueError("OpenDM policy state/history contract is invalid")
        return dict(info)

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        state = np.asarray(obs["state"], dtype=np.float32).reshape(-1)
        if state.shape != (14,):
            raise ValueError(f"DM05 expects state float32[14], got {state.shape}")
        source_images = obs.get("images")
        if not isinstance(source_images, Mapping):
            raise TypeError("DM05 observation.images must be a mapping")
        try:
            images = {
                str(index): _encode_image(source_images[name]) for index, name in enumerate(self._camera_keys, start=1)
            }
        except KeyError as error:
            raise ValueError(f"DM05 observation misses camera {error.args[0]!r}") from error
        policy = self._service_info["policy"]
        history_images = list(obs.get("history_images") or [])
        history = policy["history"]
        if history_images and not history["enabled"]:
            raise ValueError("history supplied to a no-history DM05 service")
        if len(history_images) > int(history["max_frames"]):
            raise ValueError("history images exceed the OpenDM service limit")
        result = _request(
            self._base_url,
            self._timeout,
            "POST",
            "infer",
            {
                "observation": {
                    "prompt": str(obs.get("prompt", "")),
                    "robot_type": str(policy["state"]["default_robot_type"]),
                    "state": state.tolist(),
                    "images": images,
                    "history_images": history_images,
                }
            },
        )
        actions = np.asarray(result.get("actions"), dtype=np.float32)
        if actions.ndim != 2 or not len(actions) or actions.shape[1] != 14:
            raise ValueError(f"DM05 expected actions (N, 14), got {actions.shape}")
        return {"actions": actions[: self._action_horizon], "history_image": images["1"]}

    def get_metadata(self) -> dict[str, Any]:
        policy = self._service_info["policy"]
        history = policy["history"]
        return {
            "model_family": "dm05",
            "policy_dir": self._service_info.get("checkpoint"),
            "action_horizon": self._action_horizon,
            "action_dim": 14,
            "state_dim": 14,
            "camera_keys": list(self._camera_keys),
            "camera_prompts": list(self._camera_prompts),
            "history": {"enabled": bool(history["enabled"]), "max_frames": int(history["max_frames"])},
            "robot_type": policy["state"]["default_robot_type"],
            "runtime": {"kind": "external_opendm_http"},
            "service_info": self._service_info,
            "metadata_source": self._base_url + " (startup /v1/info)",
        }
