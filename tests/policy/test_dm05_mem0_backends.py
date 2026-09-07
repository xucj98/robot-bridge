import json
import sys
from contextlib import nullcontext
from pathlib import Path

import numpy as np

from robot_bridge.policy.backends.dm05 import DM05Backend
from robot_bridge.policy.backends.mem0 import Mem0Backend


class _Response:
    def __init__(self, payload):
        self.payload = payload

    def read(self):
        return json.dumps(self.payload).encode()


def test_dm05_uses_external_http_contract_without_opendm_import(monkeypatch):
    requests = []

    def urlopen(request, timeout):
        requests.append((request.full_url, request.get_method(), request.data, timeout))
        if request.get_method() == "GET":
            payload = {
                "checkpoint": "checkpoint",
                "metadata": {"files": {"lineage.json": "e30="}},
                "policy": {
                    "action": {"dim": 14, "horizon": 3},
                    "images": {"prompts": ["Head", "Left wrist", "Right wrist"]},
                    "state": {"default_robot_type": "rmbench"},
                    "history": {"enabled": True, "max_frames": 2},
                },
            }
        else:
            payload = {"actions": np.arange(42, dtype=np.float32).reshape(3, 14).tolist()}
        return nullcontext(_Response(payload))

    monkeypatch.setattr("robot_bridge.policy.backends.dm05.urlopen", urlopen)
    backend = DM05Backend({"action_horizon": None})
    result = backend.infer(
        {
            "state": np.zeros(14, dtype=np.float32),
            "images": {name: np.full((2, 2, 3), index, np.uint8) for index, name in enumerate(backend._CAMERAS)},
            "history_images": ["old"],
            "prompt": "task",
        }
    )
    assert result["actions"].shape == (3, 14)
    assert requests[0][:2] == ("http://127.0.0.1:7891/v1/info", "GET")
    payload = json.loads(requests[1][2])["observation"]
    assert requests[1][:2] == ("http://127.0.0.1:7891/v1/infer", "POST")
    assert payload["history_images"] == ["old"] and payload["state"] == [0.0] * 14
    assert list(payload["images"]) == ["1", "2", "3"]
    assert "opendm" not in sys.modules
    assert backend.get_metadata()["service_info"]["metadata"]["files"] == {"lineage.json": "e30="}
    assert len(requests) == 2  # metadata reuses the startup handshake


def _fake_mem0_worker(root: Path) -> None:
    package = root / "policy" / "Mem-0"
    package.mkdir(parents=True)
    (package / "__init__.py").write_text("")
    (package / "bridge_worker.py").write_text(
        """import base64, json, sys
import numpy as np

def array(value):
    return np.frombuffer(base64.b64decode(value['data']), np.dtype(value['dtype'])).reshape(value['shape'])
def wire(value):
    return {'__ndarray__': True, 'data': base64.b64encode(value.tobytes()).decode(), 'dtype': value.dtype.str, 'shape': list(value.shape)}
for line in sys.stdin:
    request = json.loads(line); command = request['cmd']
    if command == 'init': result = {'metadata': {'runtime': {'python_executable': sys.executable}}}
    elif command == 'update':
        state, image = array(request['state']), array(request['image'])
        assert state.dtype == np.float32 and state.shape == (14,) and image.dtype == np.uint8 and image[0, 0, 0] == 7
        result = {'updated': True}
    elif command == 'predict': result = {'actions': wire(np.full((2, 14), request['advance_steps'], np.float32))}
    elif command == 'reset': result = {'reset': True}
    elif command == 'close': result = {'closed': True}
    else: raise AssertionError(request)
    print(json.dumps({'ok': True, 'result': result}), flush=True)
    if command == 'close': break
"""
    )


def test_mem0_uses_configured_isolated_python_and_lossless_worker_wire(tmp_path):
    _fake_mem0_worker(tmp_path)
    backend = Mem0Backend(
        {
            "policy_root": str(tmp_path / "policy" / "Mem-0"),
            "policy_python": sys.executable,
            "deployment_config": "unused.yaml",
            "environment_action_dim": 14,
        }
    )
    try:
        assert backend.get_metadata()["runtime"]["python_executable"] == sys.executable
        assert backend.infer(
            {"mode": "update", "state": np.zeros(14, np.float32), "image": np.full((2, 2, 3), 7, np.uint8)}
        ) == {"updated": True}
        assert np.all(backend.infer({"mode": "predict", "advance_steps": 2})["actions"] == 2)
        backend.reset()
    finally:
        backend.close()
