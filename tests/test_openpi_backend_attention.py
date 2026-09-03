import numpy as np

from robot_bridge.policy.backends.openpi import OpenPiBackend


class _FakePolicy:
    def __init__(self, result):
        self.result = result
        self.observations = []

    def infer(self, obs):
        self.observations.append(obs)
        return self.result


def _backend(result, *, enabled=True):
    backend = OpenPiBackend.__new__(OpenPiBackend)
    backend._policy = _FakePolicy(result)
    backend._attention_config = {"enabled": enabled, "layer": 12, "head": 3}
    backend._attention_missing_logged = False
    return backend


def test_attention_config_is_injected_and_results_are_forwarded():
    backend = _backend({
        "actions": np.zeros((20, 28), dtype=np.float64),
        "action_attention_heatmaps": {
            "base_0_rgb": np.ones((16, 16), dtype=np.float64),
        },
        "action_attention_metadata": {"layer": 12, "head": 3},
    })

    result = backend.infer({"state": np.zeros(28)})

    assert backend._policy.observations[0]["_attention_config"] == {
        "enabled": True, "layer": 12, "head": 3,
    }
    assert result["actions"].dtype == np.float32
    assert result["action_attention_heatmaps"]["base_0_rgb"].dtype == np.float32
    assert result["action_attention_metadata"] == {"layer": 12, "head": 3}


def test_disabled_attention_does_not_change_observation():
    backend = _backend({"actions": np.zeros((20, 28))}, enabled=False)
    obs = {"state": np.zeros(28)}

    backend.infer(obs)

    assert "_attention_config" not in obs
    assert "_attention_config" not in backend._policy.observations[0]
