"""Base class for policy backends.

A backend wraps a specific policy framework (openpi, other models)
and exposes a simple ``infer(obs) -> dict`` method.  The server
(``robot_bridge.policy.server``) is generic and works with any backend.

Example (openpi Pi0)::

    Input::

        {
            "images": {
                "left_wrist_view":  np.ndarray,  # (H, W, 3) uint8, RGB
                "face_view":        np.ndarray,  # (H, W, 3) uint8, RGB
                "right_wrist_view": np.ndarray,  # (H, W, 3) uint8, RGB
            },
            "prompt": str,
            "state": np.ndarray,  # (seq_len, state_dim) or (state_dim,)
        }

    Output::

        {
            "actions": np.ndarray,  # (action_horizon, action_dim)
        }
"""



from typing import Any, Dict


class PolicyBackend:
    """Interface that all policy backends must implement."""

    def infer(self, obs: Dict[str, Any]) -> Dict[str, Any]:
        raise NotImplementedError
