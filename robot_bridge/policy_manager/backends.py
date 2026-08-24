"""Backend descriptors — what the manager knows about each policy backend.

Per conventions §6 there is no adapter base class while openpi is the
only backend: the descriptor is plain config data (``BackendSpec``),
and the openpi-specific behaviours (deployment-unit layout, launch
overrides) are module-level functions used unconditionally.  When a
second backend (diffusion policy, ...) lands, extract the interface
from the two implementations.
"""

import logging
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from robot_bridge.policy_manager import sources as sources_mod
from robot_bridge.policy_manager.sources import TrainSource

logger = logging.getLogger(__name__)

SIDECAR_SUFFIX = ".rb_sync.json"


@dataclass
class BackendSpec:
    """Descriptor for one policy backend."""

    name: str
    config: str                     # backend yaml passed to run_policy_server.py
    ckpt_root: Path                 # local mirror root
    sources: List[TrainSource] = field(default_factory=list)
    # How this backend caps GPU memory, as an env var name.  JAX
    # preallocates 75% of the card by default, so openpi must be capped
    # (XLA_PYTHON_CLIENT_MEM_FRACTION); torch-style backends allocate on
    # demand and leave this unset — no cap, no memory field in the UI.
    gpu_memory_env: Optional[str] = None

    def source(self, alias: str) -> TrainSource:
        for s in self.sources:
            if s.alias == alias:
                return s
        raise KeyError(f"unknown train server: {alias} (backend {self.name})")


def load_backend_specs(config: dict) -> Dict[str, BackendSpec]:
    """Build backend specs from a loaded (env-applied) manager config.

    Train servers are not config — they come from the list saved under
    ckpt_root and are edited from the page (see ``sources``).
    """
    specs: Dict[str, BackendSpec] = {}
    for name, cfg in (config.get("backends") or {}).items():
        ckpt_root = cfg.get("ckpt_root")
        if not ckpt_root:
            raise ValueError(f"backend {name}: ckpt_root is required")
        ckpt_root = Path(os.path.expanduser(str(ckpt_root)))
        train_sources = sources_mod.load(ckpt_root)
        logger.info("Backend %s: %d train server(s) from %s", name,
                    len(train_sources), sources_mod.state_file(ckpt_root))
        specs[name] = BackendSpec(
            name=name,
            config=cfg["config"],
            ckpt_root=ckpt_root,
            sources=train_sources,
            gpu_memory_env=cfg.get("gpu_memory_env") or None,
        )
    return specs


# ----------------------------------------------------------------------
# openpi-specific behaviour (the only backend; see module docstring)
# ----------------------------------------------------------------------

# Deployment unit on the train server: <group>/<run>/<step> where step is
# a numeric directory.  ``_CHECKPOINT_METADATA`` is orbax's commit marker
# (present = training finished writing this step); ``metadata/`` holds the
# saved train config (absent = legacy checkpoint, needs policy_config).
REMOTE_SCAN_SCRIPT = (
    # "|| exit": a bare "&&" would only short-circuit the first find and
    # the rest would silently scan the caller's cwd
    "cd {root} || exit 9; "
    # Training groups may be symlinks into another checkpoint volume.
    # GNU find does not descend directory symlinks by default, so use -L
    # consistently for steps and their commit/metadata markers.
    "find -L . -mindepth 3 -maxdepth 3 -type d -regex '.*/[0-9]+' -printf '%P\\t%T@\\n'; "
    "echo ---; "
    "find -L . -mindepth 4 -maxdepth 4 -name _CHECKPOINT_METADATA -printf '%P\\n'; "
    "echo ---; "
    "find -L . -mindepth 4 -maxdepth 4 -type d -name metadata -printf '%P\\n'"
)


def is_legacy_step_dir(step_dir: Path) -> bool:
    """A local step without saved train config needs policy_config."""
    return not (step_dir / "metadata").is_dir()


def launch_overrides(step_dir: Path, policy_config: Optional[str]) -> List[str]:
    """--overrides entries for run_policy_server.py."""
    overrides = [f"params.policy_dir={step_dir}"]
    if policy_config:
        overrides.append(f"params.policy_config={policy_config}")
    return overrides
