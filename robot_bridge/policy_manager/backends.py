"""Backend descriptors — what the manager knows about each policy backend.

Per conventions §6 there is no adapter base class while openpi is the
only backend: the descriptor is plain config data (``BackendSpec``),
and the openpi-specific behaviours (deployment-unit layout, launch
overrides) are module-level functions used unconditionally.  When a
second backend (diffusion policy, ...) lands, extract the interface
from the two implementations.
"""

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

SIDECAR_SUFFIX = ".rb_sync.json"


@dataclass
class TrainSource:
    """One training server entry from ``train_urls``.

    ``alias`` doubles as the ``<host>`` directory name in the local
    mirror.  ``ssh_host is None`` means the root is a local path
    (used by tests; rsync/find/du then run without ssh).
    """

    alias: str
    ssh_host: Optional[str]
    root: str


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


def parse_train_url(url: str) -> TrainSource:
    """Parse a ``host:path`` train URL (plain local path for tests)."""
    url = str(url)
    if url.startswith(("/", ".", "~")) or ":" not in url:
        return TrainSource(alias="local", ssh_host=None, root=os.path.expanduser(url))
    host, path = url.split(":", 1)
    return TrainSource(alias=host, ssh_host=host, root=path)


def load_backend_specs(config: dict) -> Dict[str, BackendSpec]:
    """Build backend specs from a loaded (env-applied) manager config."""
    specs: Dict[str, BackendSpec] = {}
    for name, cfg in (config.get("backends") or {}).items():
        ckpt_root = cfg.get("ckpt_root")
        if not ckpt_root:
            raise ValueError(f"backend {name}: ckpt_root is required")
        specs[name] = BackendSpec(
            name=name,
            config=cfg["config"],
            ckpt_root=Path(os.path.expanduser(str(ckpt_root))),
            sources=[parse_train_url(u) for u in (cfg.get("train_urls") or [])],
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
    "find . -mindepth 3 -maxdepth 3 -type d -regex '.*/[0-9]+' -printf '%P\\t%T@\\n'; "
    "echo ---; "
    "find . -mindepth 4 -maxdepth 4 -name _CHECKPOINT_METADATA -printf '%P\\n'; "
    "echo ---; "
    "find . -mindepth 4 -maxdepth 4 -type d -name metadata -printf '%P\\n'"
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
