"""Train server scanning — one ssh call per scan, results cached upstream.

The scan deliberately does NOT ``du`` (per-directory traversal on shared
storage is too slow): the remote listing carries no sizes; a single
step's size is fetched on demand at sync submission (``du_step``).

``TrainSource.ssh_host is None`` (a plain local path, used by tests)
runs the same scripts through ``bash -c`` instead of ssh.
"""

import logging
import subprocess
from dataclasses import dataclass
from typing import Any, Dict, List

from robot_bridge.policy_manager.backends import REMOTE_SCAN_SCRIPT
from robot_bridge.policy_manager.sources import TrainSource

logger = logging.getLogger(__name__)

_SSH_OPTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=10"]


@dataclass
class RemoteModel:
    group: str
    run: str
    step: str
    mtime: float
    committed: bool     # orbax finished writing (safe to sync)
    legacy: bool        # no metadata/ dir (needs policy_config to deploy)

    @property
    def path(self) -> str:
        return f"{self.group}/{self.run}/{self.step}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group": self.group, "run": self.run, "step": self.step,
            "path": self.path, "mtime": self.mtime,
            "committed": self.committed, "legacy": self.legacy,
        }


def _run_on(source: TrainSource, script: str, timeout: float) -> str:
    if source.ssh_host is None:
        argv = ["bash", "-c", script]
    else:
        argv = ["ssh", *_SSH_OPTS, source.ssh_host, script]
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        detail = (proc.stderr or proc.stdout).strip().splitlines()
        raise RuntimeError(
            f"{source.alias}: command failed (rc={proc.returncode}): "
            f"{detail[-1] if detail else 'no output'}"
        )
    return proc.stdout


def scan(source: TrainSource, timeout: float = 60.0) -> List[RemoteModel]:
    """List deployment units on one train server (no sizes, see module doc)."""
    out = _run_on(source, REMOTE_SCAN_SCRIPT.format(root=source.root), timeout)
    return parse_scan_output(out)


def parse_scan_output(out: str) -> List[RemoteModel]:
    sections: List[List[str]] = [[]]
    for line in out.splitlines():
        if line.strip() == "---":
            sections.append([])
        elif line.strip():
            sections[-1].append(line.rstrip())
    steps, committed_markers, metadata_dirs = (sections + [[], [], []])[:3]

    committed = {m.rsplit("/", 1)[0] for m in committed_markers}
    with_metadata = {m.rsplit("/", 1)[0] for m in metadata_dirs}

    models = []
    for line in steps:
        try:
            rel, mtime = line.split("\t")
            group, run, step = rel.split("/")
        except ValueError:
            logger.warning("Unparseable scan line skipped: %r", line)
            continue
        models.append(RemoteModel(
            group=group, run=run, step=step, mtime=float(mtime),
            committed=rel in committed, legacy=rel not in with_metadata,
        ))
    return models


def du_step(source: TrainSource, path: str, timeout: float = 120.0) -> int:
    """Size in bytes of one remote step directory (single du, seconds)."""
    out = _run_on(source, f"du -s --block-size=1 {source.root}/{path}", timeout)
    return int(out.split()[0])
