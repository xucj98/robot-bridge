"""Local model store — the checkpoint mirror under a backend's ckpt_root.

Layout: ``<ckpt_root>/<host>/<group>/<run>/<step>/`` mirroring the train
server, with a sidecar ``<step>.rb_sync.json`` written only after a sync
completed.  No sidecar = incomplete (mid-sync, interrupted, or hand
copied): shown grey in the UI, resumable, not deployable.  Legacy flat
directories (tar-extracted runs at other depths) are ignored by the
depth-based scan and stay usable via RB_OPENPI_POLICY_DIR.
"""

import json
import os
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from robot_bridge.policy.deployment_metadata import load_manifest, summary
from robot_bridge.policy_manager.backends import (
    SIDECAR_SUFFIX,
    BackendSpec,
    is_legacy_step_dir,
)


@dataclass
class LocalModel:
    host: str
    group: str
    run: str
    step: str
    size: Optional[int]         # bytes recorded at sync time; None if incomplete
    synced_at: Optional[float]
    complete: bool
    legacy: bool
    deployment: Optional[Dict[str, Any]] = None
    metadata_error: Optional[str] = None

    @property
    def path(self) -> str:
        return f"{self.group}/{self.run}/{self.step}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "host": self.host, "group": self.group, "run": self.run,
            "step": self.step, "path": self.path, "size": self.size,
            "synced_at": self.synced_at, "complete": self.complete,
            "legacy": self.legacy,
            "deployment": self.deployment,
            "metadata_error": self.metadata_error,
        }


class LocalStore:
    """Scan / annotate / delete models under one backend's ckpt_root."""

    def __init__(self, spec: BackendSpec):
        self._spec = spec

    # ------------------------------------------------------------------
    # Paths
    # ------------------------------------------------------------------
    def step_dir(self, host: str, path: str) -> Path:
        """Resolve ``<host>/<group>/<run>/<step>`` under ckpt_root, safely.

        Rejects anything that is not exactly 3 path components below the
        host directory or escapes the root — delete and deploy both
        resolve through here, so path traversal fails loudly.
        """
        parts = Path(path).parts
        if len(parts) != 3 or any(p in ("..", "", ".") for p in (host, *parts)):
            raise ValueError(f"invalid model path: {host}/{path}")
        d = self._spec.ckpt_root / host / path
        if not str(d.resolve()).startswith(str(self._spec.ckpt_root.resolve()) + os.sep):
            raise ValueError(f"model path escapes ckpt_root: {host}/{path}")
        return d

    def sidecar(self, step_dir: Path) -> Path:
        return step_dir.parent / (step_dir.name + SIDECAR_SUFFIX)

    # ------------------------------------------------------------------
    # Sidecar
    # ------------------------------------------------------------------
    def write_sidecar(self, step_dir: Path, source: str, nbytes: Optional[int]):
        payload = {"completed_at": time.time(), "source": source, "bytes": nbytes}
        tmp = self.sidecar(step_dir).with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(self.sidecar(step_dir))

    def read_sidecar(self, step_dir: Path) -> Optional[Dict[str, Any]]:
        try:
            return json.loads(self.sidecar(step_dir).read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (json.JSONDecodeError, OSError):
            return None  # corrupt sidecar = incomplete, resync to fix

    def inspect_deployment(self, step_dir: Path) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
        """Return the lightweight card summary and any contract error."""
        try:
            manifest = load_manifest(step_dir)
            return (summary(manifest), None) if manifest is not None else (None, None)
        except (TypeError, ValueError) as exc:
            return None, str(exc)

    # ------------------------------------------------------------------
    # Scan / delete / disk
    # ------------------------------------------------------------------
    def scan(self) -> List[LocalModel]:
        """All managed models: exactly host/group/run/<numeric step> deep."""
        root = self._spec.ckpt_root
        models: List[LocalModel] = []
        if not root.is_dir():
            return models
        for host_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for step_dir in sorted(host_dir.glob("*/*/*")):
                if not (step_dir.is_dir() and step_dir.name.isdigit()):
                    continue
                meta = self.read_sidecar(step_dir)
                deployment, metadata_error = self.inspect_deployment(step_dir)
                group, run = step_dir.parts[-3], step_dir.parts[-2]
                models.append(LocalModel(
                    host=host_dir.name, group=group, run=run, step=step_dir.name,
                    size=meta.get("bytes") if meta else None,
                    synced_at=meta.get("completed_at") if meta else None,
                    complete=meta is not None,
                    legacy=is_legacy_step_dir(step_dir),
                    deployment=deployment,
                    metadata_error=metadata_error,
                ))
        return models

    def delete(self, host: str, path: str):
        step_dir = self.step_dir(host, path)
        if not step_dir.is_dir():
            raise FileNotFoundError(f"no such local model: {host}/{path}")
        shutil.rmtree(step_dir)
        self.sidecar(step_dir).unlink(missing_ok=True)

    def disk_free(self) -> Dict[str, int]:
        """Free/total bytes of the filesystem holding ckpt_root."""
        probe = self._spec.ckpt_root
        while not probe.exists():
            probe = probe.parent
        st = os.statvfs(probe)
        return {"free": st.f_bavail * st.f_frsize, "total": st.f_blocks * st.f_frsize}
