"""Small result-directory helpers for the bridge benchmark runner."""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any


class ArtifactError(RuntimeError):
    """A benchmark result directory cannot be safely written."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    """Turn diagnostics values into JSON-compatible audit records."""

    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes, bytearray)):
        try:
            return json_safe(value.tolist())
        except TypeError:
            pass
    if hasattr(value, "item") and not isinstance(value, (str, bytes, bytearray)):
        try:
            return json_safe(value.item())
        except (TypeError, ValueError):
            pass
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, bytes):
        return {"encoding": "bytes", "sha256": hashlib.sha256(value).hexdigest(), "size": len(value)}
    return value


def create_run_dir(output_root: Path, batch_id: str, run_id: str) -> Path:
    def component(value: str, name: str) -> str:
        value = str(value).strip().replace("/", "_").replace("\\", "_")
        if not value or value in {".", ".."} or "\x00" in value:
            raise ArtifactError(f"invalid {name}: {value!r}")
        return value

    path = Path(output_root) / component(batch_id, "batch_id") / component(run_id, "run_id")
    if path.exists() and (not path.is_dir() or any(path.iterdir())):
        raise ArtifactError(f"benchmark run directory is not empty: {path}")
    path.mkdir(parents=True, exist_ok=True)
    return path


_SKIP_SUFFIXES = {".py", ".pyc", ".pyo", ".so", ".pyd", ".whl", ".egg", ".ipynb", ".sh"}
_SKIP_PARTS = {".git", "__pycache__", "code", "src"}


def copy_metadata(
    destination: Path,
    sources: list[tuple[str, str, tuple[str, ...]]],
    resolve: Callable[[str], Path | None],
) -> dict[str, Any]:
    """Copy audit inputs while excluding code snapshots."""

    destination.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"schema_version": 1, "sources": []}
    for label, target_name, candidates in sources:
        choice = next(
            ((name, path) for name in candidates if (path := resolve(name)) is not None and path.exists()),
            None,
        )
        if choice is None:
            raise ArtifactError(f"metadata source is unavailable: {label}")
        selected_name, selected = choice
        copied, skipped = [], []
        files = (selected,) if selected.is_file() else sorted(selected.rglob("*"))
        for source in files:
            if not source.is_file() or source.is_symlink():
                continue
            relative = Path(source.name) if selected.is_file() else source.relative_to(selected)
            if relative.suffix.lower() in _SKIP_SUFFIXES or any(part in _SKIP_PARTS for part in relative.parts):
                skipped.append(relative.as_posix())
                continue
            target = destination / target_name / relative
            if target.exists():
                raise ArtifactError(f"metadata target collision: {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
            copied.append(target.relative_to(destination).as_posix())
        report["sources"].append(
            {
                "label": label,
                "selected": selected_name,
                "target": target_name or ".",
                "files": copied,
                "file_sha256": {name: sha256_file(destination / name) for name in copied},
                "skipped": skipped,
            }
        )
    (destination / "inheritance.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report
