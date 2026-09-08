"""Startup-only input-audit checks shared by benchmark component owners."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path



class ArtifactError(RuntimeError):
    """A benchmark input or recorder cannot be safely used."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()



def verify_checkpoint_files(root: Path, rows: list[dict], expected_digest: str, *, method: str) -> dict:
    """Verify actual files once; callers retain this result for the entire run.

    ``rows`` must come from input-audit evidence, with its original scope/order.
    This function does not infer scope, trust declared hashes, or cache by pathname.
    """
    root = root.resolve(strict=True)
    if not rows or len({row["path"] for row in rows}) != len(rows):
        raise ArtifactError("checkpoint evidence is empty or has duplicate paths")
    actual = []
    for row in rows:
        relative = Path(row["path"])
        if relative.is_absolute() or ".." in relative.parts:
            raise ArtifactError("unsafe checkpoint evidence path")
        path = (root / relative).resolve(strict=True)
        if not path.is_relative_to(root):
            raise ArtifactError("checkpoint evidence escapes actual checkpoint")
        before = path.stat()
        digest = sha256_file(path)
        after = path.stat()
        if (before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino):
            raise ArtifactError(f"checkpoint changed while hashing: {relative}")
        if digest != row["sha256"] or ("size" in row and before.st_size != row["size"]):
            raise ArtifactError(f"actual checkpoint differs from audit: {relative}")
        actual.append({"path": row["path"], "size": before.st_size, "sha256": digest})
    if method == "json_rows":
        payload = json.dumps(sorted(actual, key=lambda row: row["path"]), sort_keys=True, separators=(",", ":"))
    elif method == "sha256sum_lines":
        payload = "".join(f"{row['sha256']}  ./{row['path'].removeprefix('./')}\n" for row in actual)
    else:
        raise ArtifactError(f"unsupported audit hash method: {method}")
    digest = hashlib.sha256(payload.encode()).hexdigest()
    if digest != expected_digest:
        raise ArtifactError("checkpoint scope digest differs from audit")
    return {"actual_path": str(root), "digest": digest, "method": method, "files": actual,
            "verified_bytes": sum(row["size"] for row in actual)}


def verify_audited_checkpoint(actual_path: Path, checkpoint: dict, manifest_path: Path) -> dict:
    """Check a simulation checkpoint against the delivered audit evidence once."""
    if actual_path.is_file():
        expected = checkpoint.get("weight", {})
        digest = sha256_file(actual_path)
        if digest != expected.get("sha256") or actual_path.stat().st_size != expected.get("bytes"):
            raise ArtifactError("actual checkpoint weight differs from audit")
        return {"actual_path": str(actual_path), "digest": digest, "scope": "weight"}
    tree = checkpoint["tree_hash"]
    evidence_path = manifest_path.parent / Path(tree["evidence"]).name
    evidence_hash = sha256_file(evidence_path)
    if tree.get("evidence_sha256") and evidence_hash != tree["evidence_sha256"]:
        raise ArtifactError("input-audit evidence hash differs")
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    if tree.get("entry_id"):
        entry = next(item for item in evidence["checkpoints"] if item["id"] == tree["entry_id"])
        rows, method, scope = entry["params_assets"], "json_rows", ["params", "assets"]
    else:
        entry = next(item for item in evidence.values() if item.get("manifest_sha256") == tree["digest"])
        rows, method, scope = entry["files"], "sha256sum_lines", ["."]
    expected_paths = {str(Path(row["path"])) for row in rows}
    actual_paths = {str(path.relative_to(actual_path)) for directory in scope
                    for path in (actual_path / directory).rglob("*") if path.is_file()}
    if expected_paths != actual_paths:
        raise ArtifactError("actual checkpoint file set differs from audited scope")
    result = verify_checkpoint_files(actual_path, rows, tree["digest"], method=method)
    return {**result, "scope": scope, "evidence_sha256": evidence_hash}


def verify_audited_metadata(root: Path, checkpoint: dict, manifest_path: Path) -> dict | None:
    """Pi05 params/assets and metadata have separate audit digests."""
    tree = checkpoint.get("tree_hash", {})
    if not tree.get("entry_id"):
        return None  # Other checkpoint audits include metadata in their full scope.
    evidence_path = manifest_path.parent / Path(tree["evidence"]).name
    if sha256_file(evidence_path) != tree.get("evidence_sha256"):
        raise ArtifactError("metadata evidence hash differs from audit")
    evidence = json.loads(evidence_path.read_text(encoding="utf-8"))
    entry = next(item for item in evidence["checkpoints"] if item["id"] == tree["entry_id"])
    rows = entry["metadata"]
    if {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()} != {row["path"] for row in rows}:
        raise ArtifactError("metadata files differ from audit")
    return verify_checkpoint_files(root, rows, checkpoint["metadata"]["hash"], method="json_rows")


def require_pinned_gitlinks(source: dict) -> None:
    """Gitlink-state proves clean pinned versions, never dirty file contents."""
    for name, link in source.get("gitlinks", {}).items():
        if link.get("state") in {"missing", "uninitialized"}:
            continue  # Retain unused/uninitialized entries; never download dependencies here.
        if link.get("state") != "clean" or not link.get("checkout_commit") or link["checkout_commit"] != link.get("index_commit"):
            raise ArtifactError(f"source gitlink is dirty or differs from pin: {name}")


def require_runtime_provenance(metadata: dict, *, controller: bool = False) -> None:
    """Reject absent execution evidence; keep owner-provided schemas intact."""
    if controller:
        runtime = metadata.get("runtime", {})
        required = [runtime.get("python_executable"), runtime.get("python_version"), runtime.get("sources"),
                    runtime.get("source_files_sha256"), runtime.get("dependency_files_sha256")]
        hashes = [*runtime.get("source_files_sha256", {}).values(), *runtime.get("dependency_files_sha256", {}).values()]
    else:
        provenance = metadata.get("provenance") or metadata.get("service_info", {}).get("runtime", {})
        source, interpreter = provenance.get("source", {}), provenance.get("interpreter", {})
        require_pinned_gitlinks(source)
        required = [source.get("commit"), source.get("content_sha256"), interpreter.get("executable"),
                    interpreter.get("packages"), interpreter.get("binary"), interpreter.get("lock"),
                    provenance.get("effective_config") or provenance.get("effective_settings")]
        if metadata.get("model_family") == "dm05":
            required.append(interpreter.get("profile_script"))
        hashes = [source.get("content_sha256"), (interpreter.get("binary") or {}).get("sha256"),
                  (interpreter.get("lock") or {}).get("sha256")]
        if metadata.get("model_family") == "dm05":
            hashes.append((interpreter.get("profile_script") or {}).get("sha256"))
    if not all(required) or not hashes or any(not isinstance(value, str) or len(value) != 64 for value in hashes):
        raise ArtifactError("actual runtime source/interpreter/dependency provenance is missing")
