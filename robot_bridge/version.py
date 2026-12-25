"""Best-effort revision stamps for Git checkouts and VCS installations."""

import json
import subprocess
from importlib.metadata import PackageNotFoundError, distribution
from urllib.parse import unquote, urlparse


def revision(package):
    try:
        source = json.loads(distribution(package).read_text("direct_url.json") or "{}")
    except PackageNotFoundError:
        return None
    if "vcs_info" in source:
        return source["vcs_info"]["commit_id"]
    url = urlparse(source.get("url", ""))
    if url.scheme == "file":
        try:
            return subprocess.check_output(
                ["git", "-C", unquote(url.path), "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL,
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None
    return None
