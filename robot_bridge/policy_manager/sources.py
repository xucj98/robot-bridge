"""Train server list — parse, validate, persist.

The list is **runtime state, not configuration**: it lives only in
``<ckpt_root>/.rb_train_sources.json``, edited from the page
(``add_source``/``remove_source``).  A machine with no such file starts
with an empty list and the operator adds servers in the browser — there
is no yaml default and no ``RB_*_TRAIN_URLS`` to seed it from.  Config
would only be a second authority that cannot express a removal: whatever
it named would come back on every restart.

The file lives under ckpt_root, next to the mirror it names
(``<ckpt_root>/<alias>/<group>/<run>/<step>``): the alias→server mapping
is what makes those directories interpretable, and unlike the repo,
ckpt_root is not overwritten by push_code.
"""

import json
import logging
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

logger = logging.getLogger(__name__)

STATE_FILENAME = ".rb_train_sources.json"

# The alias becomes a directory name under ckpt_root, so keep it to a
# plain relative name — no separators, no leading dot (which would hide
# the mirror and collide with the state file itself).
_ALIAS_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*\Z")


@dataclass
class TrainSource:
    """One training server in the saved list.

    ``alias`` doubles as the ``<host>`` directory name in the local
    mirror.  ``ssh_host is None`` means the root is a local path
    (used by tests; rsync/find/du then run without ssh).
    """

    alias: str
    ssh_host: Optional[str]
    root: str


def parse_train_url(url: str, alias: Optional[str] = None) -> TrainSource:
    """Parse a ``host:path`` train URL (plain local path for tests).

    ``alias`` overrides the mirror directory name, which defaults to the
    ssh host — needed only to keep two roots on the same host apart.
    """
    url = str(url).strip()
    if url.startswith(("/", ".", "~")) or ":" not in url:
        return TrainSource(alias=alias or "local", ssh_host=None,
                           root=os.path.expanduser(url))
    host, path = url.split(":", 1)
    if not host or not path:
        raise ValueError(f"invalid train url: {url!r} (expected host:/path)")
    return TrainSource(alias=alias or host, ssh_host=host, root=path)


def validate_alias(alias: str):
    if not alias or not _ALIAS_RE.match(alias):
        raise ValueError(
            f"invalid alias: {alias!r} — the alias is a directory name, "
            "use letters/digits/._- and don't start with '.'")


def state_file(ckpt_root: Path) -> Path:
    return Path(ckpt_root) / STATE_FILENAME


def load(ckpt_root: Path) -> List[TrainSource]:
    """The saved list; empty on a machine where none was ever added.

    A corrupt file raises rather than degrading to an empty list — losing
    the list silently looks exactly like "someone removed everything".
    """
    path = state_file(ckpt_root)
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    except (json.JSONDecodeError, OSError) as e:
        raise ValueError(f"unreadable train source list {path}: {e} "
                         "(fix it, or delete it to start from an empty list)") from e
    if not isinstance(raw, dict) or not isinstance(raw.get("sources"), list):
        raise ValueError(f"malformed train source list {path}: expected "
                         '{"sources": [...]}')
    out = []
    for item in raw["sources"]:
        try:
            alias, root = item["alias"], item["root"]
        except (TypeError, KeyError) as e:
            raise ValueError(f"malformed entry in {path}: {item!r}") from e
        validate_alias(alias)
        out.append(TrainSource(alias=alias, ssh_host=item.get("ssh_host"),
                               root=root))
    return out


def save(ckpt_root: Path, sources: List[TrainSource]):
    """Replace the list on disk (atomic; creates ckpt_root if needed)."""
    path = state_file(ckpt_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"sources": [
        {"alias": s.alias, "ssh_host": s.ssh_host, "root": s.root}
        for s in sources
    ]}
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)
    logger.info("Train source list saved to %s (%d servers)", path, len(sources))
