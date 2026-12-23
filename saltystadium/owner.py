"""Owner lock: this program starts only on a machine that holds the owner's key.

The source is public to read (see LICENSE), but it is not licensed for anyone
else to run. Every entry point imports this package, and the package refuses
to load unless `owner.key` (in the project folder, or the file named by the
SALTY_OWNER_KEY_FILE environment variable) hashes to OWNER_KEY_SHA256 below.

Only the hash is published; the key itself never goes in the repository
(.gitignore lists it). This is a lock on the front door, not a vault: the
license is what forbids taking it off.
"""
from __future__ import annotations

import hashlib
import hmac
import os

OWNER_KEY_SHA256 = "889aa04db7fdc3b76b59a4e401bd5bdc99805650f00c4e65118d0261293a77fd"

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def key_path() -> str:
    return os.environ.get("SALTY_OWNER_KEY_FILE") or os.path.join(ROOT, "owner.key")


def is_owner(path: str | None = None) -> bool:
    try:
        with open(path or key_path(), encoding="utf-8") as f:
            key = f.read().strip()
    except OSError:
        return False
    digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
    return hmac.compare_digest(digest, OWNER_KEY_SHA256)


class NotOwner(SystemExit):
    pass


def require_owner() -> None:
    if not is_owner():
        raise NotOwner(
            "Salty Stadium is source-available for reading only and is not licensed to run "
            "on this machine (no valid owner.key). See LICENSE.")
