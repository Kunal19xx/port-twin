"""Result cache keyed by config hash."""
from __future__ import annotations

import json
import os


def cache_path(root: str, config_hash: str, replication: int) -> str:
    """root/<hash[:2]>/<hash>/rep_<k>."""
    return os.path.join(root, config_hash[:2], config_hash, f"rep_{replication}")


def is_cached(root: str, config_hash: str, replication: int, code_commit: str) -> bool:
    """True iff results exist AND were produced by the same code commit (else invalidate)."""
    rep_dir = cache_path(root, config_hash, replication)
    manifest_path = os.path.join(rep_dir, "manifest.json")
    kpis_path = os.path.join(rep_dir, "kpis.json")
    if not (os.path.isfile(manifest_path) and os.path.isfile(kpis_path)):
        return False
    try:
        with open(manifest_path) as fh:
            manifest = json.load(fh)
    except (OSError, json.JSONDecodeError):
        return False
    return str(manifest.get("code_commit", "") or "") == str(code_commit or "")