"""Result cache keyed by config hash."""
from __future__ import annotations


def cache_path(root: str, config_hash: str, replication: int) -> str:
    """root/<hash[:2]>/<hash>/rep_<k>."""
    raise NotImplementedError("cache.cache_path")


def is_cached(root: str, config_hash: str, replication: int, code_commit: str) -> bool:
    """True iff results exist AND were produced by the same code commit (else invalidate)."""
    raise NotImplementedError("cache.is_cached")
