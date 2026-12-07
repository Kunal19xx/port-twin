"""Target selector grammar shared by events and systems.

See ``resources.registry.ResourceRegistry.resolve`` for the runtime resolver.
"""
from __future__ import annotations

from port_twin.config.schema import SimConfig

_GROUPS = {"berths", "yard", "gate", "rail", "demand", "customs", "quay"}
_TYPES = {"qc", "rtg", "itv", "rs"}


def validate_selector(selector: str, cfg: SimConfig) -> list[str]:
    """Dry-run resolve against ids implied by cfg.topology.

    Return error strings (used by config validation).
    """
    errors: list[str] = []
    if not selector or not selector.strip():
        return ["empty selector"]
    for part in selector.split("|"):
        part = part.strip()
        if not part:
            errors.append("empty union member in selector")
            continue
        errors.extend(_validate_one(part, cfg))
    return errors


def _validate_one(part: str, cfg: SimConfig) -> list[str]:
    if part in _GROUPS:
        return []
    if part.startswith("labor:"):
        role = part[len("labor:"):]
        if role not in cfg.labor.headcount:
            return [f"unknown labor role '{role}' (have {sorted(cfg.labor.headcount)})"]
        return []
    if part.startswith("system:"):
        sys_id = part[len("system:"):]
        ids = [s.id for s in cfg.topology.systems]
        if sys_id not in ids:
            return [f"unknown system '{sys_id}' (have {ids})"]
        return []
    if ":" in part:
        prefix, _, pattern = part.partition(":")
        if prefix.lower() not in _TYPES:
            return [f"unknown selector type '{prefix}' (qc/rtg/itv/rs, or group/labor:/system:)"]
        if "*" not in pattern and not pattern:
            return [f"selector '{part}': bare type needs wildcard or pattern, e.g. '{prefix}:*'"]
        return []
    # exact id or wildcard without colon (e.g. 'B1', 'Y3*')
    if "*" in part:
        stem = part.rstrip("*")
        ids = _all_ids(cfg)
        if not any(i.startswith(stem) for i in ids):
            return [f"selector '{part}' matches no known entity id"]
        return []
    if part in _all_ids(cfg):
        return []
    return [f"unknown entity id '{part}'"]


def _all_ids(cfg: SimConfig) -> list[str]:
    """All concrete entity ids implied by the topology (berths, blocks, equipment)."""
    ids = [b.id for b in cfg.topology.berths]
    ids += [b.id for b in cfg.topology.yard_blocks]
    n = 0
    for b in cfg.topology.berths:
        for _ in range(b.cranes):
            n += 1
            ids.append(f"QC{n}")
    for blk in cfg.topology.yard_blocks:
        for k in range(blk.rtgs):
            ids.append(f"RTG{blk.id}_{k + 1}")
    for i in range(cfg.topology.itv_count):
        ids.append(f"ITV{i + 1}")
    ids += [f"RS{i + 1}" for i in range(cfg.topology.rail.reach_stackers)]
    return ids
