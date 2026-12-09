"""Resource registry + selector resolution. Used by disruptions and policies."""
from __future__ import annotations

import fnmatch

from port_twin.resources.stateful import StatefulResource

_GROUPS = {"berths", "yard", "gate", "rail"}


class ResourceRegistry:
    """id -> StatefulResource with tag index.

    Tags: kind ('qc','rtg','itv','rs','berth','gate_in','gate_out',
    'rail_track','labor:<role>','system:<id>','customs'), group ('berths','yard','gate','rail'), id.

    Selector grammar (see ``resolve``): exact id, ``kind:`` wildcards (``fnmatch``), group names,
    ``labor:<role>``/``system:<id>``, union with ``|``. Matching nothing raises KeyError (never silent).
    """

    def __init__(self) -> None:
        """Empty registry."""
        self._by_id: dict[str, StatefulResource] = {}
        self._system_serves: dict[str, list[str]] = {}

    def register(self, res: StatefulResource) -> None:
        """Add; duplicate id => ValueError."""
        if res.resource_id in self._by_id:
            raise ValueError(f"duplicate resource id '{res.resource_id}'")
        self._by_id[res.resource_id] = res

    def register_system(self, sys_id: str, serves: list[str]) -> None:
        """Record a system's ``serves`` selectors so 'system:<id>' expands to the resources it
        serves (A-18). Call before any resolve of that selector."""
        self._system_serves[sys_id] = list(serves)

    def resolve(self, selector: str) -> list[StatefulResource]:
        """Resolve a selector to resources; KeyError if nothing matches (config error, never silent).

        Grammar: exact id ('QC3'); wildcard ('qc:*', 'rtg:Y3*'); group ('berths','yard','gate','rail');
        'labor:<role>'; 'system:<id>' (expands to the system's ``serves``); union with '|'.
        """
        out: dict[str, StatefulResource] = {}
        for part in selector.split("|"):
            part = part.strip()
            if not part:
                raise KeyError(f"empty union member in selector '{selector}'")
            matched = self._resolve_one(part, selector)
            if not matched:
                raise KeyError(f"selector '{part}' (of '{selector}') matches no resource")
            for r in matched:
                out[r.resource_id] = r
        return [out[k] for k in sorted(out)]

    def _resolve_one(self, part: str, selector: str,
                     _seen: frozenset[str] = frozenset()) -> list[StatefulResource]:
        if ":" in part:
            prefix, _, pattern = part.partition(":")
            if prefix == "system" and pattern in self._system_serves:
                # Expand to the resources the system serves (A-18).
                if pattern in _seen:
                    raise ValueError(
                        f"system '{pattern}' serves itself transitively "
                        f"(topology.systems cycle: {sorted(_seen | {pattern})})")
                _seen = _seen | {pattern}
                out: dict[str, StatefulResource] = {}
                for sel in self._system_serves[pattern]:
                    for r in self._resolve_one(sel.strip(), selector, _seen):
                        out[r.resource_id] = r
                if out:
                    return list(out.values())
        if part in self._by_id:
            return [self._by_id[part]]
        if ":" in part:
            prefix, _, pattern = part.partition(":")
            if prefix == "labor":
                return [r for r in self._by_id.values() if f"labor:{pattern}" in r.tags]
            if prefix == "system":
                return [r for r in self._by_id.values() if f"system:{pattern}" in r.tags]
            return [r for r in self._by_id.values()
                    if r.kind == prefix and fnmatch.fnmatch(r.resource_id, pattern)]
        # group names and bare wildcards
        if part in _GROUPS:
            return [r for r in self._by_id.values() if part in r.tags]
        if "*" in part:
            return [r for r in self._by_id.values() if fnmatch.fnmatch(r.resource_id, part)]
        return []

    def all(self) -> dict[str, StatefulResource]:
        """Mapping of every resource."""
        return dict(self._by_id)