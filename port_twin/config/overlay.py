"""Scenario overlay engine. Gist §2.2, §3.3.

Override path grammar (applied to the config *dict*, then re-validated):
    ``a.b.c: v``            set (deep) value
    ``a.b.append: item``    append item to list
    ``a.b.remove: {id: X}``  remove list item by key match
    ``a.b.scale: 1.25``     multiply numeric (or Quantity.mean)
    ``a.b.add: 2``  add to numeric
    ``a.b[id=B1].cranes: 4``  address list element by key
    ``a.b.merge: {...}``    deep-merge mapping
Unknown path => ``OverlayError`` (never silently ignored).
"""
from __future__ import annotations

import copy
from typing import Any

_OPS = {"set", "append", "remove", "scale", "add", "merge"}


class OverlayError(ValueError):
    """Bad override path/operator/target."""


def parse_path(path: str) -> tuple[list[Any], str]:
    """Split ``topology.berths[id=B1].cranes.add`` into (segments, operator). Operator defaults to 'set'."""
    segments: list[Any] = []
    for raw in path.split("."):
        seg = raw.strip()
        if not seg:
            raise OverlayError(f"empty segment in overlay path '{path}'")
        # segment may carry key-addressing: 'berths[id=B1]'
        if "[" in seg:
            base, _, rest = seg.partition("[")
            if not rest.endswith("]"):
                raise OverlayError(f"unbalanced '[' in segment '{seg}' of '{path}'")
            inner = rest[:-1]
            if "=" not in inner:
                raise OverlayError(f"bad key-addressing '{seg}' in '{path}' (expected [key=value])")
            key, _, value = inner.partition("=")
            if base:
                segments.append(base)
            segments.append({"__key__": key.strip(), "__value__": value.strip()})
        else:
            segments.append(seg)
    if segments and segments[-1] in _OPS:
        op = segments.pop()
    else:
        op = "set"
    if not segments:
        raise OverlayError(f"overlay path '{path}' addresses nothing")
    return segments, op


def _resolve(cur: Any, seg: Any, path: str, create: bool) -> tuple[Any, Any]:
    """Walk one segment into ``cur``; return (parent_container, final_key)."""
    if isinstance(seg, dict):  # key-addressed list element
        if not isinstance(cur, list):
            raise OverlayError(
                f"key-addressing {seg['__key__']}={seg['__value__']} in '{path}': target is not a list")
        for i, item in enumerate(cur):
            if isinstance(item, dict) and str(item.get(seg["__key__"])) == seg["__value__"]:
                return cur, i
        raise OverlayError(f"no element with {seg['__key__']}={seg['__value__']} in '{path}'")
    if isinstance(cur, dict):
        if seg not in cur:
            if create:
                cur[seg] = {}
            else:
                raise OverlayError(f"unknown path '{path}' (missing key '{seg}')")
        return cur, seg
    if isinstance(cur, list):
        try:
            idx = int(seg)
        except ValueError:
            raise OverlayError(f"list index '{seg}' in '{path}' is not an integer") from None
        if not 0 <= idx < len(cur):
            raise OverlayError(f"list index {idx} out of range in '{path}'")
        return cur, idx
    raise OverlayError(f"cannot descend into {type(cur).__name__} at '{seg}' of '{path}'")


def _apply_one(cur: Any, seg: Any, op: str, value: Any, path: str) -> None:
    """Apply operator ``op`` with ``value`` at (parent, key) resolved from ``cur``/``seg``."""
    parent, key = _resolve(cur, seg, path, create=False)
    if op == "set":
        parent[key] = copy.deepcopy(value)
    elif op == "append":
        target = parent[key]
        if not isinstance(target, list):
            raise OverlayError(f"'{path}': append target is not a list")
        target.append(copy.deepcopy(value))
    elif op == "remove":
        target = parent[key]
        if not isinstance(target, list):
            raise OverlayError(f"'{path}': remove target is not a list")
        if not isinstance(value, dict):
            raise OverlayError(f"'{path}': remove requires a mapping {{key: value}}")
        matches = [i for i, item in enumerate(target)
                   if isinstance(item, dict) and any(str(item.get(k)) == str(v) for k, v in value.items())]
        if not matches:
            raise OverlayError(f"'{path}': remove found no matching list item for {value}")
        for i in reversed(matches):
            del target[i]
    elif op == "scale":
        num = _numeric_at(parent, key, path)
        parent[key] = num * float(value)
    elif op == "add":
        num = _numeric_at(parent, key, path)
        parent[key] = num + float(value)
    elif op == "merge":
        dest = parent[key]
        if not isinstance(dest, dict) or not isinstance(value, dict):
            raise OverlayError(f"'{path}': merge requires two mappings")
        _deep_merge(dest, value)


def _numeric_at(parent: Any, key: Any, path: str) -> float:
    val = parent[key]
    if isinstance(val, dict) and "mean" in val:  # Quantity with distribution
        val = val["mean"]
    if not isinstance(val, (int, float)):
        raise OverlayError(f"'{path}': scale/add requires a numeric value (got {type(val).__name__})")
    return float(val)


def _deep_merge(dest: dict[str, Any], src: dict[str, Any]) -> None:
    for k, v in src.items():
        if isinstance(v, dict) and isinstance(dest.get(k), dict):
            _deep_merge(dest[k], v)
        else:
            dest[k] = copy.deepcopy(v)


def apply_overrides(base: dict[str, Any], overrides: dict[str, Any]) -> dict[str, Any]:
    """Return a deep COPY of ``base`` with ``overrides`` applied in insertion order. Never mutates input."""
    out = copy.deepcopy(base)
    for raw_path, value in overrides.items():
        segments, op = parse_path(raw_path)
        cur = out
        # walk all but the last segment; last segment carries the operator semantics
        for seg in segments[:-1]:
            parent, key = _resolve(cur, seg, raw_path, create=False)
            cur = parent[key]
        _apply_one(cur, segments[-1], op, value, raw_path)
    return out


def merge_scenarios(base: dict[str, Any], scenarios: list[Any]) -> dict[str, Any]:
    """Compound mode: apply ScenarioCfg overrides sequentially (events join via 'events.append').

    Order matters; conflicts on the same path are reported in a warning list stored at
    ``result['_overlay_warnings']`` (stripped before validation, kept in manifest).
    """
    from port_twin.config.schema import ScenarioCfg

    out = copy.deepcopy(base)
    warnings: list[str] = []
    seen: dict[str, str] = {}  # top-level dotted path -> scenario name that set it
    for scn in scenarios:
        if not isinstance(scn, ScenarioCfg):
            raise OverlayError(f"merge_scenarios expects ScenarioCfg (got {type(scn).__name__})")
        out = apply_overrides(out, scn.overrides)
        for path in scn.overrides:
            top = path.split(".")[0]
            if top in seen and seen[top] != scn.name:
                warnings.append(f"overlay conflict: '{path}' set by both {seen[top]} and {scn.name}")
            seen[top] = scn.name
    out["_overlay_warnings"] = warnings
    return out


def config_diff(a: dict[str, Any], b: dict[str, Any]) -> list[tuple[str, Any, Any]]:
    """Flat list of (dotted_path, value_in_a, value_in_b) for every leaf that differs. Used by reports."""
    diff: list[tuple[str, Any, Any]] = []

    def walk(path: str, va: Any, vb: Any) -> None:
        if isinstance(va, dict) and isinstance(vb, dict):
            for k in sorted(set(va) | set(vb)):
                walk(f"{path}.{k}" if path else k, va.get(k), vb.get(k))
        elif isinstance(va, list) and isinstance(vb, list):
            if va != vb:
                diff.append((path, va, vb))
        elif va != vb:
            diff.append((path, va, vb))

    walk("", a, b)
    return diff
