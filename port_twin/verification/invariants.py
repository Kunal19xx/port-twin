"""Invariant checks on a run's event log / intervals. Called at end of every run and in tests."""
from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List

import pandas as pd

if TYPE_CHECKING:
    from port_twin.config.schema import SimConfig

_EPS = 1e-9  # float tolerance for time/occupancy comparisons (same convention as the sim)

# Events that consume or release resource capacity (availability-affecting boundaries).
_DOWN_STARTS = ("breakdown_start", "maintenance_start", "weather_stop")
_DOWN_ENDS = ("breakdown_end", "maintenance_end", "weather_resume")


def _of(events: pd.DataFrame, event_type: str) -> pd.DataFrame:
    """Rows of ``events`` whose event_type equals ``event_type`` (category-safe).

    Deliberately NOT memoised in ``events.attrs``: pandas ``concat``/``__finalize__`` compares
    ``attrs`` with ``==``, and a cached DataFrame there makes the comparison return a DataFrame
    -> 'truth value is ambiguous'. Cold-path callers only; hot paths use ``_first_times``.
    """
    return events[events["event_type"].astype(str) == event_type]


def _first_times(events: pd.DataFrame) -> dict:
    """``(event_type, entity_id) -> earliest t``, built in one zip pass over plain lists.

    Deliberately no ``events.attrs`` memoisation: pyarrow refuses tuple keys when serialising
    attrs (warning per parquet write), and pandas ``__finalize__`` compares attrs with ``==``.
    Callers build it once and reuse the dict; the per-call ``astype(str)`` scan is one pass
    over the finished, immutable log.
    """
    first: dict[tuple[str, str], float] = {}
    for et, eid, t in zip(events["event_type"].astype(str).tolist(),
                          events["entity_id"].astype(str).tolist(),
                          events["t"].tolist()):
        key = (et, eid)
        cur = first.get(key)
        if cur is None or t < cur:
            first[key] = float(t)
    return first


def _berth_stays(events: pd.DataFrame) -> List[tuple[str, float, float, str]]:
    """Per-vessel berth occupancy stays (berth_id, t0, t1, vessel_id) from the event log.

    A stay spans service_start (berth admission, A-06 lifecycle) to vessel_departure; vessels still
    berthed at the horizon close at +inf (they legitimately block the berth until it passes).
    """
    horizon_inf = float("inf")
    stays: List[tuple[str, float, float, str]] = []
    starts = _of(events, "service_start")
    if starts.empty:  # short runs emit no service_start -> the optional columns don't even exist
        return stays
    first_times = _first_times(events)
    for vid, t0, bid in zip(starts["entity_id"].astype(str).tolist(),
                            starts["t"].tolist(),
                            starts["berth_id"].astype(str).tolist()):
        vid = str(vid)
        t1 = first_times.get(("vessel_departure", vid))
        stays.append((bid, float(t0), t1 if t1 is not None else horizon_inf, vid))
    return stays


def check_berth_exclusivity(events, intervals) -> List[str]:
    """No berth hosts >1 vessel at any time."""
    violations: List[str] = []
    by_berth: Dict[str, List[tuple[float, float, str]]] = {}
    for bid, t0, t1, vid in _berth_stays(events):
        by_berth.setdefault(bid, []).append((t0, t1, vid))
    for bid in sorted(by_berth):
        stays = sorted(by_berth[bid], key=lambda s: (s[0], s[2]))
        for (a0, a1, av), (b0, b1, bv) in zip(stays, stays[1:]):
            if b0 < a1 - _EPS:
                violations.append(
                    f"berth {bid}: vessel {av} (stay {a0}..{a1}) overlaps {bv} (stay {b0}..{b1})")
    # Cross-check the event log against the state-interval tracker: total occupied time per berth
    # must agree (catches log incompleteness, not just mutual exclusivity).
    if not intervals.empty:
        horizon = float(intervals["t1"].max())
        occ = intervals[(intervals["state"] == "occupied")]
        if not occ.empty:
            iv_hours = occ.groupby("entity_id")["t1"].sum() - occ.groupby("entity_id")["t0"].sum()
            ev_hours: Dict[str, float] = {}
            for bid, t0, t1, _vid in _berth_stays(events):
                ev_hours[bid] = ev_hours.get(bid, 0.0) + min(t1, horizon) - t0
            for bid in sorted(set(iv_hours.index) | set(ev_hours)):
                ih = float(iv_hours.get(bid, 0.0))
                eh = float(ev_hours.get(bid, 0.0))
                if abs(ih - eh) > 1e-6:
                    violations.append(
                        f"berth {bid}: event-log occupancy {eh:.6f} h != interval occupancy {ih:.6f} h")
    return violations


def check_vessel_time_order(events) -> List[str]:
    """arrival <= service_start <= berth_start <= service_end <= departure for every departed vessel.

    ``service_start`` marks berth admission (it precedes the completed berthing maneuver that emits
    ``berth_start``; see sim/vessel_process.py). Checks only vessels with a departure event.
    """
    order = ("vessel_arrival", "service_start", "berth_start", "service_end", "vessel_departure")
    violations: List[str] = []
    # Single pass to build (event_type, entity_id) -> earliest t (shared, see _first_times).
    # Per-vessel pandas mask operations on the wide event frame cost milliseconds each;
    # with ~1000 vessels x 5 types that dominates the whole check.
    first_t = _first_times(events)
    departed = _of(events, "vessel_departure")
    for vid in sorted(departed["entity_id"].astype(str).unique()):
        stamps: dict[str, float] = {}
        for kind in order:
            t = first_t.get((kind, vid))
            if t is not None:
                stamps[kind] = t
        for earlier, later in zip(order, order[1:]):
            if earlier in stamps and later in stamps and stamps[earlier] > stamps[later] + _EPS:
                violations.append(
                    f"vessel {vid}: {earlier} (t={stamps[earlier]}) after {later} (t={stamps[later]})")
    return violations


def check_container_conservation(events, expected_manifest) -> List[str]:
    """in = out + in_yard + pending at horizon; no container in two places; each container's moves follow legal transitions."""
    violations: List[str] = []
    # Legal yard transitions: pending -> yard (yard_in), yard -> departed (yard_out); rehandle keeps yard.
    # Events must be replayed in TIME order (a retrieval emits 'rehandle' before its 'yard_out').
    loc: Dict[str, str] = {}
    block: Dict[str, str] = {}
    n_in = n_out = 0
    # Zip over plain lists, NOT iterrows: each iterrows call on the wide frame deepcopies its
    # metadata (~8 ms/row). A short run may carry no container-level columns at all -> nothing to do.
    if "container_id" in events.columns:
        wanted = {"yard_in", "yard_out", "rehandle"}
        moves = [(t, et, cid, blk) for t, et, cid, blk in
                 zip(events["t"].tolist(),
                     events["event_type"].astype(str).tolist(),
                     events["container_id"].astype(str).tolist(),
                     events["block_id"].astype(str).tolist() if "block_id" in events.columns
                     else [""] * len(events))
                 if et in wanted]
        moves.sort(key=lambda m: m[0])  # replay in TIME order (a retrieval emits 'rehandle' before its 'yard_out')
    else:
        moves = []
    for _t, etype, cid, blk in moves:
        if etype == "yard_in":
            n_in += 1
            if loc.get(cid) == "yard":
                violations.append(f"container {cid}: yard_in while already in yard block {block[cid]}")
            elif loc.get(cid) == "departed":
                violations.append(f"container {cid}: yard_in after yard_out")
            loc[cid] = "yard"
            block[cid] = blk
        elif etype == "yard_out":
            n_out += 1
            if loc.get(cid) != "yard":
                violations.append(f"container {cid}: yard_out while not in yard (loc={loc.get(cid)})")
            loc[cid] = "departed"
        else:  # rehandle
            # legal during retrieval (box in yard) and during the inbound lift (not yet in yard);
            # illegal once the box has departed.
            if loc.get(cid) == "departed":
                violations.append(f"container {cid}: rehandle after departure (loc={loc.get(cid)})")
    in_yard = sum(1 for v in loc.values() if v == "yard")
    if n_in != n_out + in_yard:
        violations.append(f"conservation: in={n_in} != out={n_out} + in_yard={in_yard}")
    # Optional expectation: mapping container_id -> final location ('yard' | 'departed').
    if isinstance(expected_manifest, dict):
        for cid, want in sorted(expected_manifest.items()):
            got = loc.get(str(cid))
            if got != want:
                violations.append(f"container {cid}: expected final location {want}, got {got}")
    return violations


def check_yard_capacity(events, cfg) -> List[str]:
    """Occupancy per block never exceeds capacity; reefer/DG constraints respected."""
    violations: List[str] = []
    capacity = {b.id: b.bays * b.rows * b.tiers for b in cfg.topology.yard_blocks}
    moves = events[events["event_type"].astype(str).isin({"yard_in", "yard_out"})] \
        if not events.empty else events
    if moves.empty:
        return violations
    # Zip over plain lists, NOT iterrows: per-row metadata deepcopies dominate long horizons.
    moves = moves.sort_values("t", kind="stable")
    occupancy: Dict[str, float] = {}
    for et, bid, teu in zip(moves["event_type"].astype(str).tolist(),
                            moves["block_id"].astype(str).tolist(),
                            moves["teu"].tolist()):
        occupancy[bid] = occupancy.get(bid, 0.0) + (teu if et == "yard_in" else -teu)
        cap = capacity.get(bid)
        if cap is None:
            violations.append(f"yard block {bid}: not present in config topology")
        elif occupancy[bid] > cap + _EPS:
            violations.append(f"yard block {bid}: occupancy {occupancy[bid]} exceeds capacity {cap}")
    # Reefer/DG: the event vocabulary carries no container type, so reefer_slots/dg_allowed cannot be
    # verified from the log alone (A-09; revisit when yard events carry the container type).
    return violations


def check_utilization_bounds(kpis: dict) -> List[str]:
    """All KPIs flagged ``in_unit_interval`` within [0,1] (+1e-9)."""
    from port_twin.metrics.kpis.base import KPI_REGISTRY

    violations: List[str] = []
    for name, (defn, _fn) in KPI_REGISTRY.items():
        if not defn.in_unit_interval or name not in kpis:
            continue
        value = kpis[name]
        if value is None:
            continue
        v = float(value)
        if v != v:  # NaN: undefined KPI, not a bounds violation
            continue
        if v < -_EPS or v > 1.0 + _EPS:
            violations.append(f"KPI {name} = {v} outside [0, 1]")
    return violations


def check_interval_integrity(intervals) -> List[str]:
    """Per-entity intervals contiguous, non-overlapping, t1 >= t0."""
    violations: List[str] = []
    if intervals.empty:
        return violations
    for eid, rows in intervals.groupby("entity_id"):
        ivs = rows.sort_values("t0", kind="stable")
        prev_end: float | None = None
        for t0, t1 in zip(ivs["t0"].tolist(), ivs["t1"].tolist()):
            t0, t1 = float(t0), float(t1)
            if t1 < t0 - _EPS:
                violations.append(f"entity {eid}: interval t1={t1} < t0={t0}")
            if prev_end is not None and t0 < prev_end - _EPS:
                violations.append(f"entity {eid}: interval starting {t0} overlaps previous until {prev_end}")
            prev_end = t1
    return violations


def check_resource_never_exceeds_effective_capacity(events) -> List[str]:
    """Down-unit counts never exceed the resource's BASE pool size at every 'resource_state' boundary.

    The comparison target is the capacity of the FIRST resource_state seen per resource (the base
    pool), not the last effective capacity: closures/weather/breakdowns drive effective capacity to
    zero without emitting a down-event, so a breakdown during a closure would otherwise look like
    '1 down unit exceeds capacity 0'. The check keeps its teeth on its real target - more units
    marked down than the pool contains means the event log / constraint bookkeeping is broken.
    """
    violations: List[str] = []
    relevant = _DOWN_STARTS + _DOWN_ENDS + ("resource_state",)
    rows = events[events["event_type"].astype(str).isin(relevant)] if not events.empty else events
    if rows.empty:
        return violations
    # zip over columns, NOT iterrows: the event log is a wide frame (~40 object columns) and
    # iterrows materialises a Series per row - ~8 ms/row, minutes on long horizons.
    rows = rows.sort_values("t", kind="stable")
    etypes = rows["event_type"].astype(str).tolist()
    rids = rows["resource_id"].astype(str).tolist()
    caps = rows["capacity"].tolist()
    down: Dict[str, int] = {}
    capacity: Dict[str, float] = {}
    for et, rid, cap in zip(etypes, rids, caps):
        if et == "resource_state":
            capacity.setdefault(rid, float(cap))  # first state = base pool size
            continue
        if et in _DOWN_STARTS:
            down[rid] = down.get(rid, 0) + 1
        else:
            if down.get(rid, 0) <= 0:
                violations.append(f"resource {rid}: '{et}' without a matching start")
            down[rid] = down.get(rid, 0) - 1
        c = capacity.get(rid, float("inf"))
        if down[rid] > c:
            violations.append(
                f"resource {rid}: {down[rid]} simultaneous down units exceed base capacity {c}")
    for rid, n in sorted(down.items()):
        if n != 0:
            violations.append(f"resource {rid}: {n} down unit(s) never released by horizon end")
    return violations


def run_all(events, intervals, kpis, cfg, manifest) -> dict:
    """{check_name: [violations]}; the engine raises ``InvariantViolationError`` in strict mode."""
    return {
        "berth_exclusivity": check_berth_exclusivity(events, intervals),
        "vessel_time_order": check_vessel_time_order(events),
        "container_conservation": check_container_conservation(events, manifest),
        "yard_capacity": check_yard_capacity(events, cfg),
        "utilization_bounds": check_utilization_bounds(kpis),
        "interval_integrity": check_interval_integrity(intervals),
        "resource_capacity": check_resource_never_exceeds_effective_capacity(events),
    }


class InvariantViolationError(RuntimeError):
    """Raised when strict invariant checking fails."""


# Backwards-compatible alias (pre-rename name kept for docs/CLI references).
InvariantViolation = InvariantViolationError  # noqa: N816