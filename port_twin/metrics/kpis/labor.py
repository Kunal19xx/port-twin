"""Labor KPIs. A-16."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from port_twin.metrics.kpis.base import (
    KPIDefinition,
    Window,
    _events_in_window,
    register_kpi,
)


def _slot_working_hours(intervals: pd.DataFrame, slot_ids: list[str], window: Window) -> float:
    """Working time over the window summed across worker slots (slots never used count as 0)."""
    if intervals.empty:
        return 0.0
    sub = intervals[intervals.entity_id.isin(slot_ids)
                    & (intervals.state.astype(str) == "working")]
    if sub.empty:
        return 0.0
    a0 = np.maximum(sub.t0.to_numpy(), window.t0)
    a1 = np.minimum(sub.t1.to_numpy(), window.t1)
    return float(np.clip(a1 - a0, 0.0, None).sum())


def _planned_headcount(events: pd.DataFrame, window: Window) -> dict[str, float]:
    """Planned headcount per role: 'planned' on the latest labor_level event at/before window end."""
    out: dict[str, float] = {}
    if events.empty or "labor_level" not in events.event_type.values:
        return out
    sub = _events_in_window(events, window, "labor_level")
    pool = events[events.event_type.astype(str) == "labor_level"]
    for role, group in sub.groupby("role"):
        out[str(role)] = float(group.planned.max())
    # roles never planned inside the window still get their last known value
    for role, group in pool.groupby("role"):
        if role not in out:
            out[str(role)] = float(group.planned.max())
    return out


def _overtime_hours(events: pd.DataFrame, role: str, planned: float, window: Window) -> float:
    """Time-weighted capacity above plan, from resource_state capacity_change events.

    Overtime = integral of max(0, capacity(t) - planned) dt over the window (worker-hours).
    """
    cap_events = _events_in_window(events, window, "resource_state")
    cap_events = cap_events[cap_events.resource_id.astype(str) == f"labor:{role}"]
    if cap_events.empty or planned <= 0:
        return 0.0
    series = cap_events.sort_values("t")[["t", "capacity"]].astype({"t": float, "capacity": float})
    points = [(max(window.t0, float(t)), float(c)) for t, c in series.itertuples(index=False)]
    total = 0.0
    for i in range(len(points) - 1):
        ta, ca = points[i]
        tb, _ = points[i + 1]
        total += max(0.0, ca - planned) * max(0.0, tb - ta)
    if points:  # hold the last known capacity until window end
        ta, ca = points[-1]
        total += max(0.0, ca - planned) * max(0.0, window.t1 - ta)
    return total


@register_kpi(KPIDefinition(
    "labor_kpis", "mixed", "labor", "labor_level, labor_shortfall, resource_state, labor:<role>#<slot>",
    "utilisation = working slot-hours / (window x planned); overtime_h = time-weighted capacity above plan; "
    "shortfall_h = summed worker wait admitted with a shortfall.",
))
def labor_kpis(events: pd.DataFrame, intervals: pd.DataFrame, window: Window) -> dict[str, Any]:
    """Headcount utilisation by role, overtime hours, shortfall hours (work waiting for staff).

    Undefined role/planned => NaN for that role's utilisation (never 0, A-26); shortfall/overtime are
    0.0 when no such events exist (that is a true zero, not undefined).
    """
    planned_map = _planned_headcount(events, window)
    roles = sorted(set(planned_map) | {str(e.entity_id).split(":", 1)[1].split("#", 1)[0]
                                       for e in intervals.itertuples()
                                       if str(e.entity_id).startswith("labor:") and "#" not in str(e.entity_id)})
    out: dict[str, Any] = {}
    shortfalls = _events_in_window(events, window, "labor_shortfall")
    for role in roles:
        planned = planned_map.get(role, float("nan"))
        if np.isnan(planned) or planned <= 0:
            out[f"labor_utilization_{role}"] = float("nan")
        else:
            slot_ids = [f"labor:{role}#{i}" for i in range(int(planned))]
            span = max(0.0, window.t1 - window.t0)
            working = _slot_working_hours(intervals, slot_ids, window)
            out[f"labor_utilization_{role}"] = float(np.clip(working / (span * planned), 0.0, 1.0)) \
                if span > 0 and working > 0 else (0.0 if span > 0 else float("nan"))
        out[f"labor_overtime_h_{role}"] = _overtime_hours(events, role, planned, window) \
            if not np.isnan(planned) else float("nan")
        rows = shortfalls[shortfalls.role.astype(str) == role] if not shortfalls.empty else shortfalls
        wait_col = rows.wait_h if "wait_h" in rows.columns and not rows.empty else \
            rows.missing.astype(float) if not rows.empty else pd.Series(dtype=float)
        out[f"labor_shortfall_h_{role}"] = float(np.nansum(wait_col)) if len(wait_col) else 0.0
    return out