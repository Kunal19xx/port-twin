"""Quay crane / yard KPIs (gist §6)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from port_twin.metrics.kpis.base import (
    KPIDefinition,
    Window,
    _events_in_window,
    register_kpi,
    utilization,
)


def crane_utilization_and_idle(events: pd.DataFrame, intervals: pd.DataFrame,
                                window: Window) -> dict[str, Any]:
    """Utilisation = productive time / available.

    Excludes planned maintenance, weather, unplanned downtime; idle is broken down by reason
    (no_box, weather, maint, event).
    """
    if intervals.empty:
        return {"mean": float("nan"), "idle_by_reason": {}}
    qc_ids = sorted(eid for eid in intervals.entity_id.unique() if eid.startswith("QC"))
    mean_u = utilization(intervals, qc_ids, ("working",), window)
    sub = intervals[intervals.entity_id.isin(qc_ids)]
    idle = sub[~sub.state.isin(["working", "occupied"])]
    by_reason: dict[str, float] = {}
    for reason, group in idle.groupby("reason"):
        by_reason[str(reason) or "unknown"] = float(group.t1.sub(group.t0).clip(lower=0).sum())
    return {"mean": mean_u, "idle_by_reason": by_reason}


def quay_crane_moves(events: pd.DataFrame, intervals: pd.DataFrame,
                       window: Window) -> dict[str, Any]:
    """Per crane + system; gross vs net (net = gross - aborted due to ITV absence/equipment stop)."""
    moves = _events_in_window(events, window, "qc_move")
    if moves.empty:
        return {"system": 0.0, "per_crane": {}, "net": 0.0}
    per_crane = moves.groupby("crane_id").size().to_dict() if "crane_id" in moves.columns else {}
    aborted = len(_events_in_window(events, window, "qc_move_aborted"))
    gross = float(len(moves))
    return {"system": gross, "per_crane": {k: float(v) for k, v in per_crane.items()},
            "net": gross - aborted}


def equipment_downtime(events: pd.DataFrame, intervals: pd.DataFrame,
                          window: Window) -> dict[str, float]:
    """Per resource: availability = 1 - downtime/total; MTBF/MTTR from failure/repair counts and durations."""
    if intervals.empty:
        return {}
    out: dict[str, float] = {}
    span = max(window.t1 - window.t0, 1e-12)
    for eid in sorted(intervals.entity_id.unique()):
        rows = intervals[(intervals.entity_id == eid)]
        down = rows[~rows.state.isin(["available", "idle", "working", "occupied"])]
        down_h = float(down.t1.sub(down.t0).clip(lower=0).sum())
        out[f"availability_{eid}"] = float(np.clip(1.0 - down_h / span, 0.0, 1.0))
    return out


@register_kpi(KPIDefinition("qc_utilization_mean", "ratio", "quay", "QC state intervals",
                            "productive/available time across QCs (excl. planned maint/weather/downtime)",
                            None, in_unit_interval=True))
def _qc_utilization_mean(events: pd.DataFrame, intervals: pd.DataFrame,
                           window: Window) -> float:
    """Mean QC utilisation."""
    return float(crane_utilization_and_idle(events, intervals, window)["mean"])


@register_kpi(KPIDefinition("qc_moves_total", "moves", "quay", "qc_move",
                            "count of quay moves in window (gross)", None))
def _qc_moves_total(events: pd.DataFrame, intervals: pd.DataFrame,
                      window: Window) -> float:
    """Gross QC move count."""
    return float(quay_crane_moves(events, intervals, window)["system"])