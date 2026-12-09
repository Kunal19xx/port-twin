"""Vessel & berth KPIs (gist §6). Each function is registered with a KPIDefinition."""
from __future__ import annotations

import math

import pandas as pd

from port_twin.metrics.kpis.base import (
    KPIDefinition,
    Window,
    _events_in_window,
    _safe_quantile,
    register_kpi,
)


def _vessel_timestamps(events: pd.DataFrame, kind: str) -> pd.DataFrame:
    """Per-vessel {vessel_id: t} from arrival/departure-style events."""
    if events.empty:
        return pd.DataFrame(columns=["vessel_id", "t"])
    df = _events_in_window(events, Window(t0=-1e9, t1=1e18), kind)
    if df.empty:
        return pd.DataFrame(columns=["vessel_id", "t"])
    return df[["entity_id", "t"]].rename(columns={"entity_id": "vessel_id"})


def vessel_wait_stats(events: pd.DataFrame, intervals: pd.DataFrame, window: Window) -> dict[str, float]:
    """Wait mean/median/p95/max = berth_start - arrival (vessels arriving in window).

    Censored (still waiting at end) vessels are included with wait-so-far and flagged
    ``n_censored`` (A-26).
    """
    arrivals = _events_in_window(events, window, "vessel_arrival")
    if arrivals.empty:
        return {"mean_h": float("nan"), "median_h": float("nan"), "p95_h": float("nan"),
                "max_h": float("nan"), "n_censored": 0}
    dep = _events_in_window(events, window, "vessel_departure")
    served = dep.set_index("entity_id").wait_h.to_dict() if len(dep) and "wait_h" in dep.columns else {}
    arr_by_id = arrivals.set_index("entity_id").t.to_dict()
    waits: list[float] = []
    censored = 0
    for vid, ta in arr_by_id.items():
        if vid in served:
            waits.append(float(served[vid]))
        else:
            waits.append(window.t1 - ta)  # still waiting/diverted at horizon (A-26)
            censored += 1
    s = pd.Series(waits)
    return {"mean_h": float(s.mean()), "median_h": float(s.median()),
            "p95_h": _safe_quantile(s, 0.95), "max_h": float(s.max()), "n_censored": censored}


def turnaround_and_service(events: pd.DataFrame, intervals: pd.DataFrame, window: Window) -> dict[str, float]:
    """Turnaround = departure - arrival; service = service_end - service_start.

    berth_productivity = moves per berth-hour.
    """
    if events.empty:
        return {"turnaround_mean_h": float("nan"), "service_mean_h": float("nan"),
                "berth_productivity_tph": float("nan")}
    dep = _events_in_window(events, window, "vessel_departure")
    arr = (_events_in_window(events, Window(t0=-1e9, t1=1e18), "vessel_arrival")
           .set_index("entity_id").t.to_dict())
    dep_ids = dep["entity_id"].astype(str)
    tans = (dep.t.astype(float) - dep_ids.map(arr).fillna(dep.t.astype(float))).tolist()
    # service_h rides on vessel_departure: it closes unberthing_h after the crane work, so export
    # cutoff / customs waits that delay the departure (turnaround) do not inflate the service KPI.
    svcs = []
    if not dep.empty and "service_h" in dep.columns and dep["service_h"].notna().any():
        svcs = [float(v) for v in dep["service_h"] if pd.notna(v)]
    else:  # fallback: event timestamps (legacy logs without the field)
        svc = _events_in_window(events, window, "service_end").set_index("entity_id").t.to_dict()
        svc_start = _events_in_window(events, Window(t0=-1e9, t1=1e18), "service_start").set_index(
            "entity_id").t.to_dict()
        svcs = [svc[v] - svc_start[v] for v in svc if v in svc_start]
    moves = len(_events_in_window(events, window, "qc_move"))
    # berth-hours: occupancy = departure - berth_start
    berth_starts = _events_in_window(events, Window(t0=-1e9, t1=1e18), "berth_start").set_index(
        "entity_id").t.to_dict()
    occ = float((dep.t.astype(float)
                 - dep_ids.map(berth_starts).fillna(dep.t.astype(float))).sum())
    prod = moves / occ if occ > 0 else float("nan")
    return {"turnaround_mean_h": float(pd.Series(tans).mean()) if tans else float("nan"),
            "service_mean_h": float(pd.Series(svcs).mean()) if svcs else float("nan"),
            "berth_productivity_tph": float(prod)}


def berth_utilization(events: pd.DataFrame, intervals: pd.DataFrame, window: Window) -> dict[str, float]:
    """Per berth + mean + by vessel class: occupied time / available time.

    Available time excludes closure and planned maintenance.
    """
    out: dict[str, float] = {}
    if intervals.empty:
        return out
    berth_ids = sorted(intervals[intervals.state.isin(["idle", "occupied", "available", "working"])]
                       .entity_id.unique().tolist())
    berths = [eid for eid in berth_ids if eid.startswith("B")]  # berth ids by convention (config ids)
    vals: list[float] = []
    for bid in berths:
        rows = intervals[intervals.entity_id == bid]
        occ = rows[rows.state.isin(["occupied", "working"])]
        span = max(0.0, min(window.t1, rows.t1.max() if len(rows) else window.t1) - window.t0)
        u = (occ.t1.clip(upper=window.t1).sub(occ.t0.clip(lower=window.t0)).clip(lower=0).sum()
             / span) if span > 0 \
            else float("nan")
        out[f"berth_utilization_{bid}"] = float(u) if u == u else float("nan")
        vals.append(out[f"berth_utilization_{bid}"])
    finite = [v for v in vals if v == v]
    out["berth_utilization_mean"] = float(pd.Series(finite).mean()) if finite else float("nan")
    return out


def anchorage_queue(events: pd.DataFrame, intervals: pd.DataFrame, window: Window) -> dict[str, float]:
    """Time series of vessels waiting plus peak and mean.

    Also reports diverted/omitted counts, late departures, and schedule adherence.
    """
    if events.empty:
        return {"peak": 0.0, "mean": float("nan"), "n_diverted": 0}
    arrivals = _events_in_window(events, window, "vessel_arrival")
    starts = _events_in_window(events, Window(t0=-1e9, t1=1e18), "berth_start").set_index(
        "entity_id").t.to_dict()
    waiting: list[float] = []
    peak = 0
    # Sweep once instead of rescanning every vessel at every hour: build +1/-1 delta events
    # (arrival, berth start) and accumulate over the integer-hour grid.
    hours = list(range(int(max(window.t0, 0)), int(window.t1) + 1))
    if hours:
        deltas: dict[int, int] = {}
        for vid, ta in arrivals.set_index("entity_id").t.items():
            h = int(math.ceil(float(ta)))
            deltas[h] = deltas.get(h, 0) + 1
            ts = starts.get(vid)
            if ts is not None:
                h2 = int(math.ceil(float(ts)))
                deltas[h2] = deltas.get(h2, 0) - 1
        level = sum(d for h, d in deltas.items() if h < hours[0])  # vessels in at/before window start
        for h in hours:
            level += deltas.get(h, 0)
            waiting.append(float(level))
            peak = max(peak, level)
    diverted = len(_events_in_window(events, window, "vessel_diverted"))
    return {"peak": float(peak), "mean": float(pd.Series(waiting).mean()) if waiting else float("nan"),
            "n_diverted": diverted}


# --- registered flat KPIs ---------------------------------------------------------------
@register_kpi(KPIDefinition("vessel_wait_mean_h", "h", "vessel", "vessel_arrival, berth_start",
                            "mean(berth_start - arrival) over arrivals in window", False))
def _vessel_wait_mean(events: pd.DataFrame, intervals: pd.DataFrame, window: Window) -> float:
    """Mean waiting time."""
    return vessel_wait_stats(events, intervals, window)["mean_h"]


@register_kpi(KPIDefinition("vessel_wait_median_h", "h", "vessel", "vessel_arrival, berth_start",
                            "median waiting time", False))
def _vessel_wait_median(events: pd.DataFrame, intervals: pd.DataFrame, window: Window) -> float:
    """Median waiting time."""
    return vessel_wait_stats(events, intervals, window)["median_h"]


@register_kpi(KPIDefinition("vessel_wait_p95_h", "h", "vessel", "vessel_arrival, berth_start",
                            "95th-percentile waiting time", False))
def _vessel_wait_p95(events: pd.DataFrame, intervals: pd.DataFrame, window: Window) -> float:
    """P95 waiting time."""
    return vessel_wait_stats(events, intervals, window)["p95_h"]


@register_kpi(KPIDefinition("vessel_wait_max_h", "h", "vessel", "vessel_arrival, berth_start",
                            "maximum waiting time", False))
def _vessel_wait_max(events: pd.DataFrame, intervals: pd.DataFrame, window: Window) -> float:
    """Max waiting time."""
    return vessel_wait_stats(events, intervals, window)["max_h"]


@register_kpi(KPIDefinition("vessel_service_mean_h", "h", "vessel", "service_start, service_end",
                            "mean(service_end - service_start)", False))
def _vessel_service_mean(events: pd.DataFrame, intervals: pd.DataFrame, window: Window) -> float:
    """Mean quay service time."""
    return turnaround_and_service(events, intervals, window)["service_mean_h"]


@register_kpi(KPIDefinition("vessel_turnaround_mean_h", "h", "vessel", "vessel_arrival, vessel_departure",
                            "mean(departure - arrival)", False))
def _vessel_turnaround_mean(events: pd.DataFrame, intervals: pd.DataFrame, window: Window) -> float:
    """Mean turnaround time."""
    return turnaround_and_service(events, intervals, window)["turnaround_mean_h"]


@register_kpi(KPIDefinition("berth_utilization_mean", "ratio", "vessel", "berth state intervals",
                            "mean occupancy/available across berths", None, in_unit_interval=True))
def _berth_utilization_mean(events: pd.DataFrame, intervals: pd.DataFrame, window: Window) -> float:
    """Mean berth utilisation."""
    return berth_utilization(events, intervals, window)["berth_utilization_mean"]
