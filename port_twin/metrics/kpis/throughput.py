"""Terminal throughput KPIs."""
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


def _q_mean(qty: Any) -> float:
    """Mean of a ``float | DistSpec`` quantity (config schema); 0.0 when unresolvable."""
    if isinstance(qty, (int, float)):
        return float(qty)
    try:
        from port_twin.distributions.factory import build_distribution

        return float(build_distribution(qty).mean())
    except Exception:  # unknown family / bad params - KPI degrades, never crashes the run
        return 0.0


def _handled_teu(events: pd.DataFrame, window: Window) -> pd.DataFrame:
    """Rows contributing TEU: quay crane moves (vessel work) + train departures (rail work).

    Gate truck moves carry no teu field in the vocabulary (A-12); documented in LIMITATIONS.
    """
    qc = _events_in_window(events, window, "qc_move")
    rail = _events_in_window(events, window, "train_departure")
    frames = []
    if not qc.empty:
        f = qc[["t"]].copy()
        f["teu"] = qc.teu.astype(float)
        f["flow"] = qc.move_type.astype(str)
        frames.append(f)
    if not rail.empty:
        f = rail[["t"]].copy()
        f["teu"] = rail.teu.astype(float)
        f["flow"] = "rail"
        frames.append(f)
    if not frames:
        return pd.DataFrame(columns=["t", "teu", "flow"])
    return pd.concat(frames, ignore_index=True)


def design_capacity_teu_per_day(cfg: Any) -> float:
    """Design throughput: every crane of every berth working 24/7 at its mean move time, 2 TEU/move."""
    topo = cfg.topology
    move_min = _q_mean(cfg.service.quay_crane_move_time_min)
    if move_min <= 0:
        return 0.0
    cranes = sum(int(b.cranes) for b in topo.berths)
    if cranes <= 0:
        return 0.0
    return cranes * (60.0 / move_min) * 24.0 * 2.0


def _backlog_containers(events: pd.DataFrame, window: Window, cfg: Any) -> int:
    """Containers whose yard dwell exceeded the target dwell for their flow.

    The log does not label a container's flow, so the target is the mean of the three flow dwell
    targets (import/export/transshipment); censored containers (still in yard at window end) count
    once their elapsed dwell already exceeds the target (A-26: flagged, not dropped).
    """
    try:
        target = np.mean([_q_mean(cfg.demand.import_dwell_h), _q_mean(cfg.demand.export_dwell_h),
                          _q_mean(cfg.demand.transshipment_dwell_h)])
    except Exception:
        return 0
    if target <= 0:
        return 0
    yin_all = _events_in_window(events, window, "yard_in")
    # A short run may emit no container-level events at all -> the log then lacks the extra columns.
    yin = (yin_all.set_index("container_id").t.astype(float)
           if not yin_all.empty and "container_id" in yin_all.columns else pd.Series(dtype=float))
    yout = _events_in_window(events, window, "yard_out")
    t_out = (yout.groupby("container_id").t.min().astype(float)
             if not yout.empty and "container_id" in yout.columns else pd.Series(dtype=float))
    exceeded = 0
    for cid, t_in in yin.items():
        dwell = float(t_out.get(cid, window.t1)) - float(t_in)  # censored: elapsed so far
        if dwell > target:
            exceeded += 1
    return exceeded


@register_kpi(KPIDefinition(
    "throughput_kpis", "TEU/day", "throughput", "qc_move, train_departure, yard_in, yard_out",
    "TEU/day = handled TEU (quay moves + rail departures) / days; backlog = containers beyond target dwell.",
))
def throughput(events: pd.DataFrame, intervals: pd.DataFrame, window: Window, cfg: Any = None) -> dict:
    """TEU/day, /week, annualised; by flow; throughput vs design capacity (cfg-derived); backlog = containers
    waiting beyond target time."""
    span_h = window.t1 - window.t0
    if span_h <= 0:
        return {"throughput_teu_per_day": float("nan")}
    teu = _handled_teu(events, window)
    total = float(teu.teu.sum()) if not teu.empty else 0.0
    per_day = total / (span_h / 24.0)
    out: dict[str, Any] = {
        "throughput_teu_per_day": per_day,
        "throughput_teu_per_week": per_day * 7.0,
        "throughput_teu_annualised": per_day * 365.0,
    }
    if not teu.empty:
        days = span_h / 24.0
        for flow, group in teu.groupby("flow"):
            out[f"throughput_teu_per_day_{flow}"] = float(group.teu.sum()) / days
    design = design_capacity_teu_per_day(cfg) if cfg is not None else 0.0
    out["throughput_vs_design_ratio"] = (per_day / design) if design > 0 else float("nan")
    out["backlog_containers_beyond_target"] = _backlog_containers(events, window, cfg) \
        if cfg is not None else float("nan")
    return out