"""Yard KPIs."""
from __future__ import annotations

from typing import Any

import pandas as pd

from port_twin.metrics.kpis.base import (
    Window,
    _events_in_window,
    _safe_quantile,
    utilization,
)

_EPS = 1e-9  # float tolerance (same convention as the rest of the sim)


def _occupancy_steps(moves: pd.DataFrame, span: tuple[float, float]) -> list[tuple[float, float]]:
    """(t, level) change points of one block's TEU occupancy over ``span``, starting at level 0."""
    t0, t1 = span
    pts: list[tuple[float, float]] = [(t0, 0.0)]
    level = 0.0
    # Zip over plain lists, NOT iterrows: the event frame is wide (~40 object columns) and
    # iterrows materialises a Series per row.
    moves = moves.sort_values("t", kind="stable")
    for t, et, teu in zip(moves["t"].tolist(), moves["event_type"].astype(str).tolist(),
                          moves["teu"].tolist()):
        t = float(t)
        if t < t0 or t >= t1:
            continue
        delta = float(teu) if et == "yard_in" else -float(teu)
        level = max(0.0, level + delta)
        pts.append((t, level))
    pts.append((t1, level))
    return pts


def _time_weighted(pts: list[tuple[float, float]], span: tuple[float, float]) -> tuple[float, float]:
    """(time-weighted mean, peak) of a step function over ``span``."""
    t0, t1 = span
    total = 0.0
    peak = 0.0
    for (ta, la), (tb, _) in zip(pts, pts[1:], strict=False):
        dt = tb - ta
        if dt > 0:
            total += la * dt
            peak = max(peak, la)
    return (total / (t1 - t0) if t1 > t0 else float("nan")), peak


def yard_occupancy(events, intervals, window) -> dict:
    """per block avg/peak occupancy fraction, time above 85%, saturation events ('yard_blocked' count)."""
    t0, t1 = float(window.t0), float(window.t1)
    span = (t0, t1)
    blocked = float(len(_events_in_window(events, window, "yard_blocked")))
    per_block: dict[str, Any] = {}
    if events.empty:
        return {"per_block": per_block, "yard_blocked": blocked}
    in_out = pd.concat([_events_in_window(events, window, et)
                        for et in ("yard_in", "yard_out")], ignore_index=True)
    # block capacity TEU travels on yard_in rows (constant per block).
    ins = _events_in_window(events, Window(t0=-1e9, t1=1e18), "yard_in")
    caps: dict[str, float] = {}
    if not ins.empty and "capacity_teu" in ins.columns:
        caps = {str(b): float(g.capacity_teu.iloc[0]) for b, g in ins.groupby(ins.block_id.astype(str))}
    for bid in sorted(set(caps) | {str(b) for b in in_out.block_id.astype(str)} if not in_out.empty
                      else set(caps)):
        cap = caps.get(bid)
        group = in_out[in_out.block_id.astype(str) == bid] if not in_out.empty else in_out
        pts = _occupancy_steps(group, span)
        mean_teu, peak_teu = _time_weighted(pts, span)
        above = sum(dt for (ta, la), (tb, _) in zip(pts, pts[1:], strict=False)
                    if (dt := tb - ta) > 0 and cap and la / cap > 0.85)
        per_block[bid] = {
            "mean": (mean_teu / cap) if cap else float("nan"),
            "peak": (peak_teu / cap) if cap else float("nan"),
            "mean_teu": mean_teu,
            "peak_teu": peak_teu,
            "frac_above_85": (above / (t1 - t0)) if t1 > t0 else float("nan"),
        }
    return {"per_block": per_block, "yard_blocked": blocked}


def dwell_times(events, intervals, window, meta: pd.DataFrame | None = None) -> dict:
    """mean/p95 by flow and cargo type; right-censored containers excluded and counted (A-26).

    ``meta`` (optional): container table with columns container_id/flow/cargo_type for the groupings;
    without it only the overall statistics are reported. Right-censored = in the yard at the horizon
    (yard_in without a matching yard_out): excluded from dwell, counted as ``n_censored``.
    """
    empty = {"mean_h": float("nan"), "p95_h": float("nan"), "n_censored": 0.0,
             "by_flow": {}, "by_cargo": {}}
    if events.empty or "container_id" not in events.columns:
        return empty
    tin_all = _events_in_window(events, Window(t0=-1e9, t1=1e18), "yard_in")
    if tin_all.empty:
        return empty
    tin = tin_all.set_index(tin_all.container_id.astype(str)).t.to_dict()
    tout = _events_in_window(events, window, "yard_out")
    tout_by_cid = (tout.set_index(tout.container_id.astype(str)).t
                   if not tout.empty and "container_id" in tout.columns else pd.Series(dtype=float))
    dwells: dict[str, float] = {}
    censored = 0
    for cid, t_in in tin.items():
        if cid not in tout_by_cid.index:
            censored += 1  # still in the yard at the horizon: right-censored (A-26)
            continue
        t_out = float(tout_by_cid[cid])
        if t_out >= float(window.t0) - _EPS:
            dwells[cid] = max(0.0, t_out - float(t_in))
    series = pd.Series(dwells, dtype=float)
    out = {"mean_h": float(series.mean()) if not series.empty else float("nan"),
           "p95_h": float(_safe_quantile(series, 0.95)), "n_censored": float(censored),
           "by_flow": {}, "by_cargo": {}}
    if meta is not None and not meta.empty and "container_id" in meta.columns:
        m = meta.set_index(meta.container_id.astype(str))
        by_flow: dict[str, list[float]] = {}
        by_cargo: dict[str, list[float]] = {}
        for cid, val in dwells.items():
            if cid in m.index:
                row = m.loc[cid]
                by_flow.setdefault(str(row.get("flow", "unknown")), []).append(val)
                by_cargo.setdefault(str(row.get("cargo_type", "unknown")), []).append(val)
        out["by_flow"] = {k: {"mean_h": float(pd.Series(v).mean()),
                              "p95_h": float(_safe_quantile(pd.Series(v), 0.95)), "n": len(v)}
                          for k, v in sorted(by_flow.items())}
        out["by_cargo"] = {k: {"mean_h": float(pd.Series(v).mean()),
                               "p95_h": float(_safe_quantile(pd.Series(v), 0.95)), "n": len(v)}
                           for k, v in sorted(by_cargo.items())}
    return out


def rehandles_and_rtg(events, intervals, window) -> dict:
    """shuffle ratio = rehandles/moves; RTG utilisation and queue; reefer slot utilisation.

    Reefer slot utilisation needs the yard block specs (slots are not event fields); reported NaN here
    and computed where the config is available (Phase 7 aggregate).
    """
    reh = float(len(_events_in_window(events, window, "rehandle")))
    moves = (float(len(_events_in_window(events, window, "yard_in")))
             + float(len(_events_in_window(events, window, "yard_out"))))
    rtg_ids = sorted(str(eid) for eid in (intervals.entity_id.unique() if not intervals.empty else [])
                     if str(eid).startswith("RTG"))
    rtg_util = utilization(intervals, rtg_ids, ("working",), window) if rtg_ids else float("nan")
    return {"shuffle_ratio": (reh / moves) if moves else float("nan"),
            "n_rehandles": reh, "n_moves": moves,
            "rtg_utilization": rtg_util, "reefer_slot_utilization": float("nan")}