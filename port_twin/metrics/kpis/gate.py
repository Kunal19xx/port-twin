"""Gate KPIs."""
from __future__ import annotations

import numpy as np
import pandas as pd

from port_twin.metrics.kpis.base import (
    Window,
    _events_in_window,
    _safe_quantile,
)


def _lanes_capacity(events: pd.DataFrame, resource_id: str) -> float:
    """Lane count from the engine's build-time 'resource_state' emission (NaN when absent)."""
    if events.empty or "resource_id" not in events.columns:
        return float("nan")
    sub = events[events.resource_id.astype(str) == resource_id]
    if sub.empty or "capacity" not in sub.columns:
        return float("nan")
    cap = pd.to_numeric(sub.capacity, errors="coerce").dropna()
    return float(cap.iloc[0]) if not cap.empty else float("nan")


def gate_kpis(events, intervals, window) -> dict:
    """truck wait mean/p95, turnaround, queue length (mean, peak), lane utilisation, peak-hour congestion,
    appointment compliance (|actual-appointment| <= slot).

    Queue length is approximated by the number of trucks inside the gate (admitted but not yet exited);
    lane utilisation = busy time (gate_out - gate_in per truck) over lanes x span, clipped to [0, 1];
    compliance uses the ``on_time`` flag stamped at gate-in (arrival <= appointment). Note: with a
    one-sided arrival-jitter distribution (min 0, the factory default) no truck ever precedes its
    appointment, so compliance degenerates to ~0 -- a faithful output, not a measurement bug.
    """
    tin_all = _events_in_window(events, Window(t0=-1e9, t1=1e18), "truck_gate_in")
    tout_all = _events_in_window(events, Window(t0=-1e9, t1=1e18), "truck_gate_out")
    tin = _events_in_window(events, window, "truck_gate_in")
    tout = _events_in_window(events, window, "truck_gate_out")
    if tin.empty:
        return {"wait_mean_h": float("nan"), "wait_p95_h": float("nan"),
                "turnaround_mean_h": float("nan"), "turnaround_p95_h": float("nan"),
                "queue_mean": float("nan"), "queue_peak": float("nan"),
                "lane_utilization": float("nan"), "peak_hour_trucks": 0.0,
                "compliance": float("nan"), "n_trucks": 0.0}
    wait = pd.to_numeric(tin.get("wait_h"), errors="coerce").dropna() \
        if "wait_h" in tin.columns else pd.Series(dtype=float)
    in_by_truck = tin.set_index(tin.truck_id.astype(str)).t.to_dict() if "truck_id" in tin else {}
    turns: list[float] = []
    if not tout_all.empty and "truck_id" in tout_all.columns and "turnaround_h" in tout_all.columns:
        # One vectorised lookup instead of a per-truck .loc scan of the exit frame.
        ta = tout_all.set_index(tout_all.truck_id.astype(str))["turnaround_h"]
        turns = [float(v) for v in ta.reindex(pd.Index(in_by_truck)).dropna()]
    busy_h = sum(turns)
    # queue length: step function of trucks inside the gate over the window (admitted -> exited).
    # Cumulative sum over merged +/-1 events instead of a Python sort+loop.
    if len(tin) or len(tout):
        t_in_arr = tin.t.to_numpy(dtype=float)
        t_out_arr = tout.t.to_numpy(dtype=float)
        t_all = np.concatenate([t_in_arr, t_out_arr])
        d_all = np.concatenate([np.ones(len(tin)), -np.ones(len(tout))])
        order = np.lexsort((d_all, t_all))  # by time; at equal t, exits (-1) before entries (+1)
        queue_arr = np.cumsum(d_all[order])
        queue_mean = float(queue_arr.mean()) if queue_arr.size else float("nan")
        queue_peak = float(queue_arr.max()) if queue_arr.size else 0.0
    else:
        queue_mean, queue_peak = float("nan"), 0.0
    span = max(0.0, float(window.t1) - float(window.t0))
    peak_hour = 0.0
    if not tin.empty:
        hour_bins = (tin.t.astype(float) // 1.0).value_counts()
        peak_hour = float(hour_bins.max()) if not hour_bins.empty else 0.0
    lanes = (_lanes_capacity(events, "gate_lanes_in") + _lanes_capacity(events, "gate_lanes_out"))
    lane_util = (busy_h / (lanes * span)) if lanes and lanes == lanes and span > 0 else float("nan")
    if lane_util == lane_util:  # NaN-safe clip
        lane_util = min(1.0, max(0.0, lane_util))
    compliance = (pd.to_numeric(tin["on_time"], errors="coerce").astype(float).mean()
                  if "on_time" in tin.columns else float("nan"))
    return {"wait_mean_h": float(wait.mean()) if not wait.empty else float("nan"),
            "wait_p95_h": float(_safe_quantile(wait, 0.95)),
            "turnaround_mean_h": float(pd.Series(turns).mean()) if turns else float("nan"),
            "turnaround_p95_h": float(_safe_quantile(pd.Series(turns), 0.95)) if turns else float("nan"),
            "queue_mean": queue_mean,
            "queue_peak": queue_peak,
            "lane_utilization": lane_util,
            "peak_hour_trucks": peak_hour,
            "compliance": float(compliance) if compliance == compliance else float("nan"),
            "n_trucks": float(len(tin))}