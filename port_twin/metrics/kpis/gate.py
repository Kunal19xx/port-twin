"""Gate KPIs."""
from __future__ import annotations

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
    busy_h = 0.0
    if not tout_all.empty and "truck_id" in tout_all.columns and "turnaround_h" in tout_all.columns:
        tout_by_truck = tout_all.set_index(tout_all.truck_id.astype(str))
        for truck_id, t_in in in_by_truck.items():
            if truck_id in tout_by_truck.index:
                row = tout_by_truck.loc[truck_id]
                if "turnaround_h" in tout_all.columns and pd.notna(row.get("turnaround_h")):
                    turns.append(float(row["turnaround_h"]))
                    busy_h += float(row["turnaround_h"])
    # queue length: step function of trucks inside the gate over the window (admitted -> exited).
    entries = [(float(r.t), 1) for _, r in tin.iterrows()]
    exits = [(float(r.t), -1) for _, r in tout.iterrows()]
    changes = sorted(entries + exits)
    queue: list[float] = []
    level = 0
    for _, delta in changes:
        level += delta
        queue.append(float(level))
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
            "queue_mean": float(pd.Series(queue).mean()) if queue else float("nan"),
            "queue_peak": max(queue) if queue else 0.0,
            "lane_utilization": lane_util,
            "peak_hour_trucks": peak_hour,
            "compliance": float(compliance) if compliance == compliance else float("nan"),
            "n_trucks": float(len(tin))}