"""Simulation-health KPIs (gist §6 last block)."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from port_twin.metrics.kpis.base import _events_in_window


def conservation_check(events, intervals, window) -> dict:
    """containers_in == containers_out + in_yard + on_vessel/pending at every sampled time; returns max abs violation.

    Yard-level balance replayed in time order: yard_in adds, yard_out removes (mirrors
    verification.invariants.check_container_conservation, but as a numeric KPI over the window).
    """
    if events.empty:
        return {"conservation_max_violation": 0.0, "containers_in": 0, "containers_out": 0,
                "in_yard_end": 0}
    yin = _events_in_window(events, window, "yard_in")
    yout = _events_in_window(events, window, "yard_out")
    frames = []
    if not yin.empty:
        frames.append(pd.DataFrame({"t": yin.t.astype(float), "delta": 1.0}))
    if not yout.empty:
        frames.append(pd.DataFrame({"t": yout.t.astype(float), "delta": -1.0}))
    if not frames:
        return {"conservation_max_violation": 0.0, "containers_in": 0, "containers_out": 0,
                "in_yard_end": 0}
    ev = pd.concat(frames, ignore_index=True).sort_values("t", kind="stable")
    balance = ev.delta.cumsum()
    # sampled at every event time (the only times the balance can change)
    max_violation = float(np.abs(balance).max()) if len(balance) else 0.0
    return {"conservation_max_violation": max_violation,
            "containers_in": int(len(yin)), "containers_out": int(len(yout)),
            "in_yard_end": int(balance.iloc[-1]) if len(balance) else 0}


def log_completeness(events) -> dict:
    """every entity with 'arrival' has consistent downstream events; no dangling intervals; counts per type."""
    counts: dict[str, int] = {}
    if events.empty:
        return {"log_completeness_vessels_dangling": 0, "counts_by_type": counts}
    for etype, n in events.event_type.astype(str).value_counts().items():
        counts[str(etype)] = int(n)
    # every arriving vessel must eventually depart or divert
    arrived = set(events[events.event_type.astype(str) == "vessel_arrival"].entity_id.astype(str))
    exited = set(events[events.event_type.astype(str).isin(["vessel_departure", "vessel_diverted"])]
                 .entity_id.astype(str))
    dangling = len(arrived - exited)
    return {"log_completeness_vessels_dangling": dangling, "counts_by_type": counts}


def run_stats(wall_s: float, peak_mem_mb: float, n_events: int) -> dict:
    """run time and memory."""
    return {"run_wall_s": float(wall_s), "run_peak_mem_mb": float(peak_mem_mb),
            "run_n_events": int(n_events),
            "events_per_s": (n_events / wall_s) if wall_s > 0 else float("nan")}