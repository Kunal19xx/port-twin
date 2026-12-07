"""Environmental KPIs (optional, A-23)."""
from __future__ import annotations

from typing import Any

import pandas as pd

from port_twin.metrics.kpis.base import _events_in_window


def emissions(events, intervals, window, cfg) -> dict:
    """fuel/energy use, CO2 per TEU, vessel idling emissions at anchorage (cfg.costs fuel/emission factors).

    Anchorage idling: a waiting vessel burns ``fuel_at_anchor_t_per_h[vessel_class]`` tonnes/h for its
    wait time (vessel_departure.wait_h joined to vessel_arrival for the class). Yard equipment energy
    is not modelled in physical units (A-23 optional scope); the energy line reports moves handled.
    """
    costs = cfg.costs
    qc = _events_in_window(events, window, "qc_move")
    rail = _events_in_window(events, window, "train_departure")
    teu = float(qc.teu.astype(float).sum()) if not qc.empty else 0.0
    teu += float(rail.teu.astype(float).sum()) if not rail.empty else 0.0

    # anchorage idling fuel: waiting time x per-class burn rate
    arr = _events_in_window(events, window, "vessel_arrival")
    cls_of = {str(r.entity_id): str(r.vessel_class) for r in arr.itertuples()} if not arr.empty else {}
    dep = _events_in_window(events, window, "vessel_departure")
    rates: dict = dict(costs.fuel_at_anchor_t_per_h or {})
    fuel_t = 0.0
    if not dep.empty:
        for r in dep.itertuples():
            wait = float(getattr(r, "wait_h", 0.0) or 0.0)
            rate = rates.get(cls_of.get(str(r.entity_id), ""), 0.0)
            fuel_t += wait * rate
    co2_t = fuel_t * float(costs.co2_t_per_t_fuel)
    out: dict[str, Any] = {
        "vessel_idling_fuel_t": fuel_t,
        "fuel_cost": fuel_t * float(costs.fuel_price_per_t),
        "co2_t": co2_t,
        "co2_cost": co2_t * float(costs.co2_price_per_t),
        "energy_moves": float(len(qc)),
        "co2_per_teu": (co2_t / teu) if teu > 0 else float("nan"),
        "fuel_per_teu": (fuel_t / teu) if teu > 0 else float("nan"),
    }
    return out