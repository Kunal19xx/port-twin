"""Economic model. Gist §6 Economics. A-22."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from port_twin.config.schema import CostsCfg
from port_twin.metrics.kpis.base import Window, _events_in_window


def handled_teu_in_window(events: pd.DataFrame, window: Window) -> float:
    """TEU handled at quay (qc_move) + rail (train_departure) inside the window."""
    qc = _events_in_window(events, window, "qc_move")
    rail = _events_in_window(events, window, "train_departure")
    teu = float(qc.teu.astype(float).sum()) if not qc.empty else 0.0
    teu += float(rail.teu.astype(float).sum()) if not rail.empty else 0.0
    return teu


class CostModel:
    """Money from the event log/intervals (no simulation hooks).

    Cost components carry the ``cost_`` prefix so ``total_cost == sum(cost_*)`` is testable; revenue
    and margin are reported alongside but are not cost components.
    """

    def __init__(self, cfg: CostsCfg) -> None:
        """Store the cost factors (A-22); no randomness, safe to build per replication."""
        self.cfg = cfg

    def compute(self, events, intervals, kpis: dict, window, topology_delta: dict | None = None) -> dict:
        """Components: vessel_delay, truck_waiting, equipment_operating, labor (incl. overtime premium), energy,
        fuel_and_carbon, penalties, lost_revenue (vs baseline throughput if supplied); revenue; margin.
        Invariant: total_cost == sum(components) (tested)."""
        cfg = self.cfg
        span = max(0.0, window.t1 - window.t0)

        # vessel delay: wait_h x per-class rate (class joined from vessel_arrival by entity_id)
        arr = _events_in_window(events, window, "vessel_arrival")
        cls_of = {str(r.entity_id): str(r.vessel_class) for r in arr.itertuples()} if not arr.empty else {}
        dep = _events_in_window(events, window, "vessel_departure")
        div = _events_in_window(events, window, "vessel_diverted")
        vessel_delay = 0.0
        penalties = 0.0
        if not dep.empty:
            for r in dep.itertuples():
                wait = float(getattr(r, "wait_h", 0.0) or 0.0)
                vessel_delay += wait * float(cfg.vessel_waiting_cost_per_h.get(cls_of.get(
                    str(r.entity_id), ""), 0.0))
                if cfg.penalty_threshold_h > 0 and wait > cfg.penalty_threshold_h:
                    penalties += (wait - cfg.penalty_threshold_h) * cfg.penalty_per_vessel_delay_h
        if not div.empty:  # diverted vessels still waited before diversion (A-25)
            for r in div.itertuples():
                wait = float(getattr(r, "wait_h", 0.0) or 0.0)
                vessel_delay += wait * float(cfg.vessel_waiting_cost_per_h.get(cls_of.get(
                    str(r.entity_id), ""), 0.0))

        # truck waiting
        truck = _events_in_window(events, window, "truck_gate_in")
        truck_wait = float(truck.wait_h.astype(float).sum()) * cfg.truck_waiting_cost_per_h \
            if not truck.empty else 0.0

        # equipment operating: working time per equipment kind x hourly cost
        equip = 0.0
        if not intervals.empty:
            sub = intervals[(intervals.t1 > window.t0) & (intervals.t0 < window.t1)]
            for prefix, cost in cfg.equipment_hourly_cost.items():
                ids = [eid for eid in sub.entity_id.unique() if str(eid).startswith(prefix)]
                if not ids:
                    continue
                busy = sub[sub.entity_id.isin(ids) & (sub.state.astype(str) == "working")]
                if busy.empty:
                    continue
                hours = float(np.clip(busy.t1.to_numpy(), None, window.t1).sum()
                              - np.clip(busy.t0.to_numpy(), window.t0, None).sum())
                equip += max(0.0, hours) * float(cost)

        # labor: planned headcount cost + overtime premium hours from the labor KPIs
        labor = 0.0
        for key, value in (kpis or {}).items():
            if not key.startswith("labor_overtime_h_"):
                continue
            ot_raw = float(value) if value is not None else 0.0
            ot_h = ot_raw if np.isfinite(ot_raw) else 0.0
            role = key[len("labor_overtime_h_"):]
            labor += ot_h * float(cfg.labor_cost_per_h.get(role, 0.0)) \
                * (cfg.overtime_premium - 1.0)  # premium surcharge on top of the base rate
        # (base labor pay is an availability cost of the plan, charged separately below)
        labor_base = 0.0
        try:
            from port_twin.metrics.kpis.labor import _planned_headcount

            planned_map = _planned_headcount(events, window)
        except Exception:
            planned_map = {}
        for role, planned in planned_map.items():
            labor_base += planned * span * float(cfg.labor_cost_per_h.get(role, 0.0))
        labor += labor_base

        # energy + fuel/carbon
        energy = float(len(_events_in_window(events, window, "qc_move"))) * cfg.energy_cost_per_move
        from port_twin.metrics.kpis.environment import emissions

        env = emissions(events, intervals, window, self._cfg_with_labor())
        fuel_carbon = float(env.get("fuel_cost", 0.0)) + float(env.get("co2_cost", 0.0))

        # lost revenue vs a supplied baseline throughput
        teu = handled_teu_in_window(events, window)
        baseline_teu = (kpis or {}).get("baseline_throughput_teu")
        lost_revenue = 0.0
        if baseline_teu is not None:
            lost_revenue = max(0.0, float(baseline_teu) - teu) * cfg.revenue_per_teu

        components = {
            "cost_vessel_delay": vessel_delay,
            "cost_truck_waiting": truck_wait,
            "cost_equipment_operating": equip,
            "cost_labor": labor,
            "cost_energy": energy,
            "cost_fuel_and_carbon": fuel_carbon,
            "cost_penalties": penalties,
            "cost_lost_revenue": lost_revenue,
        }
        total = float(sum(components.values()))
        revenue = teu * cfg.revenue_per_teu
        return {**components, "total_cost": total, "revenue": revenue,
                "margin": revenue - total, "throughput_teu": teu}

    def _cfg_with_labor(self) -> Any:
        """CostsCfg is what emissions() needs; return it unchanged (kept as a seam for tests)."""
        return _CfgShim(self.cfg)


class _CfgShim:
    """Minimal view exposing ``costs`` for the environment KPI module."""

    def __init__(self, costs: CostsCfg) -> None:
        self.costs = costs