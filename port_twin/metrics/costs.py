"""Economic model (legacy surface, kept per the build guide §8; the live model is metrics.economics)."""
from __future__ import annotations

from typing import Any

import numpy as np

from port_twin.config.schema import CostsCfg
from port_twin.metrics.economics import handled_teu_in_window

CostConfig = CostsCfg  # the schema model is the canonical "cost config" (docstring name kept)


class CostModel:
    """Convert KPIs/events into money.

    Components (all in the same currency): vessel_waiting (hours waited * class rate),
    truck_waiting, equipment_operating (hourly_cost * busy hours), labor, energy
    (per move), revenue (throughput TEU * revenue_per_teu), capex_annualised (added berths)."""

    def __init__(self, cfg: CostConfig):
        """Store cost factors; delegates the detailed component math to metrics.economics.CostModel."""
        from port_twin.metrics.economics import CostModel as LiveCostModel

        self.cfg = cfg
        self._live = LiveCostModel(cfg)

    def compute(self, events, intervals, data, kpis: dict, horizon_h: float, extra_berths: int = 0) -> dict:
        """Return dict {component: value, 'total_cost', 'revenue', 'net'}. Invariant:
        total_cost == sum of cost components (test it)."""
        from port_twin.metrics.kpis.base import Window

        window = Window(t0=0.0, t1=float(horizon_h))
        live = self._live.compute(events, intervals, kpis, window)
        capex_annualised = extra_berths * float(self.cfg.capex.get("berth", 0.0)) / max(
            1.0, self.cfg.capex_life_years)
        components = {
            "vessel_waiting": live["cost_vessel_delay"],
            "truck_waiting": live["cost_truck_waiting"],
            "equipment_operating": live["cost_equipment_operating"],
            "labor": live["cost_labor"],
            "energy": live["cost_energy"],
        }
        total = float(sum(components.values()))
        revenue = float(live["revenue"])
        return {**components, "capex_annualised": capex_annualised, "total_cost": total,
                "revenue": revenue, "net": revenue - total}