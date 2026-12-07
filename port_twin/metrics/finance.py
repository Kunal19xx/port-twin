"""Investment appraisal for infrastructure scenarios. Gist §6 (capex, payback, NPV, cost/TEU)."""
from __future__ import annotations

import math
from typing import Any


def annualized_cost(capex: float, life_years: float, discount_rate: float) -> float:
    """Capital recovery factor: capex * r / (1 - (1+r)^-n); r=0 => capex/n."""
    if capex <= 0 or life_years <= 0:
        return 0.0
    if discount_rate <= 0:
        return capex / life_years
    r = float(discount_rate)
    return capex * r / (1.0 - (1.0 + r) ** (-life_years))


def npv(annual_delta_margin: float, capex: float, discount_rate: float, years: float) -> float:
    """-capex + sum of discounted constant annual benefits."""
    if years <= 0:
        return -float(capex)
    r = float(discount_rate)
    if r <= 0:
        return -capex + annual_delta_margin * years
    total = sum(annual_delta_margin / (1.0 + r) ** y for y in range(1, int(years) + 1))
    return -capex + total


def payback_years(capex: float, annual_delta_margin: float) -> float:
    """capex/delta; inf if delta <= 0."""
    if annual_delta_margin <= 0:
        return math.inf
    return capex / annual_delta_margin


def scenario_capex(cfg_base, cfg_scn) -> float:
    """Capex implied by the config diff (added berths/cranes/blocks/lanes) priced from ``costs.capex``.

    Diffs topology counts between the two configs: berths added, cranes added on shared/new berths,
    yard blocks added, gate lanes added; each priced at ``costs.capex[<item>]`` (missing key = 0).
    """
    capex_cfg: dict = dict(cfg_scn.costs.capex or {})

    def counts(cfg: Any) -> dict[str, float]:
        topo = cfg.topology
        berths = {b.id: b for b in topo.berths}
        return {
            "berth": float(len(berths)),
            "quay_crane": float(sum(int(b.cranes) for b in topo.berths)),
            "yard_block": float(len(topo.yard_blocks)),
            "gate_lane": float(topo.gate.lanes_in + topo.gate.lanes_out),
        }

    base, scn = counts(cfg_base), counts(cfg_scn)
    total = 0.0
    for item in base:
        delta = scn.get(item, 0.0) - base.get(item, 0.0)
        if delta > 0:
            total += delta * float(capex_cfg.get(item, 0.0))
    return total