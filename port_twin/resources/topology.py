"""Config -> physical specs and distance matrix. A-10."""
from __future__ import annotations

from typing import Any

from port_twin.config.schema import SimConfig
from port_twin.data.schemas import BerthSpec, EquipmentSpec, YardBlockSpec


def build_berth_specs(cfg: SimConfig) -> list[BerthSpec]:
    """One BerthSpec per ``topology.berths`` entry."""
    return [
        BerthSpec(berth_id=b.id, length_m=b.length_m, depth_m=b.depth_m, x_position_m=b.x_m,
                  max_cranes=b.max_cranes, installed_cranes=b.cranes)
        for b in cfg.topology.berths
    ]


def build_yard_specs(cfg: SimConfig) -> list[YardBlockSpec]:
    """One YardBlockSpec per block; distance to gate/rail computed from coordinates."""
    detour = cfg.topology.detour_factor
    gate_x, gate_y = cfg.topology.gate.x_m, cfg.topology.gate.y_m
    rail_x, rail_y = cfg.topology.rail.x_m, cfg.topology.rail.y_m
    return [
        YardBlockSpec(
            block_id=blk.id, bays=blk.bays, rows=blk.rows, tiers=blk.tiers,
            capacity_teu=blk.bays * blk.rows * blk.tiers, reefer_slots=blk.reefer_slots,
            dg_allowed=blk.dg_allowed, x_position_m=blk.x_m,
            dist_gate_m=detour * (abs(blk.x_m - gate_x) + abs(blk.y_m - gate_y)),
            dist_rail_m=detour * (abs(blk.x_m - rail_x) + abs(blk.y_m - rail_y)),
        )
        for blk in cfg.topology.yard_blocks
    ]


def build_equipment_specs(cfg: SimConfig) -> list[EquipmentSpec]:
    """Build equipment specs for QCs (per berth), RTGs (per block), ITVs and RSs.

    Ids are QC<n>, RTG<block>_<k>, ITV<n>, RS<n>; stable under scenario changes that do not touch the
    entity (CRN, A-21).
    """
    from port_twin.distributions.factory import build_distribution

    def _rate_and_rel(typ: str) -> tuple[float, float, float, float]:
        rel = cfg.reliability.by_type[typ]
        rate_field = {"QC": "quay_crane_move_time_min", "RTG": "rtg_move_time_min",
                      "ITV": "itv_speed_m_per_min", "RS": "reach_stacker_move_time_min"}[typ]
        mean = build_distribution(getattr(cfg.service, rate_field)).mean()
        rate = (60.0 / mean) if typ != "ITV" else mean
        mtbf = build_distribution(rel.mtbf_h).mean()
        mttr = build_distribution(rel.mttr_h).mean()
        cost = cfg.costs.equipment_hourly_cost.get(typ, 0.0)
        return rate, mtbf, mttr, cost

    specs: list[EquipmentSpec] = []
    qc_n = 0
    for b in cfg.topology.berths:
        rate, mtbf, mttr, cost = _rate_and_rel("QC")
        for _ in range(b.cranes):
            qc_n += 1
            specs.append(EquipmentSpec(equipment_id=f"QC{qc_n}", type="QC", home=b.id,
                                       rate_per_h=rate, mtbf_h=mtbf, mttr_h=mttr, hourly_cost=cost))
    for blk in cfg.topology.yard_blocks:
        rate, mtbf, mttr, cost = _rate_and_rel("RTG")
        for k in range(blk.rtgs):
            specs.append(EquipmentSpec(equipment_id=f"RTG{blk.id}_{k + 1}", type="RTG", home=blk.id,
                                       rate_per_h=rate, mtbf_h=mtbf, mttr_h=mttr, hourly_cost=cost))
    rate, mtbf, mttr, cost = _rate_and_rel("ITV")
    specs += [EquipmentSpec(equipment_id=f"ITV{i + 1}", type="ITV", home="pool",
                            rate_per_h=rate, mtbf_h=mtbf, mttr_h=mttr, hourly_cost=cost)
              for i in range(cfg.topology.itv_count)]
    rate, mtbf, mttr, cost = _rate_and_rel("RS")
    specs += [EquipmentSpec(equipment_id=f"RS{i + 1}", type="RS", home="rail",
                            rate_per_h=rate, mtbf_h=mtbf, mttr_h=mttr, hourly_cost=cost)
              for i in range(cfg.topology.rail.reach_stackers)]
    return specs


def _manhattan(a: dict[str, float], b: dict[str, float]) -> float:
    return abs(a["x"] - b["x"]) + abs(a["y"] - b["y"])


def distance_matrix(cfg: SimConfig) -> dict[tuple[str, str], float]:
    """{(node_a, node_b): metres} for berths, blocks, 'gate', 'rail': detour_factor * Manhattan(coords)."""
    detour = cfg.topology.detour_factor
    nodes: dict[str, dict[str, float]] = {}
    for b in cfg.topology.berths:
        nodes[b.id] = {"x": b.x_m, "y": b.y_m}
    for blk in cfg.topology.yard_blocks:
        nodes[blk.id] = {"x": blk.x_m, "y": blk.y_m}
    nodes["gate"] = {"x": cfg.topology.gate.x_m, "y": cfg.topology.gate.y_m}
    nodes["rail"] = {"x": cfg.topology.rail.x_m, "y": cfg.topology.rail.y_m}
    out: dict[tuple[str, str], float] = {}
    ids = sorted(nodes)
    for i, na in enumerate(ids):
        for nb in ids[i + 1:]:
            d = detour * _manhattan(nodes[na], nodes[nb])
            out[(na, nb)] = d
            out[(nb, na)] = d
    return out


def build_topology_tables(cfg: SimConfig) -> dict[str, Any]:
    """Convenience bundle {berths, yard_blocks, equipment, distances} used by engine and replay loader."""
    dm = distance_matrix(cfg)
    distances = {(blk.id, b.id): dm[(b.id, blk.id)]
                 for blk in cfg.topology.yard_blocks for b in cfg.topology.berths}
    return {"berths": build_berth_specs(cfg), "yard_blocks": build_yard_specs(cfg),
            "equipment": build_equipment_specs(cfg), "distances": distances}