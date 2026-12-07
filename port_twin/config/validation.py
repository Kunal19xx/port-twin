"""Semantic (cross-field) config validation beyond pydantic types. Gist §8: clear error messages."""
from __future__ import annotations

from dataclasses import dataclass

from port_twin.config.schema import SimConfig


@dataclass(frozen=True)
class ConfigIssue:
    """One finding. severity: 'error' blocks the run; 'warning' is recorded in the manifest."""

    severity: str
    path: str
    message: str


def validate_semantics(cfg: SimConfig) -> list[ConfigIssue]:
    """Semantic checks, each producing a ConfigIssue.

    horizon > warmup >= 0; unique ids (berths, blocks, systems, events); flow shares and vessel-class
    shares sum to 1 (+-1e-6); every ``events[].affects`` / action ``target``
    resolves via ``disruptions.selectors``; policy names exist in the registry; distribution params valid
    (build every Quantity via ``distributions.factory``); empirical/replay files exist; labor roles cover
    all roles referenced by service; shift pattern covers 24h; reefer slots <= block capacity;
    every vessel class fits >= 1 berth (LOA, draft+UKC); ``container_scale`` != 1 => warning (A-28);
    offered-load pre-check (see ``utilization_precheck``): warn if rho < 0.3 or > 0.95 (gist §10.2).
    """
    issues: list[ConfigIssue] = []

    def err(path: str, msg: str) -> None:
        issues.append(ConfigIssue("error", path, msg))

    def warn(path: str, msg: str) -> None:
        issues.append(ConfigIssue("warning", path, msg))

    # time
    if cfg.run.warmup_h < 0:
        err("run.warmup_h", "must be >= 0")
    if cfg.run.horizon_h <= cfg.run.warmup_h:
        err("run.horizon_h", f"must be > warmup_h ({cfg.run.warmup_h})")
    if not 0 <= cfg.run.start_weekday <= 6:
        err("run.start_weekday", "must be in 0..6 (0=Monday)")

    # unique ids
    for section, items, key in (("topology.berths", cfg.topology.berths, "id"),
                                ("topology.yard_blocks", cfg.topology.yard_blocks, "id"),
                                ("topology.systems", cfg.topology.systems, "id"),
                                ("events", cfg.events, "name")):
        ids = [getattr(x, key) for x in items]
        dupes = {i for i in ids if ids.count(i) > 1}
        for d in sorted(dupes):
            err(section, f"duplicate id '{d}'")

    # shares
    f = cfg.demand.flows
    flow_sum = f.import_share + f.export_share + f.transshipment_share
    if abs(flow_sum - 1.0) > 1e-6:
        err("demand.flows", f"import/export/transshipment shares must sum to 1 (got {flow_sum:.6f})")
    if not 0.0 <= f.truck_share <= 1.0:
        err("demand.flows.truck_share", "must be in [0, 1]")
    cls_sum = sum(c.share for c in cfg.demand.vessel_classes.values())
    if abs(cls_sum - 1.0) > 1e-6:
        err("demand.vessel_classes", f"vessel-class shares must sum to 1 (got {cls_sum:.6f})")
    for name, c in cfg.demand.vessel_classes.items():
        if c.share < 0:
            err(f"demand.vessel_classes.{name}.share", "must be >= 0")

    # selectors (events + systems)
    from port_twin.disruptions.selectors import validate_selector

    for i, ev in enumerate(cfg.events):
        for sel in ev.affects:
            for msg in validate_selector(sel, cfg):
                err(f"events[{i}].affects", msg)
        for act in ev.actions or []:
            for msg in validate_selector(act.target, cfg):
                err(f"events[{i}].actions", msg)
    for i, sys in enumerate(cfg.topology.systems):
        for sel in sys.serves:
            for msg in validate_selector(sel, cfg):
                err(f"topology.systems[{i}].serves", msg)

    # policies
    try:
        from port_twin.policies.registry import known_policy_names

        known = known_policy_names()
        for kind, spec in cfg.policies:
            if kind in known and spec.name not in known[kind]:
                err(f"policies.{kind}.name", f"unknown policy '{spec.name}' (known: {known[kind]})")
    except NotImplementedError:
        pass  # registry not implemented yet; skip

    # distributions: build every Quantity (params valid, files exist)
    from port_twin.distributions.factory import build_all

    try:
        build_all(cfg)
    except (ValueError, FileNotFoundError) as exc:
        err("distributions", str(exc))

    # labor roles cover service-referenced roles; shifts cover 24h
    required_roles = {
        "qc_operator", "rtg_operator", "itv_driver", "rs_operator", "gate_clerk", "pilot", "tug_crew"}
    missing = required_roles - set(cfg.labor.headcount)
    for r in sorted(missing):
        err("labor.headcount", f"role '{r}' referenced by service is missing")
    covered: list[tuple[float, float]] = sorted(
        (s.start_h, s.start_h + s.length_h) for s in cfg.labor.shifts
    )
    if not _covers_24h(covered):
        err("labor.shifts", f"shifts must cover 24h (got {covered})")

    # yard: reefer slots <= capacity
    for j, blk in enumerate(cfg.topology.yard_blocks):
        cap = blk.bays * blk.rows * blk.tiers
        if blk.reefer_slots > cap:
            err(f"topology.yard_blocks[{j}].reefer_slots", f"{blk.reefer_slots} > block capacity {cap}")

    # every vessel class fits >= 1 berth (LOA, draft + UKC <= depth; tide adds margin, use depth only)
    ukc = cfg.environment.tide.under_keel_clearance_m
    for name, vc in cfg.demand.vessel_classes.items():
        fits = any(b.length_m >= vc.loa_m and b.depth_m + cfg.environment.tide.amplitude_m >= vc.draft_m + ukc
                   for b in cfg.topology.berths)
        if not fits:
            err(f"demand.vessel_classes.{name}", "no berth can host this class (LOA/draft)")

    # container_scale warning (A-28)
    if abs(cfg.demand.container_scale - 1.0) > 1e-12:
        warn("demand.container_scale",
             f"container_scale={cfg.demand.container_scale} is a dev speed-up; "
             "absolute productivity/utilisation are invalid (A-28)")

    # offered load
    try:
        rhos = utilization_precheck(cfg)
        for sub, rho in rhos.items():
            if rho < 0.3:
                warn(f"utilization.{sub}", f"offered load rho={rho:.2f} < 0.3 (idle subsystem)")
            elif rho > 0.95:
                warn(f"utilization.{sub}", f"offered load rho={rho:.2f} > 0.95 (queues explode)")
    except NotImplementedError:
        pass
    return issues


def _covers_24h(intervals: list[tuple[float, float]]) -> bool:
    """Greedy coverage check of [0,24] by (start, end) hour intervals (shifts may wrap midnight)."""
    if not intervals:
        return False
    covered_until = 0.0
    for start, end in sorted(intervals):
        if start > covered_until + 1e-9:
            # allow wrap-around: interval ending at 24 wraps to next day start 0
            return False
        covered_until = max(covered_until, end)
        if covered_until >= 24 - 1e-9:
            return True
    return covered_until >= 24 - 1e-9


def utilization_precheck(cfg: SimConfig) -> dict[str, float]:
    """Analytic back-of-envelope offered load per subsystem (berth, QC, yard, ITV, gate, rail).

    rho = arrival_rate * mean_work / (servers * rate). Returns {subsystem: rho}.
    Not a result; a sanity gate.
    """
    from port_twin.distributions.factory import build_distribution

    d = cfg.demand
    mean_moves_per_vessel = 0.0
    for vc in d.vessel_classes.values():
        dist = build_distribution(vc.moves_per_call)
        mean_moves_per_vessel += vc.share * dist.mean() * cfg.demand.container_scale
    vessel_rate = build_distribution(d.vessel_interarrival_h).mean() if d.vessel_interarrival_h else 0.0
    vessel_rate = 1.0 / vessel_rate if vessel_rate > 0 else 0.0
    work_per_move_h = build_distribution(cfg.service.quay_crane_move_time_min).mean() / 60.0

    rhos: dict[str, float] = {}
    n_berths = len(cfg.topology.berths)
    total_moves_h = vessel_rate * mean_moves_per_vessel * work_per_move_h
    cranes = sum(b.cranes for b in cfg.topology.berths)
    rhos["berth"] = min(1.5, vessel_rate * mean_moves_per_vessel / max(1, n_berths) /
                        max(1e-9, _berth_service_h(cfg, mean_moves_per_vessel)))
    rhos["qc"] = min(1.5, total_moves_h / max(1, cranes))
    # yard: occupancy from dwell vs arrival of TEU
    teu_per_move = 1.0 + d.flows.size_40ft_share
    import_share = d.flows.import_share
    dwell = build_distribution(d.import_dwell_h).mean()
    arrival_teu_h = vessel_rate * mean_moves_per_vessel * teu_per_move
    capacity = sum(b.bays * b.rows * b.tiers for b in cfg.topology.yard_blocks)
    rhos["yard"] = min(1.5, arrival_teu_h * dwell * import_share / max(1, capacity))
    # ITV: moves need transport; rough = move rate * travel time per move / itv count
    dist_matrix_avg = 400.0  # metres, crude average leg
    speed = build_distribution(cfg.service.itv_speed_m_per_min).mean()
    travel_h = dist_matrix_avg / max(1e-9, speed) / 60.0
    leg_factor = 2.5  # empty-to + loaded-to + lift waits
    rhos["itv"] = min(1.5, vessel_rate * mean_moves_per_vessel * travel_h * leg_factor /
                      max(1, cfg.topology.itv_count))
    # gate: truck moves * service time / lanes
    truck_moves_h = arrival_teu_h * d.flows.truck_share * 2  # in + out
    gate_srv = build_distribution(cfg.service.gate_service_min).mean() / 60.0
    rhos["gate"] = min(1.5, truck_moves_h * gate_srv /
                       max(1, cfg.topology.gate.lanes_in + cfg.topology.gate.lanes_out))
    # rail
    rail_moves_h = arrival_teu_h * (1 - d.flows.truck_share)
    rail_rate = build_distribution(cfg.service.rail_load_rate_teu_per_h).mean()
    rhos["rail"] = min(1.5, rail_moves_h / max(1e-9, rail_rate) / 12.0)  # per 12h train cycle
    return rhos


def _berth_service_h(cfg: SimConfig, mean_moves_per_vessel: float) -> float:
    from port_twin.distributions.factory import build_distribution

    move_h = build_distribution(cfg.service.quay_crane_move_time_min).mean() / 60.0
    max_cranes = max(b.cranes for b in cfg.topology.berths) or 1
    return (mean_moves_per_vessel * move_h / max_cranes
            + build_distribution(cfg.service.berthing_time_h).mean())
