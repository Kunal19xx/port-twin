"""Hand-calculable degenerate configurations. Gist §7."""
from __future__ import annotations

from typing import Any

from port_twin.config.schema import SimConfig


def _derive(base: SimConfig, **mutate: Any) -> SimConfig:
    """Deep-copy ``base`` to a dict, apply ``section.field`` mutations, re-validate into SimConfig."""
    d: dict[str, Any] = dict(base.model_dump())
    for key, value in mutate.items():
        parts = key.split(".")
        node = d
        for part in parts[:-1]:
            node = node[part]
        node[parts[-1]] = value
    return SimConfig(**d)


def one_vessel_one_berth(base: SimConfig, moves: int = 100,
                         cranes: int = 1) -> tuple[SimConfig, dict[str, float]]:
    """Deterministic config with a single vessel at t=0.

    Constant distributions, no weather/failures/labor limits, yard/ITV/gate unconstrained. Returns
    (cfg, expected) with expected service_h = berthing + moves*move_time/cranes + unberthing.
    """
    move_min = 2.0
    horizon = 48.0
    # one berth, ``cranes`` QCs; one unconstrained vessel class whose call is exactly ``moves`` moves.
    berth = {"id": "B1", "length_m": 400.0, "depth_m": 20.0, "cranes": cranes, "max_cranes": cranes,
             "x_m": 0.0, "y_m": 0.0}
    vessel_class = {
        "solo": {"share": 1.0, "loa_m": 180.0, "draft_m": 5.0,
                 "moves_per_call": {"dist": "constant", "value": float(moves)},
                 "max_cranes": cranes, "waiting_priority": 2},
    }
    service = {
        "quay_crane_move_time_min": {"dist": "constant", "value": move_min},
        "rtg_move_time_min": {"dist": "constant", "value": 3.0},
        "itv_speed_m_per_min": {"dist": "constant", "value": 400.0},
        "reach_stacker_move_time_min": {"dist": "constant", "value": 4.3},
        "gate_service_min": {"dist": "constant", "value": 3.0},
        "rail_load_rate_teu_per_h": 24.0,
        "berthing_time_h": 0.5,
        "unberthing_time_h": 0.5,
        "rehandle_model": "none",
        "dual_cycle": False,
    }
    # failures effectively impossible: MTBF huge (keep all types so topology builder is happy)
    reliability = {"by_type": {typ: {"mtbf_h": 1.0e9, "mttr_h": {"dist": "constant", "value": 1.0},
                                     "maintenance_interval_h": 1.0e9, "maintenance_duration_h": 0.0}
                               for typ in base.reliability.by_type},
                   "common_cause": [], "spare_parts_delay_h": 0.0, "work_loss_fraction": 0.0}
    cfg = _derive(
        base,
        name=f"degenerate_1v1b_m{moves}_c{cranes}",
        description="Degenerate: single deterministic vessel call, single berth (hand-calculable).",
        **{
            "run.horizon_h": horizon,
            "run.warmup_h": 0.0,
            "run.mode": "transient",
            "topology.berths": [berth],
            "topology.yard_blocks": [{"id": "Y1", "bays": 100, "rows": 10, "tiers": 5, "rtgs": 50,
                                      "x_m": 0.0, "y_m": 300.0}],
            "topology.itv_count": 1000,
            "topology.anchorage_capacity": None,
            "demand.mode": "stochastic",
            # constant interarrival with a huge mean: exactly one vessel call within the horizon
            "demand.vessel_interarrival_h": {"dist": "constant", "value": 1.0e7},
            "demand.vessel_delay_h": {"dist": "constant", "value": 0.0},
            "demand.vessel_classes": vessel_class,
            "demand.volume_scale": 1.0,
            "demand.container_scale": 1.0,
            "demand.max_wait_before_divert_h": None,
            "service": service,
            "reliability": reliability,
            "environment.weather.storm_rate_per_day": 0.0,
            "environment.tide.amplitude_m": 0.0,
            "environment.qc_stop_wind_ms": 1.0e9,
            "events": [],
        },
    )
    move_h = move_min / 60.0
    expected = {
        "service_h": 0.5 + moves * move_h / cranes + 0.5,  # berthing + work + unberthing
        "wait_h": 0.0,  # single vessel, berth free on arrival
        "moves": float(moves),
    }
    return cfg, expected


def mmc_berth_config(base: SimConfig, lam: float, mu: float, c: int) -> SimConfig:
    """C identical berths configured as an exact M/M/c queue.

    Poisson vessel arrivals (rate lam/h), exponential service (rate mu/h); every other subsystem is made
    non-binding.
    """
    berth_template = {"length_m": 400.0, "depth_m": 20.0, "cranes": 1, "max_cranes": 1}
    berths = [{"id": f"B{i + 1}", "x_m": float(420 * i), "y_m": 0.0, **berth_template} for i in range(c)]
    vessel_class = {
        "mmc": {"share": 1.0, "loa_m": 180.0, "draft_m": 5.0,
                # one exponential move = exp(mu) service
                "moves_per_call": {"dist": "constant", "value": 1.0},
                "max_cranes": 1, "waiting_priority": 2},
    }
    service = {
        # exponential move time in minutes: mean 60/mu minutes per (single) move
        "quay_crane_move_time_min": {"dist": "exponential", "mean": 60.0 / mu},
        "rtg_move_time_min": {"dist": "constant", "value": 3.0},
        "itv_speed_m_per_min": {"dist": "constant", "value": 400.0},
        "reach_stacker_move_time_min": {"dist": "constant", "value": 4.3},
        "gate_service_min": {"dist": "constant", "value": 3.0},
        "rail_load_rate_teu_per_h": 24.0,
        "berthing_time_h": 0.0,
        "unberthing_time_h": 0.0,
        "rehandle_model": "none",
        "dual_cycle": False,
    }
    return _derive(
        base,
        name=f"mmc_lam{lam:g}_mu{mu:g}_c{c}",
        description=f"Degenerate M/M/c berth subsystem (lam={lam}, mu={mu}, c={c}).",
        **{
            "topology.berths": berths,
            "topology.itv_count": 1000,
            "topology.anchorage_capacity": None,
            "demand.mode": "stochastic",
            "demand.vessel_interarrival_h": {"dist": "exponential", "mean": 1.0 / lam},
            "demand.vessel_delay_h": {"dist": "constant", "value": 0.0},
            "demand.vessel_classes": vessel_class,
            "demand.max_wait_before_divert_h": None,
            "service": service,
            "reliability.by_type": {typ: {"mtbf_h": 1.0e9, "mttr_h": {"dist": "constant", "value": 1.0},
                                          "maintenance_interval_h": 1.0e9, "maintenance_duration_h": 0.0}
                                    for typ in base.reliability.by_type},
            "reliability.common_cause": [],
            "environment.weather.storm_rate_per_day": 0.0,
            "environment.tide.amplitude_m": 0.0,
            "environment.qc_stop_wind_ms": 1.0e9,
            "events": [],
            # long batch horizon: horizon/warm-up truncation would bias Wq away from steady state
            "run.horizon_h": 4000.0,
            "run.warmup_h": 0.0,
            "run.mode": "transient",
        },
    )