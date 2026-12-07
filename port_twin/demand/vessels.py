"""Vessel call generation. A-02, A-03, A-25."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from port_twin.config.schema import DemandCfg
from port_twin.distributions.arrivals import ArrivalProcess
from port_twin.distributions.factory import build_distribution
from port_twin.rng.streams import StreamFactory


def generate_vessels(cfg: DemandCfg, horizon_h: float, start_weekday: int,
                     streams: StreamFactory) -> pd.DataFrame:
    """Generate one vessel-call table (columns = ``data.schemas.VesselRecord`` fields).

    Arrivals via ``distributions.arrivals.ArrivalProcess``; per vessel: class (categorical by share),
    moves (class distribution x ``container_scale``), discharge/load split from flows, scheduled ETA,
    delay (``vessel_delay_h``, may be negative = early) => actual ETA, priority, est_service_h,
    scheduled ETD. Columns = ``data.schemas.VesselRecord`` fields.
    """
    if cfg.vessel_interarrival_h is None:
        raise ValueError("demand.vessel_interarrival_h is required in stochastic mode")
    interarrival = build_distribution(cfg.vessel_interarrival_h)
    spec = cfg.vessel_interarrival_h
    profile = getattr(spec, "nonhomogeneous", None)
    process = ArrivalProcess(interarrival, profile, start_weekday)
    delay_dist = build_distribution(cfg.vessel_delay_h)

    classes = list(cfg.vessel_classes)
    shares = np.array([cfg.vessel_classes[c].share for c in classes], dtype=float)
    cum = np.cumsum(shares) / shares.sum()

    rng_arrival = streams.stream("demand.vessel.arrival")
    rows: list[dict[str, Any]] = []
    for k, t_scheduled in enumerate(process.times(rng_arrival, horizon_h)):
        vrng = streams.stream(f"demand.vessel.{k}")  # CRN: per-vessel stream (A-21)
        u_class = vrng.random()
        cls = classes[int(np.searchsorted(cum, u_class))]
        vc = cfg.vessel_classes[cls]
        # a port call has at least one move, even if container_scale would truncate it to zero
        moves = max(1, int(build_distribution(vc.moves_per_call).sample_n(vrng, 1)[0] * cfg.container_scale))
        discharge = int(round(moves * cfg.flows.import_share))
        load = moves - discharge
        delay = delay_dist.sample(vrng)
        eta_scheduled = float(t_scheduled)
        eta_actual = max(0.0, eta_scheduled + delay)
        est = estimate_service_h(moves, vc.max_cranes, _mean_move_min_hint(cfg))
        rows.append(dict(
            vessel_id=f"V{k + 1:04d}", name=f"MV {cls.title()} {k + 1}", vessel_class=cls,
            loa_m=vc.loa_m, draft_m=vc.draft_m,
            scheduled_eta_h=round(eta_scheduled, 3), actual_eta_h=round(eta_actual, 3),
            discharge_moves=discharge, load_moves=load,
            priority=vc.waiting_priority, max_cranes=vc.max_cranes,
            est_service_h=round(est, 3),
            scheduled_etd_h=round(eta_actual + est, 3),
        ))
    return pd.DataFrame(rows, columns=[
        "vessel_id", "name", "vessel_class", "loa_m", "draft_m", "scheduled_eta_h", "actual_eta_h",
        "discharge_moves", "load_moves", "priority", "max_cranes", "est_service_h", "scheduled_etd_h"])


def _mean_move_min_hint(cfg: DemandCfg) -> float:
    """Neutral planner hint for crane move time (minutes).

    Crane move time is a ServiceCfg field, not DemandCfg; real service time comes from
    ``estimate_service_h`` (kept out of demand config by design).
    """
    return 30.0


def estimate_service_h(moves: int, max_cranes: int, mean_move_min: float, efficiency: float = 0.8) -> float:
    """Planner's service-time estimate used for scheduled ETD: moves/(cranes*efficiency*60/mean_move_min)."""
    if max_cranes <= 0 or mean_move_min <= 0:
        raise ValueError("max_cranes and mean_move_min must be > 0")
    return moves / (max_cranes * efficiency * 60.0 / mean_move_min)