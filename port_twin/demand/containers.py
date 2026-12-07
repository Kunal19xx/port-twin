"""Container manifest generation. A-04, A-13."""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from port_twin.config.schema import DemandCfg
from port_twin.distributions.factory import build_distribution
from port_twin.rng.streams import StreamFactory

# A-13: mean gross weight per box size (tonnes); noise sd 4 t. Structural data, not a rate/threshold.
_WEIGHT_BASE_T = {20: 14.0, 40: 20.0}
_WEIGHT_SD_T = 4.0
# Mirrors the ServiceCfg.export_cutoff_h_before_etd default (A-03): DemandCfg does not carry the service
# section, so manifest generation uses the schema default; the engine applies the configured cutoff too.
_EXPORT_CUTOFF_H = 4.0

_COLUMNS = ["container_id", "vessel_id", "size_ft", "teu", "cargo_type", "weight_t",
            "flow", "inland_mode", "ready_h", "customs_hold", "hold_release_h", "train_id",
            "to_vessel_id"]


def generate_containers(cfg: DemandCfg, vessels: pd.DataFrame, streams: StreamFactory) -> pd.DataFrame:
    """One row per container move with type, size, weight, inland mode, dwell and customs hold.

    Flow in {import, export, transshipment}; type (dry/reefer/dangerous/empty); size/TEU; weight;
    inland mode; dwell (flow-specific distributions), customs hold + release time; ``ready_h`` semantics
    as in ``data.schemas.ContainerRecord``. Transshipment: vessel-to-vessel via yard
    (needs ``to_vessel_id``; destination vessel must depart after dwell, else resampled).

    Counts: one import row per ``discharge_moves`` and one export row per ``load_moves`` (so
    ``data.validation`` count checks hold), plus ``transshipment_share`` extra vessel-to-vessel rows.
    """
    f = cfg.flows
    dwell = {"import": build_distribution(cfg.import_dwell_h),
             "export": build_distribution(cfg.export_dwell_h),
             "transshipment": build_distribution(cfg.transshipment_dwell_h)}
    hold_dur = build_distribution(cfg.customs_hold_h)

    rows: list[dict[str, Any]] = []
    for _, v in vessels.iterrows():
        vid = v.vessel_id
        total = int(v.discharge_moves) + int(v.load_moves)
        plan: list[str] = ["import"] * int(v.discharge_moves) + ["export"] * int(v.load_moves)
        n_trs = int(round(total * f.transshipment_share))
        plan += ["transshipment"] * n_trs
        for k, flow in enumerate(plan):
            crng = streams.stream(f"demand.container.{vid}.{k}")
            size = 40 if crng.random() < f.size_40ft_share else 20
            teu = size // 20
            u_type = crng.random()
            special = f.reefer_share + f.dangerous_share + f.empty_share
            if u_type < 1.0 - special:
                cargo = "dry"
            else:  # map into the special-cargo shares (relative to their total)
                u_rel = (u_type - (1.0 - special)) / special
                cargo = ["reefer", "dangerous", "empty"][
                    int(np.searchsorted(np.cumsum([f.reefer_share, f.dangerous_share,
                                                    f.empty_share]) / special, u_rel))]
            weight = 0.0 if cargo == "empty" else max(
                1.0, _WEIGHT_BASE_T[size] + crng.normal(0, _WEIGHT_SD_T))
            inland = "truck" if cargo == "empty" else ("truck" if crng.random() < f.truck_share else "rail")
            if flow == "import":
                ready = v.actual_eta_h + v.est_service_h + dwell["import"].sample(crng)
            elif flow == "export":
                ready = max(0.0, v.scheduled_etd_h - _EXPORT_CUTOFF_H
                            - dwell["export"].sample(crng))
            else:  # transshipment: discharge now, re-load onto a later vessel
                ready = v.actual_eta_h + v.est_service_h + dwell["transshipment"].sample(crng)
            hold = crng.random() < cfg.customs_hold_prob
            release = ready + hold_dur.sample(crng) if hold else ready
            to_vessel = ""
            if flow == "transshipment":
                to_vessel = _pick_destination(v, vessels, ready, crng)
                if to_vessel == "":
                    continue  # no feasible destination: box rolled (feeds A-25 diverted/rolled KPI)
            tag = {"import": "I", "export": "E", "transshipment": "T"}[flow]
            rows.append(dict(
                container_id=f"{vid}-{tag}{k:05d}", vessel_id=vid, size_ft=size, teu=teu,
                cargo_type=cargo, weight_t=round(float(weight), 1), flow=flow, inland_mode=inland,
                ready_h=round(float(ready), 3), customs_hold=bool(hold),
                hold_release_h=round(float(release), 3), train_id="", to_vessel_id=to_vessel))
    return pd.DataFrame(rows, columns=_COLUMNS)


def _pick_destination(vessel: pd.Series, vessels: pd.DataFrame, ready_h: float,
                      crng: np.random.Generator, attempts: int = 8) -> str:
    """Pick a destination vessel for a transshipment box.

    A vessel that has arrived (``actual_eta <= ready``) and departs after re-load; resampled up to
    ``attempts`` times, else '' (no destination => rolled).
    """
    candidates = vessels[(vessels.vessel_id != vessel.vessel_id)
                         & (vessels.actual_eta_h <= ready_h)
                         & (vessels.scheduled_etd_h > ready_h)].vessel_id.to_numpy()
    for _ in range(attempts):
        if candidates.size == 0:
            return ""
        return str(candidates[crng.integers(len(candidates))])
    return ""