"""Trains and truck appointments. A-12, A-14."""
from __future__ import annotations

import numpy as np
import pandas as pd

from port_twin.config.schema import DemandCfg
from port_twin.distributions.factory import build_distribution
from port_twin.rng.streams import StreamFactory


def assign_trains(containers: pd.DataFrame, cfg: DemandCfg, horizon_h: float, tracks: int,
                  train_capacity_teu: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Snap rail containers to train visits; return (containers_with_train_id, trains).

    Trains every ``train_interval_h``; imports to the first train after ready,
    exports to the last train before ETD.
    """
    out = containers.copy()
    out["train_id"] = ""
    rail = out.inland_mode == "rail"
    if not rail.any():
        trains = _empty_trains()
        return out, trains
    n_trains = max(1, int(np.ceil(max(horizon_h, float(out.ready_h.max())) / cfg.train_interval_h)) + 1)
    arrivals = np.arange(n_trains) * cfg.train_interval_h

    imp = rail & (out.flow == "import")
    exp = rail & (out.flow == "export")
    # imports: first train with arrival >= ready
    idx_i = np.searchsorted(arrivals, out.loc[imp, "ready_h"].to_numpy(), side="left")
    idx_i = np.clip(idx_i, 0, n_trains - 1)
    # exports: last train with arrival <= ready (ready already <= ETD - cutoff)
    idx_e = np.searchsorted(arrivals, out.loc[exp, "ready_h"].to_numpy(), side="right") - 1
    idx_e = np.clip(idx_e, 0, n_trains - 1)
    train_ids = [f"T{k + 1:04d}" for k in range(n_trains)]
    out.loc[imp, "train_id"] = [train_ids[i] for i in idx_i]
    out.loc[exp, "train_id"] = [train_ids[i] for i in idx_e]
    # rail-ready = train arrival; hold release must not precede it
    out.loc[imp, "ready_h"] = arrivals[idx_i]
    out.loc[exp, "ready_h"] = arrivals[idx_e]
    out["hold_release_h"] = np.maximum(out["hold_release_h"], out["ready_h"])

    trains = pd.DataFrame(dict(
        train_id=train_ids, arrival_h=arrivals, departure_h=arrivals + _TRAIN_HANDLE_H,
        track=[k % tracks + 1 for k in range(n_trains)],
        slot_capacity_teu=[train_capacity_teu] * n_trains))
    return out, trains


# A-14: nominal train handling (shunting + loading) window in hours. Structural, not a config rate.
_TRAIN_HANDLE_H = 4.0


def _empty_trains() -> pd.DataFrame:
    return pd.DataFrame(columns=["train_id", "arrival_h", "departure_h", "track", "slot_capacity_teu"])


def make_gate_appointments(containers: pd.DataFrame, cfg: DemandCfg, streams: StreamFactory) -> pd.DataFrame:
    """One truck appointment per truck-mode container.

    Direction IN (export/empty delivery) or OUT (import pickup); appointment = ready_h;
    actual arrival = appointment + ``truck_arrival_jitter_h`` (clipped >= 0).
    """
    truck = containers[containers.inland_mode == "truck"]
    if truck.empty:
        return pd.DataFrame(columns=["truck_id", "container_id", "direction", "appointment_h",
                                     "actual_arrival_h"])
    jitter = build_distribution(cfg.truck_arrival_jitter_h)
    rows = []
    for i, row in enumerate(truck.to_dict("records")):
        rng = streams.stream(f"demand.truck.{i}")
        direction = "IN" if row["flow"] == "export" else "OUT"
        ready = float(row["ready_h"])
        actual = max(0.0, ready + float(jitter.sample(rng)))
        rows.append(dict(truck_id=f"TK{i + 1:06d}", container_id=row["container_id"], direction=direction,
                         appointment_h=round(ready, 3), actual_arrival_h=round(actual, 3)))
    return pd.DataFrame(rows)