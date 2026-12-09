"""Demand generation for one replication. Gist §3.1 ``demand``; Phase 1-3. A-02..A-04, A-21, A-25, A-28."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import pandas as pd

from port_twin.config.schema import SimConfig
from port_twin.rng.streams import StreamFactory

if TYPE_CHECKING:
    from port_twin.data.schemas import TerminalData


@dataclass
class DemandSchedule:
    """Everything exogenous for one replication, as tables matching ``data.schemas`` records.

    Vessels, containers, trains, gate_appointments (+ customs holds). Pure data; no simulation state.

    ``cfg`` is carried along so ``data.loader.tables_from_demand`` can rebuild topology tables.
    """

    vessels: pd.DataFrame
    containers: pd.DataFrame
    trains: pd.DataFrame
    gate_appointments: pd.DataFrame
    cfg: SimConfig | None = field(default=None, repr=False)


def generate_demand(cfg: SimConfig, streams: StreamFactory) -> DemandSchedule:
    """Generate the full demand schedule for one replication.

    Stochastic mode: draw vessels (``demand.vessels``), containers (``demand.containers``), hinterland
    (``demand.hinterland``). Replay mode: load tables from ``cfg.demand.replay_dir`` and scale volume.

    CRN contract (A-21): vessel k's class/moves/delay are drawn from ``streams.stream(f'demand.vessel.{k}')``;
    ``volume_scale`` thins (s<1) by a per-vessel uniform ``u_k`` kept iff u_k < s, and duplicates (s>1)
    floor(s) copies + one thinned copy; therefore scenarios differing only in volume share the base draws.
    Output must satisfy ``data.validation.validate_data`` consistency rules (counts match, ETD > ETA...).
    """
    d = cfg.demand
    if d.mode == "replay":
        if not d.replay_dir:
            raise ValueError("demand.mode='replay' requires demand.replay_dir")
        from port_twin.data.loader import load_dataset

        schedule = _schedule_from_data(load_dataset(d.replay_dir))
    else:
        from port_twin.demand.containers import generate_containers
        from port_twin.demand.hinterland import assign_trains, make_gate_appointments
        from port_twin.demand.vessels import generate_vessels

        vessels = generate_vessels(d, cfg.run.horizon_h, cfg.run.start_weekday, streams)
        containers = generate_containers(d, vessels, streams)
        containers, trains = assign_trains(
            containers, d, cfg.run.horizon_h, cfg.topology.rail.tracks,
            cfg.topology.rail.train_capacity_teu)
        gate = make_gate_appointments(containers, d, streams)
        schedule = DemandSchedule(vessels=vessels, containers=containers, trains=trains,
                                  gate_appointments=gate)
    if abs(d.volume_scale - 1.0) > 1e-12:
        schedule = apply_volume_scale(schedule, d.volume_scale, streams)
    schedule.cfg = cfg
    from port_twin.data.loader import tables_from_demand
    from port_twin.data.validation import validate_data

    errors = validate_data(tables_from_demand(schedule))
    if errors:
        raise ValueError("generated demand fails validation:\n" + "\n".join(errors))
    return schedule


def apply_volume_scale(schedule: DemandSchedule, scale: float, streams: StreamFactory) -> DemandSchedule:
    """Deterministic thinning/duplication of an existing schedule (also used by stress test)."""
    if scale <= 0:
        raise ValueError("volume_scale must be > 0")
    if abs(scale - 1.0) <= 1e-12:
        return schedule

    # per-vessel multiplicity from ONE uniform per base vessel (CRN: scenarios share base draws, A-21)
    copies: list[tuple[str, str]] = []  # (base_vessel_id, new_vessel_id); new == base for the kept copy
    for v in schedule.vessels.itertuples():
        vid = str(v.vessel_id)
        u = streams.stream(f"demand.volume.{vid}").random()
        if scale < 1.0:
            if u < scale:
                copies.append((vid, vid))
        else:
            full = int(scale)
            frac = scale - full
            copies += [(vid, f"{vid}~{c}") for c in range(full)]
            if u < frac:
                copies.append((vid, f"{vid}~{full}"))

    def _empty(df: pd.DataFrame) -> pd.DataFrame:
        return df.iloc[0:0].copy()

    if not copies:
        return DemandSchedule(_empty(schedule.vessels), _empty(schedule.containers),
                              _empty(schedule.trains), _empty(schedule.gate_appointments),
                              cfg=schedule.cfg)

    vessels = schedule.vessels.set_index("vessel_id", drop=False)
    v_parts = []
    for base, new in copies:
        row = vessels.loc[base].copy()
        row["vessel_id"] = new
        v_parts.append(row)
    vessels_out = pd.DataFrame(v_parts, columns=schedule.vessels.columns)

    cont = schedule.containers
    c_parts, cont_remap = [], {}
    # Group once instead of a full-frame boolean scan per duplicated vessel.
    cont_by_vessel = {str(k): g for k, g in cont.groupby(cont.vessel_id.astype(str))} \
        if len(cont) else {}
    new_by_base = {b: n for b, n in copies}
    for base, new in copies:
        slice_ = cont_by_vessel.get(base)
        if slice_ is None or slice_.empty:
            continue
        slice_ = slice_.copy()
        suffix = "" if new == base else f"~{new.rsplit('~', 1)[1]}"
        old_to_new = {old: f"{old}{suffix}" for old in slice_.container_id}
        cont_remap.update(old_to_new)
        slice_["container_id"] = slice_.container_id.map(old_to_new)
        slice_["vessel_id"] = new
        if "to_vessel_id" in slice_.columns:
            slice_["to_vessel_id"] = slice_.to_vessel_id.map(
                lambda x: new_by_base.get(str(x), ""))
        c_parts.append(slice_)
    containers_out = pd.concat(c_parts, ignore_index=True) if c_parts else _empty(cont)

    gate = schedule.gate_appointments
    gate_out = gate[gate.container_id.isin(cont_remap)].copy() if len(gate) else _empty(gate)
    if len(gate_out):
        gate_out["container_id"] = gate_out.container_id.map(cont_remap)
    trains = schedule.trains
    if len(containers_out):
        used = set(containers_out.get("train_id", pd.Series(dtype=str)).astype(str)) - {""}
        trains = trains[trains.train_id.isin(used)] if len(trains) else trains
    return DemandSchedule(vessels=vessels_out, containers=containers_out, trains=trains,
                          gate_appointments=gate_out, cfg=schedule.cfg)


def _schedule_from_data(data: TerminalData) -> DemandSchedule:
    """TerminalData -> DemandSchedule DataFrames (replay mode)."""
    def _df(records: list[Any]) -> pd.DataFrame:
        return pd.DataFrame([r.__dict__ for r in records])

    return DemandSchedule(vessels=_df(data.vessels), containers=_df(data.containers),
                          trains=_df(data.trains), gate_appointments=_df(data.gate_appointments))