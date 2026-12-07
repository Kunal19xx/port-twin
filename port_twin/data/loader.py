"""Load raw CSV/JSON datasets (replay mode, history) into TerminalData. Phase 0/7."""
from __future__ import annotations

import dataclasses
import json
import os
from typing import TYPE_CHECKING, Any

import pandas as pd

from port_twin.data.schemas import (
    BerthSpec,
    ContainerRecord,
    EquipmentSpec,
    GateAppointment,
    LaborShift,
    TerminalData,
    TrainVisit,
    VesselRecord,
    YardBlockSpec,
)

if TYPE_CHECKING:
    from port_twin.demand.model import DemandSchedule


def _to_records(df: pd.DataFrame, cls: type[Any]) -> list[Any]:
    """DataFrame rows -> dataclass instances, keeping only declared fields."""
    names = {f.name for f in dataclasses.fields(cls)}
    return [cls(**{k: v for k, v in row.items() if k in names}) for row in df.to_dict("records")]

_TABLES = {  # csv name -> (record class, columns)
    "vessels": VesselRecord,
    "containers": ContainerRecord,
    "berths": BerthSpec,
    "yard_blocks": YardBlockSpec,
    "equipment": EquipmentSpec,
    "trains": TrainVisit,
    "gate_appointments": GateAppointment,
    "labor_shifts": LaborShift,
}


def load_dataset(data_dir: str) -> TerminalData:
    """Read all CSVs (+ optional parameters.json) from ``data_dir`` into record dataclasses and validate.

    Builds ``distances`` and ``weather``; runs ``validation.validate_data``.

    Raises:
        FileNotFoundError: missing table.
        ValueError: validation errors (message lists all).
    """
    from port_twin.data.validation import validate_data

    records: dict[str, list[Any]] = {}
    for name, cls in _TABLES.items():
        path = os.path.join(data_dir, f"{name}.csv")
        if not os.path.exists(path):
            raise FileNotFoundError(f"missing table '{name}.csv' in {data_dir}")
        records[name] = _to_records(pd.read_csv(path), cls)

    # distances: yard_berth_distance.csv (block_id, berth_id, distance_m)
    dist_path = os.path.join(data_dir, "yard_berth_distance.csv")
    distances: dict[tuple[str, str], float] = {}
    if os.path.exists(dist_path):
        for row in pd.read_csv(dist_path).to_dict("records"):
            distances[(str(row["block_id"]), str(row["berth_id"]))] = float(row["distance_m"])

    # weather: weather_hourly.csv -> [(wind_ms, rain_mm, visibility_km)] by hour
    weather: list[tuple[float, float, float]] = []
    wpath = os.path.join(data_dir, "weather_hourly.csv")
    if os.path.exists(wpath):
        wdf = pd.read_csv(wpath).sort_values("hour")
        weather = [(float(r["wind_ms"]), float(r["rain_mm"]), float(r["visibility_km"]))
                   for r in wdf.to_dict("records")]

    params_path = os.path.join(data_dir, "parameters.json")
    params = json.load(open(params_path)) if os.path.exists(params_path) else {}

    data = TerminalData(
        vessels=records["vessels"], containers=records["containers"], berths=records["berths"],
        yard_blocks=records["yard_blocks"], equipment=records["equipment"], trains=records["trains"],
        gate_appointments=records["gate_appointments"], labor_shifts=records["labor_shifts"],
        distances=distances, weather=weather, params=params)
    errors = validate_data(data)
    if errors:
        raise ValueError("dataset validation failed:\n" + "\n".join(errors))
    return data


def tables_from_demand(schedule: DemandSchedule) -> TerminalData:
    """Adapt a ``demand.model.DemandSchedule`` (+ topology) to the same TerminalData bundle.

    The engine then has ONE input type regardless of demand.mode.
    """
    from port_twin.data.schemas import (
        ContainerRecord,
        GateAppointment,
        TrainVisit,
        VesselRecord,
    )
    from port_twin.resources.topology import build_berth_specs, build_equipment_specs, build_yard_specs

    cfg = schedule.cfg
    if cfg is None:
        raise ValueError("DemandSchedule.cfg is required (set by demand.model.generate_demand)")
    dm: dict[tuple[str, str], float] = {}
    from port_twin.resources.topology import distance_matrix

    for (a, b), d in distance_matrix(cfg).items():
        dm[(a, b)] = d
    # keep only (block_id, berth_id) pairs
    berth_ids = {b.berth_id for b in build_berth_specs(cfg)}
    block_ids = {blk.id for blk in cfg.topology.yard_blocks}
    distances = {k: v for k, v in dm.items() if k[0] in block_ids and k[1] in berth_ids}

    def _records(df: pd.DataFrame, cls: type[Any]) -> list[Any]:
        return _to_records(df, cls)

    return TerminalData(
        vessels=_records(schedule.vessels, VesselRecord),
        containers=_records(schedule.containers, ContainerRecord),
        berths=build_berth_specs(cfg), yard_blocks=build_yard_specs(cfg),
        equipment=build_equipment_specs(cfg),
        trains=_records(schedule.trains, TrainVisit),
        gate_appointments=_records(schedule.gate_appointments, GateAppointment),
        labor_shifts=[], distances=distances, weather=[], params={})