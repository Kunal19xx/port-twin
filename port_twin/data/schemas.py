"""Typed record schemas matching the CSV files produced by the generator."""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class VesselRecord:
    """One row of vessels.csv. Times in hours; actual_eta_h is the *realised* arrival
    (scheduled_eta_h + stochastic delay); planners only 'know' scheduled_eta_h until arrival."""
    vessel_id: str; name: str; vessel_class: str; loa_m: float; draft_m: float
    scheduled_eta_h: float; actual_eta_h: float; discharge_moves: int; load_moves: int
    priority: int; max_cranes: int; est_service_h: float; scheduled_etd_h: float


@dataclass(frozen=True)
class ContainerRecord:
    """One row of containers.csv. flow in {'import','export'}; inland_mode in {'truck','rail'};
    ready_h = gate-in/train-arrival time (export) or planned pickup/train departure slot (import);
    hold_release_h >= ready_h when customs_hold is True; train_id '' for trucks."""
    container_id: str; vessel_id: str; size_ft: int; teu: int; cargo_type: str; weight_t: float
    flow: str; inland_mode: str; ready_h: float; customs_hold: bool; hold_release_h: float; train_id: str


@dataclass(frozen=True)
class BerthSpec:
    """Row of berths.csv."""
    berth_id: str; length_m: float; depth_m: float; x_position_m: float; max_cranes: int; installed_cranes: int


@dataclass(frozen=True)
class YardBlockSpec:
    """Row of yard_blocks.csv."""
    block_id: str; bays: int; rows: int; tiers: int; capacity_teu: int; reefer_slots: int
    dg_allowed: bool; x_position_m: float; dist_gate_m: float; dist_rail_m: float


@dataclass(frozen=True)
class EquipmentSpec:
    """Row of equipment.csv. type in {'QC','RTG','ITV','RS'}; rate_per_h = moves/h
    (QC, RTG, RS) or metres/min (ITV)."""
    equipment_id: str; type: str; home: str; rate_per_h: float; mtbf_h: float; mttr_h: float; hourly_cost: float


@dataclass(frozen=True)
class TrainVisit:
    """Row of trains.csv."""
    train_id: str; arrival_h: float; departure_h: float; track: int; slot_capacity_teu: int


@dataclass(frozen=True)
class GateAppointment:
    """Row of gate_appointments.csv. direction 'IN' (export delivery) or 'OUT' (import pickup)."""
    truck_id: str; container_id: str; direction: str; appointment_h: float; actual_arrival_h: float


@dataclass(frozen=True)
class LaborShift:
    """Row of labor_shifts.csv."""
    day: int; shift: int; start_h: float; end_h: float; role: str; planned_headcount: int; available_headcount: int


@dataclass
class TerminalData:
    """In-memory bundle of all validated input data.

    Attributes: one list of records per table (see classes above), a
    `distances` dict {(block_id, berth_id): metres}, a `weather` list of
    (wind_ms, rain_mm, visibility_km) indexed by hour, and `params` (parameters.json).
    """
    vessels: List[VesselRecord]
    containers: List[ContainerRecord]
    berths: List[BerthSpec]
    yard_blocks: List[YardBlockSpec]
    equipment: List[EquipmentSpec]
    trains: List[TrainVisit]
    gate_appointments: List[GateAppointment]
    labor_shifts: List[LaborShift]
    distances: Dict[tuple[str, str], float]
    weather: List[tuple[float, float, float]]  # (wind_ms, rain_mm, visibility_km)
    params: dict[str, object]
