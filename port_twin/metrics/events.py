"""Canonical event vocabulary + schema.

Gist §2.5: every state change is an event; KPIs derive from the log only.
"""
from __future__ import annotations

import enum
from typing import Any


class EventType(str, enum.Enum):
    """Closed vocabulary; adding a KPI should never need a new simulation run, so log richly."""

    VESSEL_ARRIVAL = "vessel_arrival"
    VESSEL_DIVERTED = "vessel_diverted"
    BERTH_START = "berth_start"
    SERVICE_START = "service_start"
    SERVICE_END = "service_end"
    VESSEL_DEPARTURE = "vessel_departure"
    QC_MOVE = "qc_move"
    CONTAINER_ROLLED = "container_rolled"
    YARD_IN = "yard_in"
    YARD_OUT = "yard_out"
    YARD_BLOCKED = "yard_blocked"
    REHANDLE = "rehandle"
    ITV_JOB = "itv_job"
    TRUCK_GATE_IN = "truck_gate_in"
    TRUCK_GATE_OUT = "truck_gate_out"
    TRAIN_ARRIVAL = "train_arrival"
    TRAIN_DEPARTURE = "train_departure"
    TRAIN_DELAY = "train_delay"
    RAIL_ROLLED = "rail_rolled"
    RESOURCE_STATE = "resource_state"
    BREAKDOWN_START = "breakdown_start"
    BREAKDOWN_END = "breakdown_end"
    MAINTENANCE_START = "maintenance_start"
    MAINTENANCE_END = "maintenance_end"
    WEATHER_STOP = "weather_stop"
    WEATHER_RESUME = "weather_resume"
    DISRUPTION_START = "disruption_start"
    DISRUPTION_END = "disruption_end"
    LABOR_LEVEL = "labor_level"
    LABOR_SHORTFALL = "labor_shortfall"
    QUEUE_SAMPLE = "queue_sample"  # periodic sampler: anchorage, gate, yard, backlog


# Required columns per event type, e.g. {"qc_move": ["crane_id","vessel_id","container_id"]}.
EVENT_FIELDS: dict[str, list[str]] = {
    "vessel_arrival": ["vessel_class", "scheduled_eta_h", "actual_eta_h", "priority"],
    "vessel_diverted": ["vessel_class", "wait_h"],
    "berth_start": ["berth_id"],
    "service_start": ["berth_id", "cranes"],
    "service_end": ["berth_id"],
    "vessel_departure": ["berth_id", "wait_h", "service_h", "turnaround_h"],
    "qc_move": ["crane_id", "vessel_id", "container_id", "move_type", "teu"],
    "container_rolled": ["container_id", "from_vessel_id", "to_vessel_id"],
    "yard_in": ["container_id", "block_id", "teu", "capacity_teu"],
    "yard_out": ["container_id", "block_id", "teu"],
    "yard_blocked": ["block_id", "containers"],
    "rehandle": ["container_id", "block_id"],
    "itv_job": ["job_id", "container_id", "from_node", "to_node", "distance_m",
                  "empty_m", "loaded_m", "wait_h", "lateness_h"],
    "truck_gate_in": ["truck_id", "container_id", "wait_h", "on_time"],
    "truck_gate_out": ["truck_id", "container_id", "turnaround_h"],
    "train_arrival": ["train_id", "track"],
    "train_departure": ["train_id", "teu", "track", "dwell_h"],
    "train_delay": ["train_id", "delay_h"],
    "rail_rolled": ["container_id", "train_id", "to_train_id"],
    "resource_state": ["resource_id", "kind", "state", "capacity", "productivity"],
    "breakdown_start": ["resource_id"],
    "breakdown_end": ["resource_id", "mttr_h"],
    "maintenance_start": ["resource_id"],
    "maintenance_end": ["resource_id", "duration_h"],
    "weather_stop": ["resource_id", "wind_ms"],
    "weather_resume": ["resource_id", "wind_ms"],
    "disruption_start": ["event_id", "target"],
    "disruption_end": ["event_id", "target"],
    "labor_level": ["role", "shift", "available", "planned"],
    "labor_shortfall": ["role", "shift", "missing", "wait_h"],
    "queue_sample": ["queue_id", "length"],
}

# Columns EventLog/emit itself owns (never "extra" for a type).
_CORE_FIELDS = {"t", "event_type", "entity_type", "entity_id"}


def validate_event(event_type: str, fields: dict[str, Any]) -> None:
    """Raise ValueError if required fields are missing/extra (strict in tests, cheap in production)."""
    et = event_type.value if isinstance(event_type, EventType) else str(event_type)
    if et not in EVENT_FIELDS:
        raise ValueError(f"unknown event type '{et}'")
    required = EVENT_FIELDS[et]
    allowed = _CORE_FIELDS | set(required)
    missing = [f for f in required if f not in fields]
    if missing:
        raise ValueError(f"event '{et}' missing fields {missing}")
    extra = [k for k in fields if k not in allowed]
    if extra:
        raise ValueError(f"event '{et}' has unknown fields {extra}")