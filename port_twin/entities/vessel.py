"""Vessel entity."""
from __future__ import annotations

from port_twin.data.schemas import VesselRecord

STATUSES = {"scheduled", "anchorage", "berthing", "working", "completed", "departed", "diverted"}


class Vessel:
    """Runtime vessel call.

    status in {scheduled, anchorage, berthing, working, completed, departed, diverted};
    timestamps t_arrival, t_berth_start, t_service_start, t_service_end, t_departure; berth_id; cranes;
    remaining_discharge/load; rolled_boxes.
    """

    def __init__(self, record: VesselRecord) -> None:
        """Status 'scheduled', timestamps None, remaining_* = record counts."""
        self.record = record
        self.vessel_id = record.vessel_id
        self.status = "scheduled"
        self.t_arrival: float | None = None
        self.t_berth_start: float | None = None
        self.t_service_start: float | None = None
        self.t_service_end: float | None = None
        self.t_departure: float | None = None
        self.berth_id: str | None = None
        self.cranes: int = 0
        self.remaining_discharge = record.discharge_moves
        self.remaining_load = record.load_moves
        self.rolled_boxes: list[str] = []

    @property
    def loa_m(self) -> float:
        """Length overall from the call record (convenience for berth checks)."""
        return self.record.loa_m

    @property
    def draft_m(self) -> float:
        """Draft from the call record (convenience for berth/tide checks)."""
        return self.record.draft_m

    @property
    def waiting_time_h(self) -> float:
        """t_berth_start - t_arrival; ValueError if not berthed."""
        if self.t_berth_start is None or self.t_arrival is None:
            msg = f"vessel {self.vessel_id} not berthed yet; waiting time undefined"
            raise ValueError(msg)
        return self.t_berth_start - self.t_arrival

    @property
    def turnaround_h(self) -> float:
        """t_departure - t_arrival; ValueError if not departed."""
        if self.t_departure is None or self.t_arrival is None:
            msg = f"vessel {self.vessel_id} not departed yet; turnaround undefined"
            raise ValueError(msg)
        return self.t_departure - self.t_arrival

    def is_done(self) -> bool:
        """remaining_discharge == remaining_load == 0."""
        return self.remaining_discharge == 0 and self.remaining_load == 0


