"""Rail and road visitors."""
from __future__ import annotations

from port_twin.data.schemas import GateAppointment, TrainVisit


class Train:
    """Runtime train visit: spec, track, loaded_teu, rolled (list of container ids), delay_h."""

    def __init__(self, spec: TrainVisit) -> None:
        """Track from the spec; loads, rolls and delay start empty."""
        self.spec = spec
        self.train_id = spec.train_id
        self.track = spec.track
        self.loaded_teu = 0
        self.rolled: list[str] = []
        self.delay_h = 0.0
        self.t_arrival: float | None = None


class Truck:
    """Runtime external truck: appointment, t_gate_in, t_gate_out, wait_h, turnaround_h, on_time flag."""

    def __init__(self, appointment: GateAppointment) -> None:
        """All runtime fields start unset; ``on_time`` becomes True at exit."""
        self.appointment = appointment
        self.truck_id = appointment.truck_id
        self.container_id = appointment.container_id
        self.direction = appointment.direction
        self.t_gate_in: float | None = None
        self.t_gate_out: float | None = None
        self.wait_h = 0.0
        self.turnaround_h = 0.0
        self.on_time = False