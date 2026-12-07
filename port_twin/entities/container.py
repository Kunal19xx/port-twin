"""Container entity (conservation is checked on these, see verification.invariants)."""
from __future__ import annotations

from port_twin.data.schemas import ContainerRecord

# Legal location transitions: location -> set of reachable locations.
_LEGAL_TRANSITIONS: dict[str, set[str]] = {
    "vessel": {"quay", "departed"},          # discharge / restow; empties may leave as ballast
    "quay": {"itv", "vessel", "departed"},   # load via ITV; transshipment back on board
    "itv": {"yard", "quay", "gate", "rail"},  # in transit between nodes
    "yard": {"itv", "gate", "train", "rail", "departed"},
    "gate": {"yard", "train", "itv", "departed"},
    "train": {"yard", "departed"},
    "departed": set(),
}


class Container:
    """location in {vessel, quay, itv, yard, gate, train, departed}; block_id; slot; timestamps {event: t}."""

    def __init__(self, record: ContainerRecord) -> None:
        """Imports start on 'vessel', exports at 'gate'/'train', transshipment on 'vessel'."""
        self.record = record
        self.container_id = record.container_id
        self.teu = record.teu
        if record.flow == "export":
            self.location = "train" if record.inland_mode == "rail" else "gate"
        else:  # import and transshipment
            self.location = "vessel"
        self.block_id: str | None = None
        self.slot: tuple[int, int, int] | None = None  # (bay, row, tier); None outside a yard block
        self.timestamps: dict[str, float] = {}

    def move_to(self, location: str, t: float) -> None:
        """Legal-transition table enforced (e.g. vessel->quay->itv->yard); illegal => RuntimeError."""
        if location not in _LEGAL_TRANSITIONS.get(self.location, set()):
            msg = f"illegal container move {self.location} -> {location} for {self.container_id}"
            raise RuntimeError(msg)
        self.location = location
        if location != "yard":
            self.block_id = None
            self.slot = None
        self.record_timestamp(f"{location}_in", t)

    def record_timestamp(self, name: str, t: float) -> None:
        """Set-once; ValueError on overwrite."""
        if name in self.timestamps:
            msg = f"timestamp '{name}' already set for {self.container_id}"
            raise ValueError(msg)
        self.timestamps[name] = t

    @property
    def dwell_h(self) -> float:
        """yard_out - yard_in; ValueError if incomplete (right-censored, A-26)."""
        if "yard_in" not in self.timestamps or "yard_out" not in self.timestamps:
            msg = f"dwell incomplete for {self.container_id} (right-censored, A-26)"
            raise ValueError(msg)
        return self.timestamps["yard_out"] - self.timestamps["yard_in"]