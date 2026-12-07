"""Live-data synchronisation: turns the model into a true digital twin (Phase 8, optional)."""
from __future__ import annotations


class StateSnapshotAdapter:
    """Reads the terminal's current state (TOS/gate/yard feeds) into an initial-condition snapshot."""

    def read_snapshot(self) -> dict:
        """Berth occupancy, vessels at anchor/with ETAs, yard inventory per block, equipment status, gate queue."""
        raise NotImplementedError("StateSnapshotAdapter.read_snapshot")


def initialize_from_snapshot(sim, snapshot: dict) -> None:
    """Warm-start a TerminalSimulation from a snapshot (no warm-up) for short-horizon what-if forecasting."""
    raise NotImplementedError("sync.live.initialize_from_snapshot")
