"""Live-data synchronisation: turns the model into a true digital twin (Phase 9, optional).

Scope (see docs/LIMITATIONS.md): ETA re-synchronisation of known vessel calls is supported —
the vessel lifecycle reads ``record.actual_eta_h`` when its process spawns at ``run()``, so
rewriting the (frozen) record via ``dataclasses.replace`` BEFORE ``run()`` re-anchors arrivals
to the live feed. Mid-lifecycle state injection (a vessel already berthed at snapshot time,
yard inventory, equipment down-states, gate queues) is NOT yet supported and raises
``ValueError`` rather than silently desyncing the event log.
"""
from __future__ import annotations

import dataclasses
import json
from typing import Any

# Top-level snapshot keys understood by initialize_from_snapshot.
_SUPPORTED_KEYS = ("as_of_h", "vessels_at_anchor")
_DEFERRED_KEYS = ("berth_occupancy", "yard_inventory", "equipment_status", "gate_queue")


class StateSnapshotAdapter:
    """Reads the terminal's current state (TOS/gate/yard feeds) into an initial-condition snapshot."""

    def __init__(self, source: str) -> None:
        """``source``: path to a YAML or JSON snapshot file."""
        self.source = source

    def read_snapshot(self) -> dict:
        """Berth occupancy, vessels at anchor/with ETAs, yard inventory per block, equipment status, gate queue.

        The file must be a mapping; ``as_of_h`` (float, default 0.0) anchors all times. Optional
        keys: ``vessels_at_anchor`` (list of {vessel_id, eta_h}), ``berth_occupancy``
        ({berth_id: vessel_id}), ``yard_inventory`` ({block_id: teu}), ``equipment_status``
        ({equipment_id: state}), ``gate_queue`` (int). Unknown keys are rejected.
        """
        import yaml

        if self.source.endswith((".yml", ".yaml")):
            with open(self.source) as fh:
                data = yaml.safe_load(fh)
        else:
            with open(self.source) as fh:
                data = json.load(fh)
        if not isinstance(data, dict):
            msg = f"snapshot {self.source}: top level must be a mapping"
            raise ValueError(msg)
        allowed = set(_SUPPORTED_KEYS) | set(_DEFERRED_KEYS)
        unknown = set(data) - allowed
        if unknown:
            msg = f"snapshot {self.source}: unknown keys {sorted(unknown)}"
            raise ValueError(msg)
        snapshot: dict[str, Any] = {"as_of_h": float(data.get("as_of_h", 0.0))}
        for key in _SUPPORTED_KEYS[1:] + _DEFERRED_KEYS:
            if key in data:
                snapshot[key] = data[key]
        for anchor in snapshot.get("vessels_at_anchor", []):
            if "vessel_id" not in anchor or "eta_h" not in anchor:
                msg = f"snapshot {self.source}: vessels_at_anchor entries need vessel_id and eta_h"
                raise ValueError(msg)
        return snapshot


def initialize_from_snapshot(sim, snapshot: dict) -> None:
    """Warm-start a TerminalSimulation from a snapshot (no warm-up) for short-horizon what-if forecasting.

    Call AFTER ``sim.build()`` and BEFORE ``sim.run()`` (vessel processes read the re-anchored
    records at spawn). Known vessels get ``actual_eta_h`` resynced to ``eta_h - as_of_h``
    (clamped at 0); unknown ids are ignored (the feed may list calls outside the demand window).
    Deferred keys (``berth_occupancy``, ``yard_inventory``, ``equipment_status``,
    ``gate_queue``) are recorded on ``sim._snapshot_applied`` for reporting but NOT injected
    into live state — see the module docstring.
    """
    if not getattr(sim, "_built", False):
        msg = "initialize_from_snapshot: call sim.build() first"
        raise RuntimeError(msg)
    for key in _DEFERRED_KEYS:
        if key in snapshot:
            msg = (f"initialize_from_snapshot: '{key}' injection is not supported yet "
                   f"(recorded for reporting only would desync the log); see docs/LIMITATIONS.md")
            raise ValueError(msg)
    unknown = set(snapshot) - set(_SUPPORTED_KEYS)
    if unknown:
        msg = f"initialize_from_snapshot: unknown snapshot keys {sorted(unknown)}"
        raise ValueError(msg)

    as_of = float(snapshot.get("as_of_h", 0.0))
    ctx = sim.ctx
    for anchor in snapshot.get("vessels_at_anchor", []):
        vessel = ctx.vessels.get(str(anchor["vessel_id"]))
        if vessel is None:
            continue  # feed knows calls the demand window does not
        new_eta = max(0.0, float(anchor["eta_h"]) - as_of)
        vessel.record = dataclasses.replace(vessel.record,
                                            actual_eta_h=new_eta,
                                            scheduled_eta_h=min(float(vessel.record.scheduled_eta_h), new_eta))
    sim._snapshot_applied = dict(snapshot)  # noqa: SLF001 (documented warm-start marker)