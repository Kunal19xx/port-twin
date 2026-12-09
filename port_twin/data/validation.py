"""Input validation for TerminalData (replay/historical inputs)."""
from __future__ import annotations

from collections import Counter
from typing import Any

from port_twin.data.schemas import TerminalData

_REQUIRED_NUMERIC = {
    "vessels": ["loa_m", "draft_m", "scheduled_eta_h", "actual_eta_h", "est_service_h", "scheduled_etd_h"],
    "containers": ["size_ft", "teu", "weight_t", "ready_h", "hold_release_h"],
    "berths": ["length_m", "depth_m", "x_position_m", "max_cranes", "installed_cranes"],
    "yard_blocks": ["bays", "rows", "tiers", "capacity_teu", "reefer_slots", "x_position_m",
                    "dist_gate_m", "dist_rail_m"],
    "equipment": ["rate_per_h", "mtbf_h", "mttr_h", "hourly_cost"],
    "trains": ["arrival_h", "departure_h", "track", "slot_capacity_teu"],
    "gate_appointments": ["appointment_h", "actual_arrival_h"],
    "labor_shifts": ["start_h", "end_h", "planned_headcount", "available_headcount"],
}


def validate_data(data: TerminalData) -> list[str]:
    """Return error strings (empty list == valid).

    Checks: unique ids per table; every container.vessel_id exists; import/export counts equal vessel move
    counts; rail containers reference existing trains; every (block, berth) distance present; times >= 0;
    ETD > ETA; MTBF/MTTR > 0; weather covers horizon; labor rows cover every role/shift; no NaN in
    required columns.
    """
    errors: list[str] = []

    def _ids(rows: list[Any], attr: str, table: str) -> set[str]:
        vals = [getattr(r, attr) for r in rows]
        counts = Counter(vals)  # O(n); vals.count per unique id was O(n^2) on big tables
        dupes = sorted(d for d, c in counts.items() if c > 1)
        for d in dupes:
            errors.append(f"{table}: duplicate {attr} '{d}'")
        return set(vals)

    vessel_ids = _ids(data.vessels, "vessel_id", "vessels")
    _ids(data.containers, "container_id", "containers")
    _ids(data.berths, "berth_id", "berths")
    _ids(data.yard_blocks, "block_id", "yard_blocks")
    _ids(data.equipment, "equipment_id", "equipment")
    _ids(data.trains, "train_id", "trains")
    train_ids = {t.train_id for t in data.trains}

    # container -> vessel / train references
    for c in data.containers:
        if c.vessel_id not in vessel_ids:
            errors.append(f"containers: {c.container_id} references unknown vessel {c.vessel_id}")
        if c.inland_mode == "rail" and c.train_id and c.train_id not in train_ids:
            errors.append(f"containers: {c.container_id} references unknown train {c.train_id}")

    # per-vessel counts == move counts
    imp: dict[str, int] = {}
    exp: dict[str, int] = {}
    for c in data.containers:
        if c.flow == "import":
            imp[c.vessel_id] = imp.get(c.vessel_id, 0) + 1
        elif c.flow == "export":
            exp[c.vessel_id] = exp.get(c.vessel_id, 0) + 1
    for v in data.vessels:
        if imp.get(v.vessel_id, 0) != v.discharge_moves:
            errors.append(f"vessels: {v.vessel_id} discharge_moves={v.discharge_moves} "
                          f"but {imp.get(v.vessel_id, 0)} import containers")
        if exp.get(v.vessel_id, 0) != v.load_moves:
            errors.append(f"vessels: {v.vessel_id} load_moves={v.load_moves} "
                          f"but {exp.get(v.vessel_id, 0)} export containers")
        if v.scheduled_etd_h <= v.actual_eta_h:
            errors.append(f"vessels: {v.vessel_id} scheduled_etd_h <= actual_eta_h")

    # times >= 0
    horizon = 0.0
    for v in data.vessels:
        for f in ("scheduled_eta_h", "actual_eta_h", "scheduled_etd_h"):
            if getattr(v, f) < 0:
                errors.append(f"vessels: {v.vessel_id}.{f} < 0")
        horizon = max(horizon, v.scheduled_etd_h)
    for c in data.containers:
        if c.ready_h < 0:
            errors.append(f"containers: {c.container_id} ready_h < 0")
        elif c.customs_hold and c.hold_release_h < c.ready_h:
            errors.append(f"containers: {c.container_id} held but hold_release_h < ready_h")

    # equipment MTBF/MTTR
    for e in data.equipment:
        if e.mtbf_h <= 0 or e.mttr_h <= 0:
            errors.append(f"equipment: {e.equipment_id} mtbf/mttr must be > 0")

    # distances: every (block, berth)
    for blk in data.yard_blocks:
        for b in data.berths:
            if (blk.block_id, b.berth_id) not in data.distances:
                errors.append(f"distances: missing ({blk.block_id}, {b.berth_id})")

    # weather covers horizon (index by hour)
    if data.weather and horizon > len(data.weather):
        errors.append(f"weather: covers {len(data.weather)}h but horizon needs {horizon:.0f}h")

    # labor rows cover every role/shift present in the table
    roles = {r.role for r in data.labor_shifts}
    shifts = {(r.day, r.shift) for r in data.labor_shifts}
    for role in sorted(roles):
        for day, shift in sorted(shifts):
            if not any(r.role == role and r.day == day and r.shift == shift for r in data.labor_shifts):
                errors.append(f"labor_shifts: missing role '{role}' day {day} shift {shift}")

    # NaN in required columns
    for table, fields in _REQUIRED_NUMERIC.items():
        rows = getattr(data, table)
        for r in rows:
            for f in fields:
                val = getattr(r, f)
                if isinstance(val, float) and val != val:
                    errors.append(f"{table}: {getattr(r, table[:-1] + '_id', r)} column '{f}' is NaN")
    return errors