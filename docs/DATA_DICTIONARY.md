# Data dictionary
Canonical tables = records in `port_twin/data/schemas.py` (vessels, containers, berths, yard_blocks, equipment,
trains, gate_appointments, labor_shifts, weather_hourly). Times in hours since dataset t0.

**Real-data needs (Phase 0):** vessel call log (ETA, ATA, ATB, ATD, LOA, draft, moves by flow); gate transactions
(in/out timestamps, appointment); equipment failure/repair records; crane move timestamps (productivity); yard inventory
snapshots (occupancy, dwell); shift rosters and absenteeism; weather/tide series; rail timetable and actuals; past disruption log.
Each table: owner, extraction query, period covered, known biases (censoring, clock errors) recorded in `data.ingest.data_quality_report`.
