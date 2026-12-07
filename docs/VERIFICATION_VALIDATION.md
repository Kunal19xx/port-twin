# Verification & validation plan

**Verification (built right):** unit tests per function; invariants at end of every run (berth exclusivity, time order,
container conservation, yard capacity, interval integrity, utilisation in [0,1], resource never above effective capacity);
degenerate cases (one vessel/berth hand-calc); M/M/c berth subsystem vs Erlang-C (c=1,2,3; rho 0.6-0.8; 30 reps, within CI or 5%);
determinism (same seed => identical event log); CRN (adding a berth leaves vessel arrivals identical); regression
snapshot of baseline KPIs; policy-swap identity; cross-check against `prototypes/minimal_sim.py` on the berth-crane slice.

**Validation (right model):** data via `data.ingest` -> chronological split into calibration / hold-out
(`data.history.split_periods`). Calibrate distributions (`calibration.fit`) and unobservables (`calibration.tune`) on
calibration only. Accept when hold-out KPIs within agreed tolerance, KS tests on vessel wait / gate time / dwell not
rejected AND Wasserstein small, disruption replay reproduces peak queue and recovery time, and operations staff sign the
review pack (`validation.expert_review`).

| Acceptance criterion | Threshold (to agree in Phase 0) | Status |
| --- | --- | --- |
| Mean vessel wait vs hold-out | +-15% | not started |
| Throughput TEU/day | +-5% | not started |
| Berth utilisation | +-5 pp | not started |
| Gate turnaround mean / p95 | +-15% / +-25% | not started |
| Replication relative CI half-width | <= 5% | not started |

Until all rows pass, every report carries the banner **NOT VALIDATED - synthetic inputs (A-24)**.
