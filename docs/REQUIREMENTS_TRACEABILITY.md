# Requirements traceability (gist -> code -> test)

| Gist | Requirement | Module(s) | Test |
| --- | --- | --- | --- |
| §2.1, §10.9 | One config, no magic numbers | `config/schema.py`, `validation` | `test_config_schema.py` |
| §2.2, §3.3 | Scenario = overlay; single/sweep/compound | `config/overlay.py`, `experiments/scenarios.py` | `test_overlay.py`, `test_scenarios.py` |
| §2.3, §4.5 | Pluggable policies | `policies/*` | `test_policies.py`, identical-policy test |
| §2.4, §8 | Common random numbers; child streams | `rng/streams.py`, `demand/model.py` | `test_streams.py`, `test_determinism_and_crn.py` |
| §2.5 | Everything is an event; KPIs from log | `metrics/events.py`, `log.py`, `kpis/*` | log completeness invariant |
| §2.6, §8 | Manifest, hash, versions | `experiments/manifest.py`, `config/loader.py` | `test_manifest_hash.py` |
| §2.7, §7 | Calibration/validation | `calibration/*`, `validation/*` | V&V plan |
| §3.2 | Distribution registry | `distributions/*` | `test_distributions.py` |
| §4.4 | Generic resource states; disruption engine | `resources/stateful.py`, `disruptions/*` | `test_stateful_resource.py`, cyclone test |
| §5 | Scenario catalog by config | `configs/`, `event_templates.yaml` | `test_every_scenario_resolves...`; `SCENARIO_CATALOG.md` |
| §5 analysis modes | Sensitivity, stress, break-even, MC, recovery | `experiments/sensitivity.py`, `analysis_modes.py`, `kpis/resilience.py` | to add in Phase 7 |
| §6 | KPIs (+CI, p95) | `metrics/kpis/*`, `aggregate.py` | `KPI_DEFINITIONS.md`, bounds test |
| §6 health | Warm-up, convergence, conservation | `analysis/*`, `kpis/health.py`, `verification/invariants.py` | `test_invariants.py` |
| §7 verification | Degenerate, M/M/c | `verification/*` | `test_mmc.py`, `test_degenerate.py` |
| §8 | Parquet log, parallel, resumable, caching | `metrics/log.py`, `replications.py`, `cache.py` | integration (Phase 7) |
| §8 | CLI, reports, Gantt | `cli.py`, `reporting.py` | `test_cli.py` |
| §9 Phase 8 | Optimisation, dashboard, live sync | `optimization/`, `dashboard/`, `sync/` | optional |
