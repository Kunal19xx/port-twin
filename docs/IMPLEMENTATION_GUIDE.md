# Implementation guide (for the local LLM)

## Rules for every module
1. Replace `raise NotImplementedError` only; keep signatures/docstrings (change a signature => update docs + tests).
2. No magic numbers: every rate/threshold comes from `SimConfig` (gist §10.9). No `random`/global `np.random`:
   randomness only via `ctx.rng(name)` (stream names = purpose + entity, never scenario; A-21).
3. Processes never compute KPIs; they `ctx.emit(...)` events (vocabulary: `metrics/events.py`).
4. Engine depends on `policies.base` ABCs and `resources.stateful` only. Disruptions act only via `Constraint`.
5. Type-annotate (mypy strict), Google docstrings (ruff D). Unit-test each function you implement.
6. Done = module's tests XPASS/pass, `ruff`, `mypy`, and no new XFAIL regressions.

## Build order (Phase = gist §9; exit criterion in brackets)
| # | Modules | Exit |
| --- | --- | --- |
| 1 | `rng.streams`, `distributions.*`, `config.loader/overlay/validation`, `experiments.manifest` | `tests/unit` all green; invalid configs rejected |
| 2 | `resources.stateful/registry/topology`, `metrics.events/log`, `demand.*`, `data.loader/validation`, `entities.*` | determinism + CRN tests green |
| 3 | `sim.vessel_process`, `quay_process`, `engine` (berth+QC slice only, others stubbed no-ops), `metrics.kpis.vessel/quay`, `verification.queueing/degenerate` | degenerate + M/M/c tests; cross-check vs `prototypes/minimal_sim.py` within CI |
| 4 | `sim.yard/transport/gate/rail`, `entities.yard/rail`, remaining KPIs, `verification.invariants` | conservation holds; utilisations plausible (rho 0.3-0.9) |
| 5 | `disruptions.*`, `sim.labor`, weather, failures | cyclone/strike/breakdown scenarios run from config only |
| 6 | `policies.*` | identical-policy => identical events |
| 7 | `metrics.aggregate/economics/finance/kpis.resilience`, `experiments.*`, `analysis.*` | auto report with CIs |
| 8 | `data.ingest/history`, `calibration.*`, `validation.*` | baseline within tolerance of hold-out; expert sign-off |
| 9 | `optimization`, `dashboard`, `sync` | optional |

## Prompt template per file
"Implement `<file>` exactly per docstrings. Context: docs/ASSUMPTIONS.md IDs cited in docstrings, `config/schema.py`.
Return only the code. Do not change signatures. Add tests under `tests/unit/`."

## Event ordering note
SimPy ties at equal time resolve in scheduling order; use `priority` for preemption and keep deterministic tie-breaks
(sorted ids) in every policy, else same-seed reproducibility breaks.
