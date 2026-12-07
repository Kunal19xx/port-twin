# Handover — Container Port Digital Twin (SimPy)

Snapshot date: after **Phase 4 completion** (yard/transport/gate/rail processes, vessel container
handover, invariants wired into health, yard/transport/gate/rail KPI modules).
Full test suite is GREEN: **88 passed, 1 skipped, 2 xfailed** (~95 s).

Read first: `README.md`, `docs/IMPLEMENTATION_GUIDE.md` (build order + rules),
`docs/MODEL_SPEC.md` (mathematical spec), `docs/ASSUMPTIONS.md` (A-xx IDs cited in docstrings).

---

## 1. Environment

- **Environment drift**: the project `.venv/` has no pytest — run tests with
  `/home/kunal/.venv/bin/python -m pytest -q` (Python 3.14.10). `ruff` and `mypy` are **not
  installed** in that interpreter; lint/type debt cannot be checked until an env with them exists.
- Recreate the project venv with:
  `~/.local/bin/uv venv .venv --python 3.12 && uv pip install -p .venv -e ".[dev]"`.
- No git repository initialized yet (consider `git init` before starting Phase 5).

## 2. Current state

| Phase | Scope | Status |
| --- | --- | --- |
| 1 | `rng.streams`, `distributions.*`, `config/{loader,overlay,validation}`, `disruptions/selectors`, `experiments/manifest` | ✅ done |
| 2 | `resources/*`, `metrics/{events,log}`, `demand/*`, `data/{loader,validation}`, `entities/*`, legacy `entities/{crane,vehicle}` | ✅ done |
| 3 | `sim/{engine,vessel_process,quay_process,context}`, `metrics/kpis/{base,vessel,quay}`, `verification/{queueing,degenerate}`, `experiments/{runner,replications}` | ✅ done; ruff + mypy clean on all touched files |
| 4 | `sim/{yard,transport,gate,rail,vessel step-5}_process.py`, `verification/invariants.py`, `metrics/kpis/{yard,transport,gate,rail}.py`, engine wiring | ✅ done (see §6) |
| 5 | `disruptions/{templates,effects,failures,weather,engine}`, `sim/labor.py`, weather wiring, engine `start_processes` | ✅ done (see §6a); all 7 scenario configs runnable from config only |
| 6–9 | see `docs/IMPLEMENTATION_GUIDE.md` build order | not started |

Remaining stubs: **77 `raise NotImplementedError` across 35 files** (down from 102/41).
Only 1 `tests/test_stubs_todo.py` test skips (`test_add_berth_reduces_wait` — statistical, needs
`experiments/compare.paired_difference`); 2 tests XFAIL on unimplemented stubs:
`experiments/scenarios.load_library`, `experiments/compare.paired_difference`.

**Phase 6 is next** (guide §10): `metrics/kpis/{labor,throughput,resilience,economics,
environment}.py`, cost model, `experiments/{scenarios,compare}` (flips the 2 XFAILs + skip).

## 3. How to verify

```bash
rm -rf runs/_reg runs/_test_mmc runs/_test_degen   # stale runs break resume/cache
.venv/bin/pytest                                   # must stay green
.venv/bin/pytest tests/verification tests/regression -q   # fast core
```

Ruff line-length is **110** (`pyproject.toml`). mypy is **strict**.
Only clean ruff/mypy on files you touch: the repo carries pre-existing debt in
unimplemented stubs (`data/generator.py` ~most mypy errors; `verification/invariants.py`
has N818/UP035 — leave both). Test files: `D101/D102/D103` suppressed per-file in pyproject.

## 4. Architecture facts you must know before editing

### SimPy resource convention (critical — caused the worst Phase-3 bug)
- `StatefulResource.request(priority=0)` returns a `_RequestCtx` used as:
  `with res.request() as admitted: yield admitted`. `__enter__` spawns the waiter process
  and returns the event; `__exit__` drops the holder.
- **The `with` block must span the ENTIRE resource stay.** Yielding the admit event alone
  releases the holder immediately → silently serializes "parallel" berths (this was the
  M/M/c failure: whole vessel stay lived inside `with berth.resource.request()`).
- Capacity is enforced via holder bookkeeping + `Process.interrupt(_StateInterrupt)`
  (retry loops catch `_StateInterrupt`), not `PreemptiveResource.capacity`.
- **Commit resources at decision time, not at admission time**: `berth.current_vessel =
  vessel` is set immediately when the berth decision is made, before suspending on the
  request, else a follower vessel double-commits the same berth.
- **Never wrap a monkeypatched/consumed generator function** with a non-generator wrapper:
  simpy fails with `ValueError: None is not a generator.`

### Vessel lifecycle (`sim/vessel_process.py::vessel_lifecycle`)
1. timeout to actual ETA → emit `vessel_arrival`; anchorage capacity check → divert.
2. `ctx.waiting.append(vessel)`; berth-decision loop (`policies/berth/decide`, FCFS by
   default); no polling — waits on `ctx.wait_for_berth_change(extra=...)`, woken by
   `ctx.notify_berth_changed()`. Berthed vessels are **removed from `ctx.waiting`**.
3. pilot/tug labor, `with berth.resource.request():` — the whole stay lives inside —
   tide/draft window wait, berthing time, emit `service_start` then `berth_start`,
   quay work (`quay_process.work_vessel`), export-cutoff wait, unberthing,
   emit `service_end` + `vessel_departure`, release, `_leave_anchorage`, notify.
- `service_start` marks berth admission (before berthing); `service_end` after unberthing →
  `vessel_service_mean_h` = full berth occupancy.

### Time/numerics traps already hit (do not regress)
- **Float tolerance 1e-9 m** everywhere tide-window feasibility is compared
  (`_tide_feasible`, `Berth.can_host`) — exact equality strands vessels.
- `math.logaddexp` **does not exist** — use `np.logaddexp` (Erlang-C in `verification/queueing.py`).
- `Constant` distributions consume **no randomness** (CRN requirement); thinning always
  consumes `rng.random()`; truncation via inverse-CDF (`scipy.truncnorm`), never clipping.
- `stable_hash` returns first 4 bytes of blake2b (must fit `SeedSequence(spawn_key=...)` < 2^32).

### Randomness (A-21, A-22)
- Only `ctx.rng(name)` streams; never `random` or global `np.random`.
- Streams keyed by **purpose + entity, never scenario** (adding a berth must not shift
  demand draws — there is a regression test for exactly this).

### Events & KPIs
- Processes never compute KPIs; they `ctx.emit(event_type, **fields)` (validated against
  `metrics/events.py::EVENT_FIELDS`). Engine computes KPIs from the event log ONLY.
- `EventLog.record` enforces monotone `t`; `to_dataframe()` casts `event_type` to category.
- Events DataFrame gotcha: most numeric columns come back **`object` dtype** — coerce with
  `pd.to_numeric` / the `_as_arrow` helper before pyarrow conversion.
- `costs` dict always carries `{"total_cost": 0.0}` (cost model is Phase 7) so the
  "components sum to total" invariant and replication row schema stay valid.
- One `working` state interval per QC service window (not per move) — per-move flicker
  wrecked `qc_utilization_mean`.

### Config / experiment plumbing
- `RunCfg.mode` literal is `{'steady_state', 'transient'}` — `"batch"` fails validation.
- `run_replications(cfg, n, out_dir, scenario_name, n_jobs=1, resume=True)`; resume keyed on
  manifest `config_hash`; `_run_one` returns `{"replication": rep, **kpis, **costs}`.
- Regression snapshot `tests/regression/baseline_kpis.json`: **full float precision**,
  relative tol 1e-6, no extra keys (test unpacks every entry as `(value, tol)`).
  Regenerate from 10 baseline replications if behavior legitimately changes.
- `verification/degenerate.py::mmc_berth_config` forces horizon 4000 h, warmup 0, mode
  transient; degenerate configs keep **all** `reliability.by_type` entries (MTBF → 1e9).
- Demand config lives at `cfg.demand`; the interarrival field is
  `vessel_interarrival_h` (not on `SimConfig` directly).

### Tooling quirks
- **The `edit` tool fails often on multi-line whitespace** in this repo — inline
  `python - <<'PYEOF'` scripts with `pathlib` string replacement were the reliable path.
- `docs/IMPLEMENTATION_GUIDE.md` prompt template: implement per docstrings, no signature
  changes, no magic numbers (everything from `SimConfig`), tests under `tests/unit/`.
- Tests treat `NotImplementedError` as XFAIL (conftest hookwrapper), so implementing a stub
  flips its test to pass.
- Avoid CamelCase import aliases (ruff N817/N814): e.g.
  `from port_twin.entities import equipment as eq`.

## 5. Baseline reference numbers (10 reps, `configs/baseline.yaml`)

- **Regenerated after Phase 5** (`tests/regression/baseline_kpis.json`): `berth_utilization_mean
  ≈ 0.209`, `qc_moves_total = 4007.5` (UNCHANGED — CRN held: demand draws untouched by
  weather/failures/labor streams), `qc_utilization_mean ≈ 0.0277`, `vessel_service_mean_h ≈ 3.138`,
  `vessel_turnaround_mean_h ≈ 10.76`, `vessel_wait_mean_h ≈ 0.209`, `total_cost = 0.0`.
  (Pre-Phase-5 values lived in git-less history: 0.248 / 4007.5 / 0.0382 / 3.048 / 12.64 / 0.239.)
- Baseline terminal: 4 berths B1–B4, 3 QCs each, 3 vessel classes (feeder/panamax/
  neopanamax), tide amp 0.8 m / period 12.42 h, horizon 336 h, warmup 24 h, seed 42.

## 6. Phase 4 outcomes and gotchas (read before Phase 5)

1. **`service_h` semantics**: `vessel_process` step 5 races all export ITV jobs against the ETD
cutoff (created up-front so ITVs parallelise) and sets `service_end = t_work_done + unberthing_h`
— cutoff/customs waits inflate *turnaround*, not *service*. The `vessel_departure` event carries
`service_h`; the KPI reads it (legacy fallback = event timestamps).
2. **RTG pool seeding**: `simpy.Store` capacity counts *items*, so `YardBlock.attach` seeds one
  item per RTG; otherwise `_lift_with_rtg` hangs forever on `rtg_pool.get()`.
3. **StateTracker same-instant transitions**: `track_state` now accepts `t == t0` (state change at
  the instant the previous one closes, e.g. next vessel admitted the moment a berth frees);
  zero-length intervals are filtered in `intervals()`. Rejecting `t <= t0` lost berth-occupancy
  intervals and broke the `berth_exclusivity` event/interval cross-check.
4. **Event-log growth**: `yard_blocked` fires on every wake-storm retry (54 k events on a 336 h
  baseline) — throttle it (rate-limit or aggregate) if log size ever matters.
5. **Gate compliance ≈ 0 is faithful**: the distribution factory clips `normal` at `min=0`, so
  arrival jitter is one-sided and no truck ever precedes its appointment.
6. **KPI conventions**: capacity TEU rides on `yard_in` events (`capacity_teu`); undefined KPIs
  are NaN, never 0; processes only `ctx.emit`, KPIs only read events + intervals (MODEL_SPEC §6.1).
7. Plausibility check (336 h baseline, seed 42): yard ρ per block 0.01–0.68 mean (Y1 ~0.68),
  ITV 0.13, gate lanes 0.51, rail track 0.30, RTG 0.02 — yard/gate plausible; ITV/RTG low at the
  synthetic `container_scale 0.15` dev setting.

## 6a. Phase 5 outcomes and gotchas (read before Phase 6)

1. **Sticky whole-lifecycle locks**: `StatefulResource.request(priority=0, sticky=True)` holders are
   NEVER preempted (berth lock for a vessel stay, rail-track lock for a train visit). Closures stop
   NEW admissions and the work resources (cranes are tagged group `berths` too), never a moored
   ship. `vessel_process` gates `berth_start` on `berth.resource.when_available()` so no
   `berth_start` fires during a closure (statistical test `test_cyclone_closes_berths_and_recovers`).
2. **Simpy interrupt type trap**: `proc.interrupt(cause)` throws a BARE `simpy.Interrupt` with
   `cause` attached — `except _StateInterrupt` never catches it. `StatefulResource._interrupt`
   builds a simpy `Interruption` event and swaps its `_value` so the thrown type IS `_StateInterrupt`.
   A-19 retry loops exist in transport/gate/rail `_rs_move`; `truck_visit`/`train_visit` rely on
   sticky locks instead.
3. **Event ordering vs invariants**: `breakdown_start`/`weather_stop`/`maintenance_start` are emitted
   BEFORE the constraint drops capacity, because `check_resource_never_exceeds_effective_capacity`
   compares down-event counts vs the last `resource_state` capacity. That check now compares against
   the FIRST-seen (base) capacity per resource — closures legitimately drive effective capacity to 0
   without emitting a down-event.
4. **Tracker dimension split**: `StatefulResource._log_state` tracks availability intervals on
   `'<id>#state'`, keeping the occupancy/busy chain ('occupied'/'working'/'idle') on `'<id>'` —
   otherwise closures break the `berth_exclusivity` event/interval occupancy cross-check.
   `equipment_downtime` KPI reads any entity, so it just sees `#state` keys.
5. **Weather visibility model**: `vis = clip(10 - 0.02*rain², 0.5, 10)` km — an earlier
   `10 - 2*rain` blocked vessel movements for 1/3 of all hours (rain gamma(2,2) is heavy). Low
   visibility blocks the vessel DECISION loop via `ctx.vessel_move_blocked` +
   `ctx.wait_for_vessel_movement_resume()` (no polling, no berth constraint).
6. **Labor pool usage contract**: `ev = ctx.labor.acquire(role, 1); yield ev; ...;
   ctx.labor.release(role, ev)`. `vessel_process` originally never released pilot/tug_crew → pools
   exhausted after 4 calls and the quay jammed (berth_start=3 in 336 h). Gate/rail/transport release
   correctly (finally blocks).
7. Latent bugs fixed en route: `resource_state` event no longer carries out-of-vocabulary `cause`
   (cause lives on `#state` intervals); `gate_lanes_in/out` + `rail_track` are now REGISTERED in the
   registry (selector groups `gate`/`rail` resolve).
8. Scenarios verified from config only, rep 0, zero invariant violations: quay_crane_strike,
   cyclone_closure, compound_cyclone_strike_surge, qc_go_slow, cyber_outage, add_one_berth,
   demand_growth_25. Baseline rep wall time ≈ 2 s; full test suite ≈ 95 s (ignore statistical for
   speed); `rm -rf runs/_reg` before regression checks (resume cache).

## 7. Suggested next actions (Phase 6)

1. `metrics/kpis/{labor,throughput,resilience,economics,environment,health}.py` + cost model
   (costs currently stub `total_cost: 0.0`). Labor KPIs read `labor_level`/`labor_shortfall`
   events + `labor:<role>#<slot>` working intervals; resilience reads `disruption_start/end`,
   `breakdown_*`, `weather_stop/resume` events and `'<id>#state` downtime intervals.
2. `experiments/{scenarios,compare}` — flips the last 2 XFAILs and the single remaining
   `test_stubs_todo` skip.
3. Keep `tests/invariants/test_invariants.py` (now incl. `test_yard_capacity_never_exceeded`)
   and `tests/regression/test_determinism_and_crn.py` as the acceptance gate; the regression
   snapshot was regenerated in Phase 5 (see §5).

## 8. Things deliberately NOT done (do not "fix" these)

- Legacy duplicate files were **kept and implemented per docstrings** on explicit user
  instruction: `config.py`, `metrics/kpis.py`, `metrics/collector.py`, `metrics/costs.py`,
  `entities/crane.py`, `entities/vehicle.py`, `sim/disruptions.py`, duplicate
  `config/baseline.yaml`, `prototypes/minimal_sim.py`.
- All data is synthetic → reports carry **NOT VALIDATED** status (A-24).
- Pre-existing ruff (~627 findings) / mypy (~239 errors) debt in unimplemented stub files
  is out of scope per phase.