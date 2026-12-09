# Handover — mmc slowness fix session (invariants / pandas deepcopy)

Date: this session (uncommitted work on top of `17d1b7f`).
Scope: continued the "M/M/c test takes too long / internal pandas deepcopy" bug from the
previous session. **The root cause was found and fixed in code, but the final verification
runs were interrupted — nothing in this handover is test-confirmed (see §4).**

---

## 1. The bug (root cause)

One M/M/c replication (`c=3`, 4000 h horizon, ~960 vessels, wide event frame ~47 columns)
took **~65 s**, of which **~58 s was `copy.deepcopy` called from pandas `__finalize__`**,
triggered by `iterrows()` (24,888 calls in one rep — 151 M deepcopy invocations under
cProfile). Every `iterrows` call deepcopies the row's pandas metadata; on a wide frame
that is ~8 ms/row.

Hotspots (cProfile on one rep, before fix):

| Location | Share | Cause |
| --- | --- | --- |
| `verification/invariants.py::check_container_conservation` | ~26 s | `yard_events.iterrows()` over ~12 k container rows |
| `verification/invariants.py::check_yard_capacity` | ~26 s | `moves.iterrows()` over ~12 k yard rows |
| `verification/invariants.py::check_interval_integrity` | small | `ivs.iterrows()` per entity group |
| `experiments/runner.py::_as_arrow` | ~7 s | `df.copy()` + per-column Python `isinstance` loops |

The sim core itself is only ~5 s; **invariants were ~90 % of the runtime**.

## 2. What was changed

### `port_twin/verification/invariants.py` (main fix)
- **New `_first_times(events)`**: one zip-pass over `.tolist()` columns building
  `(event_type, entity_id) -> earliest t`. Called once per checker, dict reused.
  **No `events.attrs` memoisation** (see §3 — that was a previous-session trap).
- **Deleted `_time` helper** (now unused; callers use the `first_times` dict directly).
- `check_container_conservation`: replaced `pd.concat` + `iterrows` with a list-comp of
  `(t, et, cid, blk)` tuples + `list.sort` by t. Guarded with
  `if "container_id" in events.columns` (short runs carry no container-level columns).
- `check_yard_capacity`: same pattern — filter frame once, `sort_values("t")`, then zip
  `.tolist()` over `event_type / block_id / teu`.
- `check_interval_integrity`: `zip(ivs["t0"].tolist(), ivs["t1"].tolist())` instead of
  `iterrows`.
- `_berth_stays` (previous session): zip over columns instead of `iterrows`;
  **added `if starts.empty: return stays` guard** — a 12 h tiny-run test emits no
  `service_start`, so the optional `berth_id` column doesn't exist and the unconditional
  column access raised `KeyError: 'berth_id'` (surfaced as CLI rc=2 instead of rc=1 in
  `tests/unit/test_phase8.py::test_cli_validate_writes_report`).

### Result (measured, unprofiled)
One `c=3` replication: **65 s → 2.76 s**. `tests/verification + tests/invariants`
ran green after the fix (11 tests) — but that was before the `starts.empty` guard.

### `port_twin/experiments/replications.py` + `tests/verification/test_mmc.py`
(previous session, unchanged by me): `run_replications(..., n_jobs=8)` via
`ProcessPoolExecutor` with **spawn** context; test uses `n_jobs=8`. A 30-rep run took
**18.3 s wall** in a direct script (verified).

## 3. Traps discovered (do not regress)

1. **Never store DataFrames in `pd.DataFrame.attrs`.** pandas `concat`/`__finalize__`
   compares `attrs` with `==`; a cached DataFrame there makes the comparison return a
   DataFrame → `ValueError: truth value is ambiguous` (this broke
   `tests/invariants/test_invariants.py::test_yard_capacity_never_exceeded`). Also
   pyarrow refuses **tuple keys** in attrs ("Could not serialize attrs ... not tuple"
   warning on every parquet write). Hence: no attrs caching at all in invariants.
2. **`iterrows` on the wide event frame is the perf cliff** — always zip `.tolist()`s.
3. **Optional event columns don't exist on short runs**: guard every optional column
   access (`container_id`, `block_id`, `berth_id`, `teu`) with an emptiness/column check
   before `.tolist()`. Same convention as the earlier fix in `metrics/kpis/throughput.py`.
4. **spawn workers can't run from stdin/heredoc** and the calling script needs
   `if __name__ == "__main__":` (a probe script without it got `BrokenProcessPool`).
5. Tooling: run tests with `/home/kunal/.venv/bin/python -m pytest` (project `.venv`
   has no pytest). Each bash call here seems capped ~3 min — run long suites with
   `nohup ... &` + poll, or rely on `resume` caching (`runs/_test_mmc` etc.).

## 4. Current state / NOT verified

- Full-suite run after the invariants rewrite: **interrupted before completion** by the
  harness 3-min limit. Last full-suite result (before the `_berth_stays` guard fix):
  everything green **except** `tests/unit/test_phase8.py::test_cli_validate_writes_report`
  (`assert 2 == 1`, the `KeyError: 'berth_id'` above). The guard for that is written
  but **untested**.
- A follow-up run of `tests/unit/test_phase8.py tests/invariants tests/verification`
  was also interrupted. **First task for the next session:**

```bash
cd /home/kunal/Projects/terminal_twin_project
rm -rf runs/_reg runs/_test_mmc runs/_test_degen
nohup /home/kunal/.venv/bin/python -m pytest -q --durations=10 > /tmp/full_log.txt 2>&1 &
# poll: tail /tmp/full_log.txt ; expect ~1-2 min, 1 failure earlier, should now be 0
```

- Leftover debris to clean if present: `runs/_prof`, `runs/_probe_mmc`, `_probe_mmc.py`,
  `/tmp/phase8_repro`, stray `runs/_timing_probe`.
- Expected per-test budgets after fix: mmc test < 20 s (30 reps / 8 jobs × ~2.8 s),
  everything else < 10 s. If a rep is slow again, cProfile `run_once` first — the
  deepcopy-from-`iterrows` signature is the tell.

## 5. Remaining perf debt (optional)

- `experiments/runner.py::_as_arrow` (~s per rep): `df.copy()` + per-column Python
  loops over object columns; could vectorise the bool/numeric coercion.
- Sim core ~2-5 s/rep is now the dominant cost; further gains need sim-side work,
  not pandas.