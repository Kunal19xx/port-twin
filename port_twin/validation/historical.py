"""Hold-out validation of baseline vs history. Phase 7 exit criterion."""
from __future__ import annotations

import math
from typing import Any

import numpy as np


def validate_baseline(sim_replications, history) -> dict:
    """For each KPI in history.holdout_kpis: ``within_tolerance`` + KS on distributions (vessel waits, gate times,
    dwell) -> {kpi: result, 'overall_pass': bool}. Must use data NOT used in calibration.

    ``sim_replications`` is the per-replication summary DataFrame (rows = replications, columns =
    KPI names, as produced by ``experiments.replications.run_replications``). For every KPI with a
    hold-out target: a 95% CI is built from the replication means (t-distribution) and checked with
    ``validation.statistical.within_tolerance`` against ``history.tolerance`` (default 15%). When
    ``history.samples[kpi]`` exists AND a simulation sample column ``<kpi>_samples`` is present in
    ``sim_replications.attrs["samples"]`` (per-observation sim draws), a two-sample KS is run and its
    non-rejection (p >= 0.05) is required for that KPI to pass.
    """
    from port_twin.validation.statistical import ks_compare, within_tolerance

    results: dict[str, Any] = {}
    sim_samples: dict = dict(getattr(sim_replications, "attrs", {}).get("samples", {}))
    overall = True
    for kpi, observed in history.holdout_kpis.items():
        if kpi not in sim_replications.columns:
            results[kpi] = {"pass": False, "reason": f"KPI '{kpi}' missing from sim_replications"}
            overall = False
            continue
        values = np.asarray(sim_replications[kpi].dropna().to_numpy(float))
        n = len(values)
        mean = float(values.mean()) if n else float("nan")
        ci = _ci95(values)
        tol = float(history.tolerance.get(kpi, 0.15))
        wt = within_tolerance(mean, ci, float(observed), tol)
        entry: dict[str, Any] = {"tolerance": wt, "rel_tol": tol, "sim_mean": mean, "n_reps": n}
        if kpi in history.samples and kpi + "_samples" in sim_samples:
            ks = ks_compare(sim_samples[kpi + "_samples"], history.samples[kpi])
            ks_pass = ks["ks_p"] >= 0.05
            entry["ks"] = {**ks, "pass": ks_pass}
            wt_pass = wt["pass"]
        else:
            entry["ks"] = {"skipped": "no simulation samples for distribution test"}
            wt_pass = wt["pass"]
        entry["pass"] = bool(wt_pass) and entry["ks"].get("pass", True)
        overall = overall and entry["pass"]
        results[kpi] = entry
    results["overall_pass"] = bool(overall)
    return results


def _ci95(values: np.ndarray) -> tuple[float, float]:
    """95% CI of the mean via the t-distribution (nan-safe)."""
    import scipy.stats as st

    values = values[np.isfinite(values)]
    n = len(values)
    if n < 2:
        return (float("nan"), float("nan"))
    mean = float(values.mean())
    half = float(st.t.ppf(0.975, n - 1) * values.std(ddof=1) / math.sqrt(n))
    return (mean - half, mean + half)