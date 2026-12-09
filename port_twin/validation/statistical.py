"""Statistical validation tests. Gist §7 Validation."""
from __future__ import annotations

import numpy as np


def ks_compare(sim_samples: np.ndarray, hist_samples: np.ndarray) -> dict:
    """Two-sample KS: statistic, p-value; plus Wasserstein distance and quantile table (effect size).

    NaN/inf observations are dropped. ``quantile_table`` compares the 10/25/50/75/90/95/99 percentiles
    of both samples so a large Wasserstein can be localised. Returns
    ``{ks_stat, ks_p, wasserstein, n_sim, n_hist, quantile_table: [{q, sim, hist, diff}]}``.
    """
    import scipy.stats as st

    sim = _finite(sim_samples)
    hist = _finite(hist_samples)
    if len(sim) < 2 or len(hist) < 2:
        raise ValueError("ks_compare needs at least 2 finite observations per sample")
    ks = st.ks_2samp(sim, hist)
    qs = np.array([0.10, 0.25, 0.50, 0.75, 0.90, 0.95, 0.99])
    sim_q = np.quantile(sim, qs)
    hist_q = np.quantile(hist, qs)
    return {
        "ks_stat": float(ks.statistic),
        "ks_p": float(ks.pvalue),
        "wasserstein": float(st.wasserstein_distance(sim, hist)),
        "n_sim": int(len(sim)),
        "n_hist": int(len(hist)),
        "quantile_table": [{"q": float(q), "sim": float(a), "hist": float(b), "diff": float(a - b)}
                           for q, a, b in zip(qs, sim_q, hist_q, strict=True)],
    }


def within_tolerance(sim_mean: float, ci: tuple, observed: float, rel_tol: float) -> dict:
    """pass iff observed in CI or |sim-observed|/observed <= rel_tol; return reasoning dict.

    Acceptance follows docs/VERIFICATION_VALIDATION.md: the historical mean is accepted when it
    falls inside the simulation's confidence interval OR the relative deviation of the simulation
    mean from the observation is within ``rel_tol``. Returns
    ``{pass, sim_mean, observed, ci, rel_err, reason}`` where ``reason`` names the accepted criterion.
    """
    sim_mean, observed = float(sim_mean), float(observed)
    lo, hi = float(ci[0]), float(ci[1])
    rel_err = abs(sim_mean - observed) / abs(observed) if observed != 0 else float("inf")
    if not np.isfinite(rel_err):
        return {"pass": False, "sim_mean": sim_mean, "observed": observed, "ci": (lo, hi),
                "rel_err": rel_err, "reason": "observed == 0 (relative error undefined)"}
    if lo <= observed <= hi:
        return {"pass": True, "sim_mean": sim_mean, "observed": observed, "ci": (lo, hi),
                "rel_err": rel_err, "reason": "observed inside simulation CI"}
    if rel_err <= float(rel_tol):
        return {"pass": True, "sim_mean": sim_mean, "observed": observed, "ci": (lo, hi),
                "rel_err": rel_err, "reason": f"relative error {rel_err:.3f} <= tol {rel_tol}"}
    return {"pass": False, "sim_mean": sim_mean, "observed": observed, "ci": (lo, hi),
            "rel_err": rel_err, "reason": f"observed outside CI and rel err {rel_err:.3f} > tol {rel_tol}"}


def _finite(samples: np.ndarray) -> np.ndarray:
    arr = np.asarray(samples, float).ravel()
    return arr[np.isfinite(arr)]