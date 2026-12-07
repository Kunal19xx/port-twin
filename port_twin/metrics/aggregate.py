"""Across-replication statistics. Gist §6 (mean, median, p95, CI), §7."""
from __future__ import annotations

import numpy as np
import pandas as pd


def summarize_replications(df: pd.DataFrame, confidence: float = 0.95) -> pd.DataFrame:
    """Per KPI: mean, median, p95, sd, Student-t CI half-width, relative half-width, n. NaN-aware (report
    the number of replications where the KPI was undefined)."""
    rows: dict[str, dict[str, float]] = {}
    for col in df.columns:
        values = pd.to_numeric(df[col], errors="coerce").dropna().to_numpy()
        n_undefined = int(pd.to_numeric(df[col], errors="coerce").isna().sum())
        n = len(values)
        if n == 0:
            rows[str(col)] = {"mean": np.nan, "median": np.nan, "p95": np.nan, "sd": np.nan,
                              "ci_half": np.nan, "rel_half": np.nan, "n": 0, "n_undefined": n_undefined}
            continue
        mean = float(np.mean(values))
        sd = float(np.std(values, ddof=1)) if n > 1 else np.nan
        ci_half = np.nan
        if n > 1 and np.isfinite(sd):
            from scipy import stats

            t_crit = float(stats.t.ppf(0.5 + confidence / 2.0, n - 1))
            ci_half = t_crit * sd / np.sqrt(n)
        rel = (ci_half / abs(mean)) if np.isfinite(ci_half) and mean != 0 else np.nan
        rows[str(col)] = {"mean": mean, "median": float(np.median(values)),
                          "p95": float(np.percentile(values, 95)), "sd": sd, "ci_half": ci_half,
                          "rel_half": rel, "n": float(n), "n_undefined": float(n_undefined)}
    return pd.DataFrame.from_dict(rows, orient="index")


def pooled_percentile(per_rep_samples: list, q: float) -> float:
    """Percentile over pooled samples vs mean of per-rep percentiles: document which is reported (A-27).

    This function returns the POOLED percentile (all samples concatenated); the mean of per-rep
    percentiles is a different estimator and MODEL_SPEC §6.3 documents pooled as the reported one.
    """
    pooled = np.concatenate([np.asarray(s, dtype=float).ravel() for s in per_rep_samples if len(s)])
    if not len(pooled):
        return float("nan")
    return float(np.percentile(pooled, q))