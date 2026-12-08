"""Sensitivity analysis. Gist §7."""
from __future__ import annotations

import os
import re

import pandas as pd

from port_twin.config.schema import SimConfig

# DistSpec numeric fields perturbed proportionally when the base value is a distribution dict.
_DIST_FIELDS = ("mean", "value", "scale")


def _apply_overrides(base_cfg: SimConfig, overrides: dict) -> SimConfig:
    """Dict-form override + revalidate (same path as scenario overlays)."""
    from port_twin.config.overlay import apply_overrides

    merged = apply_overrides(base_cfg.model_dump(), overrides)
    merged.pop("_overlay_warnings", None)
    return SimConfig.model_validate(merged)


def _scale_value(value, factor: float):
    """Scale a plain number, or a DistSpec dict's numeric location fields (mean/value/scale)."""
    if isinstance(value, dict):
        out = dict(value)
        for field in _DIST_FIELDS:
            if isinstance(out.get(field), (int, float)):
                out[field] = float(out[field]) * factor
        return out
    return float(value) * factor


def _safe(name: str) -> str:
    """Scenario-name-safe token (no path separators)."""
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", str(name))


def _mean_kpi(cfg: SimConfig, kpi: str, reps: int, out_dir: str, scenario: str) -> tuple[float, float]:
    """(mean, t-CI half-width) of ``kpi`` over ``reps`` replications."""
    import numpy as np

    from port_twin.experiments.replications import run_replications

    df = run_replications(cfg, reps, out_dir=out_dir, scenario_name=_safe(scenario))
    values = pd.to_numeric(df[kpi], errors="coerce").dropna().to_numpy(dtype=float)
    if not len(values):
        return float("nan"), float("nan")
    mean = float(np.mean(values))
    if len(values) < 2:
        return mean, float("nan")
    from scipy import stats

    t_crit = float(stats.t.ppf(0.975, len(values) - 1))
    return mean, float(t_crit * np.std(values, ddof=1) / np.sqrt(len(values)))


def one_at_a_time(base_cfg, parameters: dict, kpi: str, reps: int, delta: float = 0.1) -> pd.DataFrame:
    """Perturb each parameter +-delta (relative) with CRN; return effect on KPI (tornado data: low, high, swing).

    ``parameters``: {config path: base value | DistSpec dict}. Same seed/replication indices across
    all runs => paired/CRN. Returns one row per parameter with ``low``, ``high`` (mean KPI at
    base*(1-+delta)), ``swing`` (high-low), and ``effect_low``/``effect_high`` vs the unperturbed mean.
    """
    out_dir = os.path.join("runs", "sensitivity")
    base_mean, _ = _mean_kpi(base_cfg, kpi, reps, out_dir, "oat_base")
    rows: list[dict] = []
    for path, value in parameters.items():
        low_cfg = _apply_overrides(base_cfg, {path: _scale_value(value, 1.0 - delta)})
        high_cfg = _apply_overrides(base_cfg, {path: _scale_value(value, 1.0 + delta)})
        low_mean, _ = _mean_kpi(low_cfg, kpi, reps, out_dir, f"oat_{path}_low")
        high_mean, _ = _mean_kpi(high_cfg, kpi, reps, out_dir, f"oat_{path}_high")
        rows.append({"parameter": path, "base_value": float(value) if isinstance(value, (int, float))
                     else None, "base_mean": base_mean, "low": low_mean, "high": high_mean,
                     "swing": high_mean - low_mean,
                     "effect_low": low_mean - base_mean, "effect_high": high_mean - base_mean})
    return pd.DataFrame(rows)


def _sobol_samples(parameters: dict, n_samples: int, seed: int):
    """Saltelli design matrices (A, B, and one AB per parameter). SALib when available, else qmc.Sobol."""
    import numpy as np

    paths = list(parameters)
    d = len(paths)
    try:
        from SALib.analyze import sobol as _sobol  # noqa: F401  (availability probe)
        from SALib.sample import saltelli

        problem = {"num_vars": d,
                   "names": paths,
                   "bounds": [[float(parameters[p]["min"]), float(parameters[p]["max"])] for p in paths]}
        u = saltelli.sample(problem, int(n_samples), calc_second_order=False, seed=seed)
        a, b = u[: int(n_samples)], u[int(n_samples): 2 * int(n_samples)]
        ab = [u[2 * int(n_samples) + j * int(n_samples): 2 * int(n_samples) + (j + 1) * int(n_samples)]
              for j in range(d)]
        return paths, np.asarray(a), np.asarray(b), ab
    except ImportError:
        from scipy.stats import qmc

        sampler = qmc.Sobol(d=d, scramble=True, seed=int(seed))
        unit = sampler.random_base2(m=max(1, int(np.ceil(np.log2(2 * n_samples)))))
        half = len(unit) // 2
        a, b = unit[:half], unit[half: 2 * half]
        # Saltelli (2002): B columns permuted independently per row; AB_j swaps A's column j into B.
        b = b.copy()
        for j in range(d):
            perm = (np.arange(half) + j + 1) % half
            b[perm, j] = a[:, j]
        ab = []
        for j in range(d):
            m = a.copy()
            m[:, j] = b[:, j]
            ab.append(m)
        return paths, a, b, ab


def sobol_indices(base_cfg, parameters: dict, kpi: str, n_samples: int, reps: int) -> pd.DataFrame:
    """Global S1/ST via SALib (Saltelli sampling) over parameter ranges; replications averaged per design point."""
    import numpy as np

    out_dir = os.path.join("runs", "sensitivity")
    paths, a, b, ab = _sobol_samples(parameters, n_samples, seed=int(base_cfg.run.seed))
    bounds = [(float(parameters[p]["min"]), float(parameters[p]["max"])) for p in paths]

    def evaluate(unit: np.ndarray, tag: str) -> np.ndarray:
        out = np.empty(len(unit))
        for i in range(len(unit)):
            overrides = {p: bounds[j][0] + unit[i, j] * (bounds[j][1] - bounds[j][0])
                         for j, p in enumerate(paths)}
            cfg = _apply_overrides(base_cfg, overrides)
            mean, _ = _mean_kpi(cfg, kpi, reps, out_dir, f"sobol_{tag}_{i}")
            out[i] = mean
        return out

    f_a, f_b = evaluate(a, "a"), evaluate(b, "b")
    f_ab = [evaluate(m, f"ab{j}") for j, m in enumerate(ab)]
    all_f = np.concatenate([f_a, f_b])
    var = float(np.var(all_f))
    if not np.isfinite(var) or var == 0.0:
        return pd.DataFrame([{"parameter": p, "S1": float("nan"), "ST": float("nan")}
                             for p in paths])
    rows = []
    for j, p in enumerate(paths):
        s1 = float(np.mean(f_b * (f_ab[j] - f_a)) / var)
        st = float(0.5 * np.mean((f_a - f_ab[j]) ** 2) / var)
        rows.append({"parameter": p, "S1": s1, "ST": st})
    return pd.DataFrame(rows)


def tornado_plot(df: pd.DataFrame, path: str) -> None:
    """Save tornado chart (``one_at_a_time`` output: bars span low..high per parameter)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    data = df.copy()
    data["span"] = (data.high - data.low).abs()
    data = data.sort_values("span")
    fig, ax = plt.subplots(figsize=(8.0, max(2.5, 0.6 * len(data))))
    y = range(len(data))
    for i, (_, r) in enumerate(data.iterrows()):
        lo, hi = sorted((float(r.low), float(r.high)))
        ax.barh(i, hi - lo, left=lo, color="#1f77b4", edgecolor="black", linewidth=0.5)
    ax.set_yticks(list(y))
    ax.set_yticklabels(data.parameter, fontsize=8)
    ax.axvline(float(data.base_mean.iloc[0]) if "base_mean" in data and data.base_mean.notna().any()
               else 0.0, color="k", linestyle="--", linewidth=0.8, label="base")
    ax.set_xlabel("KPI mean")
    ax.set_title("Tornado diagram (one-at-a-time, ±delta)")
    ax.legend(loc="lower right", fontsize=7)
    fig.tight_layout()
    import os

    os.makedirs(os.path.dirname(os.path.abspath(path)) or ".", exist_ok=True)
    fig.savefig(path)
    plt.close(fig)