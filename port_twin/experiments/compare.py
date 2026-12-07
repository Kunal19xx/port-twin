"""Paired comparison against baseline. Gist §7: effect sizes + CIs, not just p-values."""
from __future__ import annotations

import numpy as np
import pandas as pd


def paired_difference(base: pd.Series, scn: pd.Series, confidence: float = 0.95) -> dict:
    """Align on replication index; d = scn - base; return mean_diff, ci_low, ci_high, pct_diff, cohen_dz
    (mean(d)/sd(d)), paired-t p-value, Wilcoxon p-value, n. Raise if indices differ (CRN broken)."""
    from scipy import stats

    if not base.index.equals(scn.index):
        raise ValueError("paired comparison needs identical replication indices (CRN broken): "
                         f"{list(base.index)[:5]}... vs {list(scn.index)[:5]}...")
    d = (scn - base).to_numpy(dtype=float)
    d = d[np.isfinite(d)]
    n = len(d)
    if n == 0:
        raise ValueError("no finite paired differences")
    mean_base = float(np.nanmean(base.to_numpy(dtype=float)))
    out = {"n": n, "mean_diff": float(np.mean(d)), "pct_diff": float("nan"),
           "ci_low": float("nan"), "ci_high": float("nan"), "cohen_dz": float("nan"),
           "p_paired_t": float("nan"), "p_wilcoxon": float("nan")}
    if mean_base != 0:
        out["pct_diff"] = out["mean_diff"] / abs(mean_base)
    sd = float(np.std(d, ddof=1)) if n > 1 else float("nan")
    if n > 1 and np.isfinite(sd) and sd > 0:
        t_crit = float(stats.t.ppf(0.5 + confidence / 2.0, n - 1))
        out["ci_low"] = out["mean_diff"] - t_crit * sd / np.sqrt(n)
        out["ci_high"] = out["mean_diff"] + t_crit * sd / np.sqrt(n)
        out["cohen_dz"] = out["mean_diff"] / sd
        out["p_paired_t"] = float(stats.ttest_rel(scn.to_numpy(dtype=float),
                                                  base.to_numpy(dtype=float)).pvalue)
        if np.any(d != 0):
            out["p_wilcoxon"] = float(stats.wilcoxon(d).pvalue)
        else:
            out["p_wilcoxon"] = 1.0
    return out


def compare_to_baseline(results: dict, baseline: str = "baseline") -> pd.DataFrame:
    """results {scenario: replications DataFrame} -> long table (scenario, kpi, base_mean, scn_mean, paired stats)."""
    if baseline not in results:
        raise KeyError(f"baseline scenario '{baseline}' missing from results")
    base_df = results[baseline]
    rows: list[dict] = []
    for scenario, scn_df in results.items():
        if scenario == baseline:
            continue
        kpis = sorted(set(base_df.columns) & set(scn_df.columns))
        for kpi in kpis:
            try:
                stats_ = paired_difference(base_df[kpi], scn_df[kpi])
            except ValueError:
                stats_ = {"n": 0, "mean_diff": float("nan"), "ci_low": float("nan"),
                          "ci_high": float("nan"), "pct_diff": float("nan"), "cohen_dz": float("nan"),
                          "p_paired_t": float("nan"), "p_wilcoxon": float("nan")}
            rows.append({"scenario": scenario, "kpi": kpi,
                         "base_mean": float(pd.to_numeric(base_df[kpi], errors="coerce").mean()),
                         "scn_mean": float(pd.to_numeric(scn_df[kpi], errors="coerce").mean()),
                         **stats_})
    return pd.DataFrame(rows)


_UTIL_PREFIXES = {"berth": "berth", "qc": "qc", "yard": "yard", "itv": "itv", "transport": "itv",
                  "gate": "gate", "rail": "rail"}


def _subsystem_metrics(df: pd.DataFrame) -> dict:
    """{subsystem: value} from utilisation-ish KPI columns present in a replications frame."""
    out: dict[str, float] = {}
    means = df.apply(pd.to_numeric, errors="coerce").mean()
    for sub, _ in _UTIL_PREFIXES.items():
        matches = [c for c in means.index if sub in str(c).lower() and "util" in str(c).lower()]
        if matches:
            out[sub] = float(np.nanmean([float(means[c]) for c in matches]))
    return out


def bottleneck_analysis(results: dict, baseline: str = "baseline") -> pd.DataFrame:
    """Per scenario: utilisation/queue of berth, QC, yard, ITV, gate, rail; flag 'binding constraint' (highest
    utilisation or longest queue) and where it moved vs baseline (gist §10.7)."""
    rows: list[dict] = []
    base_metrics = _subsystem_metrics(results[baseline]) if baseline in results else {}
    base_binding = max(base_metrics, key=base_metrics.get) if base_metrics else None
    for scenario, df in results.items():
        metrics = _subsystem_metrics(df)
        binding = max(metrics, key=metrics.get) if metrics else None
        rows.append({"scenario": scenario,
                     **{f"util_{k}": v for k, v in sorted(metrics.items())},
                     "binding_constraint": binding,
                     "baseline_binding": base_binding,
                     "moved": binding != base_binding if binding and base_binding else False})
    return pd.DataFrame(rows)


def economic_impact(results: dict, base_cfg, scn_cfgs: dict, baseline: str = "baseline") -> pd.DataFrame:
    """Per scenario: delta margin, annualised, capex (finance.scenario_capex), NPV, payback, cost/TEU."""
    from port_twin.metrics.finance import annualized_cost, npv, payback_years, scenario_capex

    rows: list[dict] = []
    if baseline not in results:
        raise KeyError(f"baseline scenario '{baseline}' missing from results")
    base_margin = float(pd.to_numeric(results[baseline]["margin"], errors="coerce").mean()) \
        if "margin" in results[baseline].columns else float("nan")
    for scenario, scn_cfg in scn_cfgs.items():
        df = results.get(scenario)
        if df is None:
            continue
        scn_margin = float(pd.to_numeric(df["margin"], errors="coerce").mean()) \
            if "margin" in df.columns else float("nan")
        delta = scn_margin - base_margin
        capex = scenario_capex(base_cfg, scn_cfg)
        annual = annualized_cost(capex, scn_cfg.costs.capex_life_years, scn_cfg.costs.discount_rate)
        teu = float(pd.to_numeric(df["throughput_teu"], errors="coerce").mean()) \
            if "throughput_teu" in df.columns else float("nan")
        rows.append({"scenario": scenario, "delta_margin": delta, "annualized_capex": annual,
                     "capex": capex, "npv": npv(delta, capex, scn_cfg.costs.discount_rate,
                                                scn_cfg.costs.analysis_horizon_years),
                     "payback_years": payback_years(capex, delta),
                     "cost_per_teu": (float(pd.to_numeric(df["total_cost"], errors="coerce").mean()) / teu)
                     if teu and np.isfinite(teu) and teu > 0 else float("nan")})
    return pd.DataFrame(rows)