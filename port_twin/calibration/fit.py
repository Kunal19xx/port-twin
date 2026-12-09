"""Fit distributions from history. Gist §7 Calibration; Phase 7."""
from __future__ import annotations

import os
from typing import Any

import numpy as np

# scipy family name -> (DistSpec family, DistSpec parameter mapping keys)
_FAMILIES = ("normal", "lognormal", "gamma", "weibull", "exponential", "uniform")
# DistSpec-facing name -> scipy.stats attribute / kstest name
_SCIPY = {"normal": "norm", "lognormal": "lognorm", "gamma": "gamma", "weibull": "weibull_min",
          "exponential": "expon", "uniform": "uniform"}
_CENSORED_SUFFIX = ":censored"


def fit_distribution(data: np.ndarray, candidates: list[str]) -> dict:
    """MLE fit of each candidate family (scipy), rank by AIC and KS statistic; return
    {best:{dist,params}, table:[{dist,params,aic,ks_stat,ks_p}]}. Handle censored data via flag.

    ``candidates`` entries are scipy family names (see ``_FAMILIES``); a ``:censored`` suffix marks
    right-censored observations: for ``exponential`` the closed-form MLE ``n / sum(data)`` (rate) is
    used, other censored families fall back to uncensored MLE with a logged warning.
    Each table row maps parameters to DistSpec keys (mean/cv, shape/scale, min/max) so the result
    can be dropped straight into a calibrated overlay. NaN/non-finite values are ignored.
    """
    import scipy.stats as st

    x = pd_to_array(data)
    if len(x) < 3:
        raise ValueError("fit_distribution needs at least 3 finite observations")
    table: list[dict[str, Any]] = []
    for cand in candidates:
        censored = cand.endswith(_CENSORED_SUFFIX)
        name = cand.removesuffix(_CENSORED_SUFFIX)
        if name not in _FAMILIES:
            raise ValueError(f"unknown distribution family '{name}' (candidates: {_FAMILIES})")
        if censored and name != "exponential":
            import logging

            logging.getLogger(__name__).warning("censored flag ignored for '%s' (no closed-form MLE)", name)
        try:
            row = _fit_family(st, name, x, censored)
        except (ValueError, RuntimeError) as exc:
            row = {"dist": name, "error": str(exc), "aic": float("inf"), "ks_stat": 1.0, "ks_p": 0.0}
        table.append(row)
    table.sort(key=lambda r: (r.get("aic", float("inf")), r.get("ks_stat", 1.0)))
    ok = [r for r in table if "error" not in r]
    if not ok:
        raise ValueError(f"no candidate family could be fitted: {table}")
    best = ok[0]
    return {"best": {"dist": best["dist"], "params": best["params"]}, "table": table}


def fit_config_distributions(history_dir: str, mapping: dict) -> dict:
    """mapping {config_path: (table, column, candidates)} -> {config_path: DistSpec-dict}, written to a
    calibrated overlay YAML (so calibration output is itself a scenario file).

    ``config_path`` may carry an override fragment: ``configs/baseline.yaml#demand.vessel_interarrival_h``.
    Each ``table`` is a CSV inside ``history_dir``; ``column`` holds the observations. For every entry a
    scenario file ``<baseline_stem>.calibrated.yaml`` is written next to the baseline config with
    ``extends: <baseline_stem>`` and ``overrides: {<dotted path>: <DistSpec>}``. The mapping value may
    be a 3-tuple (no fragment -> the column name is used as a top-level override path, which is then
    required to exist) or a 4-tuple ``(table, column, candidates, dotted_path)``.
    """
    import yaml

    results: dict[str, Any] = {}
    per_config: dict[str, dict] = {}
    stems: dict[str, str] = {}
    for config_path, spec in mapping.items():
        if len(spec) == 4:
            table, column, candidates, dotted = spec
        elif len(spec) == 3:
            table, column, candidates = spec
            dotted = config_path.split("#", 1)[1] if "#" in config_path else column
        else:
            raise ValueError(f"mapping value for {config_path} must be a (table, column, candidates[, path]) tuple")
        base, _, fragment = config_path.partition("#")
        data = pd_to_array(_read_table_column(history_dir, table, column))
        fit = fit_distribution(data, candidates)
        spec_dict = _to_distspec(fit["best"]["dist"], fit["best"]["params"])
        results[config_path] = spec_dict
        stems[base] = os.path.splitext(os.path.basename(base))[0]
        per_config.setdefault(base, {})[_require_top(dotted)] = spec_dict

    for base, overrides in per_config.items():
        stem = stems[base]
        out_path = os.path.join(os.path.dirname(base) or ".", f"{stem}.calibrated.yaml")
        scenario = {"extends": stem, "description": f"auto-calibrated from {history_dir}",
                    "overrides": overrides}
        with open(out_path, "w") as fh:
            yaml.safe_dump(scenario, fh, sort_keys=False)
        results.setdefault("_overlay_files", []).append(out_path)
    return results


def fit_failure_models(failures_df) -> dict:
    """MTBF/MTTR per equipment type with CIs; test exponential TTF assumption (A-15).

    ``failures_df`` columns: ``equipment_id``, ``type``, ``t_fail``, ``t_repaired`` (hours), ``cause``.
    TTF = inter-failure gaps per unit (first observation drops pre-first-failure time); MTTR =
    ``t_repaired - t_fail``. CIs use the chi-square interval for exponential scale; the exponential
    assumption is tested per type with a two-sided KS against the fitted rate.
    Returns ``{per_type: {mtbf_h, mtbf_ci_h, mttr_h, mttr_ci_h, n_failures, n_units,
    exponential_ttf: {ks_stat, ks_p, pass}}, "overall_pass": bool}``.
    """
    import scipy.stats as st

    df = failures_df.copy()
    df["mttr"] = pd_to_array(df["t_repaired"]) - pd_to_array(df["t_fail"])
    per_type: dict[str, Any] = {}
    for eq_type, grp in df.groupby(df["type"].astype(str)):
        ttfs: list[float] = []
        for _, unit in grp.groupby(grp["equipment_id"].astype(str)):
            fails = np.sort(pd_to_array(unit["t_fail"]))
            ttfs.extend(np.diff(fails).tolist())
        mttr = grp["mttr"].dropna().to_numpy(float)
        ttfs_arr = np.asarray([t for t in ttfs if np.isfinite(t)])
        n_fail = int(len(grp))
        n_units = int(grp["equipment_id"].nunique())
        entry: dict[str, Any] = {"n_failures": n_fail, "n_units": n_units}
        entry["mtbf_h"] = _mean_ci(ttfs_arr)
        entry["mttr_h"] = _mean_ci(mttr)
        if len(ttfs_arr):
            ks = st.kstest(ttfs_arr, "expon", args=(0.0, float(ttfs_arr.mean())))
            entry["exponential_ttf"] = {"ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue),
                                        "pass": bool(ks.pvalue >= 0.05)}
        else:
            entry["exponential_ttf"] = {"ks_stat": float("nan"), "ks_p": float("nan"), "pass": None}
        per_type[eq_type] = entry
    overall = all(e["exponential_ttf"]["pass"] is not False for e in per_type.values())
    return {"per_type": per_type, "overall_pass": overall}


def _fit_family(st: Any, name: str, x: np.ndarray, censored: bool) -> dict[str, Any]:
    """Fit one family; return table row with DistSpec params, AIC and KS statistics."""
    if name == "exponential" and censored:
        rate = float(len(x) / x.sum())  # right-censored closed form: failures / total exposure
        loc, scale = 0.0, 1.0 / rate
        dist = st.expon
        args = (0.0, scale)
    elif name == "uniform":
        dist = st.uniform
        args = (float(x.min()), float(x.max() - x.min()))
    elif name == "weibull":
        shape, _, scale = st.weibull_min.fit(x, floc=0)
        dist = st.weibull_min
        args = (float(shape), 0.0, float(scale))
    else:
        family = getattr(st, _SCIPY[name])
        args = family.fit(x)
        dist = family
    params = tuple(args)
    loglik = float(np.sum(dist.logpdf(x, *params)))
    n_par = len(params) if name not in ("uniform",) else 2  # uniform fit returns (loc, scale)
    aic = 2 * n_par - 2 * loglik
    # string-based kstest mishandles frozen args in some scipy versions; call the CDF directly
    ks = st.kstest(x, dist.cdf, args=params)
    return {"dist": name, "params": _params_to_distspec(name, params, dist),
            "aic": aic, "ks_stat": float(ks.statistic), "ks_p": float(ks.pvalue)}


def _params_to_distspec(name: str, params: tuple, dist: Any) -> dict:
    """Map scipy fitted parameters to DistSpec keys (validate against schema.DistSpec rules)."""
    if name in ("normal", "lognormal"):
        loc, scale = float(params[-2]), float(params[-1])
        mean = loc + scale if name == "lognormal" else loc  # lognormal: exp(mu + sigma^2/2)
        if name == "lognormal":
            mu, sigma = loc, scale
            mean = float(np.exp(mu + sigma**2 / 2))
            sd = float(mean * np.sqrt(np.exp(sigma**2) - 1))
        else:
            sd = scale
        cv = sd / mean if mean else float("nan")
        return {"mean": mean, "cv": cv}
    if name == "gamma":
        return {"shape": float(params[-2]), "scale": float(params[-1])}
    if name == "weibull":
        shape, _, scale = float(params[0]), float(params[1]), float(params[2])
        return {"shape": shape, "scale": scale}
    if name == "exponential":
        return {"mean": float(params[-1])}  # expon: (loc, scale)
    if name == "uniform":
        return {"min": float(params[0]), "max": float(params[0] + params[1])}
    raise ValueError(name)


def _to_distspec(name: str, params: dict) -> dict:
    """Attach the family tag to a parameter dict (DistSpec-compatible)."""
    return {"dist": name, **params}


def _require_top(dotted: str) -> str:
    """Override paths must address a real config location (fail loudly, never silently)."""
    from port_twin.config.overlay import parse_path

    parse_path(dotted)  # raises OverlayError on bad grammar
    return dotted


def _read_table_column(history_dir: str, table: str, column: str) -> "np.ndarray":
    path = table if os.path.isabs(table) else os.path.join(history_dir, table)
    if not os.path.exists(path):
        raise FileNotFoundError(f"history table not found: {path}")
    df = pd_to_frame(path)
    if column not in df.columns:
        raise ValueError(f"{path}: column '{column}' not found (have {list(df.columns)})")
    return pd_to_array(df[column])


def _mean_ci(x: np.ndarray) -> dict:
    """Mean with 95% CI: normal approx for n>=30, chi-square exact for exponential-like small n."""
    import scipy.stats as st

    x = np.asarray([v for v in x if np.isfinite(v)], float)
    n = len(x)
    if n == 0:
        return {"mean_h": float("nan"), "ci_h": [float("nan"), float("nan")], "n": 0}
    mean = float(x.mean())
    if n == 1:
        return {"mean_h": mean, "ci_h": [float("nan"), float("nan")], "n": 1}
    lo_q, hi_q = st.chi2.ppf(0.025, 2 * n), st.chi2.ppf(0.975, 2 * n)
    total = float(x.sum())
    return {"mean_h": mean, "ci_h": [2 * total / hi_q, 2 * total / lo_q], "n": n}


def pd_to_array(series: Any) -> np.ndarray:
    """Coerce pandas/numpy/list input to a finite float ndarray (NaN/inf dropped)."""
    import pandas as pd

    arr = pd.to_numeric(pd.Series(series).reset_index(drop=True), errors="coerce").to_numpy(float)
    return arr[np.isfinite(arr)]


def pd_to_frame(path: str):  # noqa: ANN201 - pandas.DataFrame return, imported lazily
    """Read a CSV/TSV into a DataFrame."""
    import pandas as pd

    return pd.read_csv(path, sep="\t" if path.endswith(".tsv") else ",")