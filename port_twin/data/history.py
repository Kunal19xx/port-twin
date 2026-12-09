"""Historical KPI targets used by calibration and validation (Phase 7)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field

import pandas as pd

_TIME_COLUMNS = ("t_h", "time_h", "t", "hour")


@dataclass
class HistoricalReference:
    """Observed history split into calibration and HELD-OUT validation periods (never tuned on).

    Attributes:
        kpi_targets: {kpi_name: observed value} for the calibration period.
        holdout_kpis: same for the hold-out period.
        samples: {kpi_name: np.ndarray of observations} for distribution tests (KS).
        known_disruptions: list of dicts {name, start_h, end_h, observed_kpis} for replay validation.
        tolerance: {kpi_name: relative tolerance} agreed with operations staff (acceptance criterion).
    """

    kpi_targets: dict = field(default_factory=dict)
    holdout_kpis: dict = field(default_factory=dict)
    samples: dict = field(default_factory=dict)
    known_disruptions: list = field(default_factory=list)
    tolerance: dict = field(default_factory=dict)


def load_history(history_dir: str) -> HistoricalReference:
    """Load ``data/history`` (see docs/DATA_DICTIONARY.md) into a HistoricalReference.

    Directory layout (all files optional except where noted):
      * ``history.yaml`` (required): mapping with optional keys ``kpi_targets``, ``holdout_kpis``,
        ``tolerance``, ``known_disruptions``, and ``samples_dir`` (default ``samples``).
      * ``<samples_dir>/<kpi_name>.csv``: one column of observations (header optional) per KPI,
        used for distribution tests (two-sample KS).
      * ``kpi_series.csv`` (optional): long-format observations
        ``t_h,<kpi>,<value>`` - per-period series for time-resolved checks.

    Numeric values are cast to float; unknown files are ignored (never fatal).
    """
    spec_path = os.path.join(history_dir, "history.yaml")
    if not os.path.exists(spec_path):
        raise FileNotFoundError(f"{history_dir}: history.yaml not found (see docs/DATA_DICTIONARY.md)")
    import yaml

    with open(spec_path) as fh:
        spec = yaml.safe_load(fh) or {}
    if not isinstance(spec, dict):
        raise ValueError(f"{spec_path}: top level must be a mapping")

    ref = HistoricalReference(
        kpi_targets={k: float(v) for k, v in (spec.get("kpi_targets") or {}).items()},
        holdout_kpis={k: float(v) for k, v in (spec.get("holdout_kpis") or {}).items()},
        tolerance={k: float(v) for k, v in (spec.get("tolerance") or {}).items()},
        known_disruptions=list(spec.get("known_disruptions") or []),
    )
    samples_dir = os.path.join(history_dir, spec.get("samples_dir") or "samples")
    if os.path.isdir(samples_dir):
        for fname in sorted(os.listdir(samples_dir)):
            if not fname.endswith(".csv"):
                continue
            kpi = os.path.splitext(fname)[0]
            data = pd.read_csv(os.path.join(samples_dir, fname), header=None, comment="#")
            col = pd.to_numeric(data[data.shape[1] - 1], errors="coerce").dropna().to_numpy()
            if len(col):
                ref.samples[kpi] = col
    return ref


def split_periods(df: pd.DataFrame, holdout_fraction: float = 0.3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split (not random: autocorrelated series).

    Sorts by the first time-like column present (``t_h``/``time_h``/``t``/``hour``, else the index)
    and cuts positionally: the first ``1 - holdout_fraction`` of rows calibrate, the remainder is
    the HELD-OUT period. ``holdout_fraction`` must be in ``[0, 1)``.
    """
    if not 0.0 <= holdout_fraction < 1.0:
        raise ValueError(f"holdout_fraction must be in [0, 1) (got {holdout_fraction})")
    time_col = next((c for c in _TIME_COLUMNS if c in df.columns), None)
    ordered = df.sort_values(time_col, kind="stable") if time_col else df.sort_index()
    cut = int(round(len(ordered) * (1.0 - holdout_fraction)))
    return ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()