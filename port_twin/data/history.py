"""Historical KPI targets used by calibration and validation (Phase 7)."""
from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd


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
    """Load ``data/history`` (see docs/DATA_DICTIONARY.md) into a HistoricalReference."""
    raise NotImplementedError("data.history.load_history")


def split_periods(df: pd.DataFrame, holdout_fraction: float = 0.3) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Chronological split (not random: autocorrelated series)."""
    raise NotImplementedError("data.history.split_periods")
