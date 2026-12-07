"""Empirical distribution sampled from historical data (gist §3.2 ``empirical``; Phase 7 calibration)."""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
import pandas as pd

from port_twin.distributions.base import Distribution, register_distribution


@register_distribution("empirical")
class Empirical(Distribution):
    """Resamples a CSV column.

    ``smoothing`` in {'none','linear_interp'}: 'none' = bootstrap draw, 'linear_interp' =
    inverse-ECDF with linear interpolation (avoids repeated atoms). The file content hash is
    part of ``config_hash`` (reproducibility).
    """

    def __init__(self, file: str, column: str | None = None, smoothing: str = "linear_interp") -> None:
        """Load and validate (non-empty, finite, numeric). Raise FileNotFoundError/ValueError."""
        if smoothing not in ("none", "linear_interp"):
            raise ValueError(f"smoothing must be 'none' or 'linear_interp' (got {smoothing})")
        self.file, self.column, self.smoothing = file, column, smoothing
        try:
            df = pd.read_csv(file)
        except FileNotFoundError:
            raise
        if column is not None:
            if column not in df.columns:
                raise ValueError(f"column '{column}' not in {file} (have {list(df.columns)})")
            series = df[column]
        elif len(df.columns) == 1:
            series = df.iloc[:, 0]
        else:
            cols = list(df.columns)
            raise ValueError(f"empirical requires 'column' when file has multiple columns ({cols})")
        values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(float)
        if values.size == 0:
            raise ValueError(f"empirical file {file} has no finite numeric values")
        if not np.isfinite(values).all():
            raise ValueError(f"empirical file {file} contains non-finite values")
        self.values = np.sort(values)
        self._sorted = True
        with open(file, "rb") as fh:
            self.file_hash = hashlib.sha256(fh.read()).hexdigest()[:16]

    def sample(self, rng: np.random.Generator) -> float:
        """Draw."""
        if self.smoothing == "none":
            return float(self.values[rng.integers(len(self.values))])
        u = rng.random()
        return float(np.interp(u, np.linspace(0.0, 1.0, len(self.values)), self.values))

    def sample_n(self, rng: np.random.Generator, n: int) -> np.ndarray:
        """Draws."""
        if self.smoothing == "none":
            return self.values[rng.integers(len(self.values), size=n)]
        us = rng.random(n)
        return np.interp(us, np.linspace(0.0, 1.0, len(self.values)), self.values)

    def mean(self) -> float:
        """Sample mean."""
        return float(self.values.mean())

    def cv(self) -> float:
        """Sample sd/mean."""
        m = self.values.mean()
        return float(self.values.std(ddof=1) / m) if m != 0 else float("nan")

    def to_spec(self) -> dict[str, Any]:
        """Spec dict incl. file path and content hash."""
        return {"dist": "empirical", "file": self.file, "column": self.column,
                "smoothing": self.smoothing, "file_hash": self.file_hash}
