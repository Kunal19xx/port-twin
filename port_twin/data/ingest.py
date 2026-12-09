"""Raw operational logs -> canonical tables (Phase 0/7). Real data is the biggest risk (gist §10.4)."""
from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Columns whose raw values may be datetimes and must be converted to hours since t0.
_TIME_HINTS = ("_h", "_time", "_at")


def ingest_vessel_log(path: str, column_map: dict) -> pd.DataFrame:
    """Map a terminal's vessel call log (ATA, ATB, ATD, ETA, LOA, draft, moves...) to ``vessels`` columns
    via ``column_map``. Parse timestamps (tz-aware -> hours since the dataset's t0). Report rows dropped.

    ``column_map`` maps canonical column -> source column name, e.g.
    ``{"vessel_id": "ShipName", "berth_start_h": "ATB", "loa_m": "LOA"}``.
    Columns whose name ends in ``_h`` but hold datetime strings are converted to hours since
    ``t0`` (= earliest parseable timestamp). Dropped rows (missing identifier or unparseable
    timestamps) are counted, logged, and exposed as ``df.attrs["dropped"]``.
    """
    raw = _read_tabular(path)
    df = _rename_columns(raw, column_map)
    _require_columns(df, column_map, ("vessel_id",), path)
    df = _to_hour_columns(df)
    keep = df["vessel_id"].notna() & df["vessel_id"].astype(str).str.strip().ne("")
    for col in df.columns:
        if col.endswith("_h"):
            keep &= df[col].notna()
    dropped = int((~keep).sum())
    if dropped:
        logger.warning("%s: dropped %d of %d vessel rows (missing/unparseable)", path, dropped, len(df))
    out = df[keep].copy()
    out["vessel_id"] = out["vessel_id"].astype(str)
    out.attrs["dropped"] = dropped
    out.attrs["source"] = path
    return out.reset_index(drop=True)


def ingest_gate_log(path: str, column_map: dict) -> pd.DataFrame:
    """Gate transactions (truck id, gate-in, gate-out, direction, appointment) -> ``gate_appointments`` +
    observed times.

    Adds derived columns ``gate_in_h``/``gate_out_h`` (hours since t0) and ``turnaround_h`` when both
    gate timestamps are present. Rows missing truck id or direction are dropped (reported via
    ``df.attrs["dropped"]``).
    """
    raw = _read_tabular(path)
    df = _rename_columns(raw, column_map)
    _require_columns(df, column_map, ("truck_id", "direction"), path)
    df = _to_hour_columns(df)
    if {"gate_in_h", "gate_out_h"} <= set(df.columns):
        df["turnaround_h"] = df["gate_out_h"] - df["gate_in_h"]
    keep = df["truck_id"].notna() & df["truck_id"].astype(str).str.strip().ne("") & df["direction"].notna()
    dropped = int((~keep).sum())
    if dropped:
        logger.warning("%s: dropped %d of %d gate rows", path, dropped, len(df))
    out = df[keep].copy()
    out["truck_id"] = out["truck_id"].astype(str)
    out.attrs["dropped"] = dropped
    out.attrs["source"] = path
    return out.reset_index(drop=True)


def ingest_equipment_failures(path: str, column_map: dict) -> pd.DataFrame:
    """Maintenance/failure records -> (equipment_id, type, t_fail, t_repaired, cause) for MTBF/MTTR
    fitting (A-15).

    ``column_map`` maps canonical names -> source columns; ``t_fail``/``t_repaired`` accept hour
    numbers or datetimes (converted to hours since t0). Rows without equipment_id or failure time
    are dropped (reported via ``df.attrs["dropped"]``).
    """
    raw = _read_tabular(path)
    df = _rename_columns(raw, column_map)
    _require_columns(df, column_map, ("equipment_id", "t_fail"), path)
    df = _to_hour_columns(df)
    if "cause" not in df.columns:
        df["cause"] = None
    keep = df["equipment_id"].notna() & df["equipment_id"].astype(str).str.strip().ne("") & df["t_fail"].notna()
    dropped = int((~keep).sum())
    if dropped:
        logger.warning("%s: dropped %d of %d failure rows", path, dropped, len(df))
    out = df[keep][["equipment_id", "type", "t_fail", "t_repaired", "cause"]].copy() \
        if {"type", "t_repaired"} <= set(df.columns) else df[keep].copy()
    out["equipment_id"] = out["equipment_id"].astype(str)
    out.attrs["dropped"] = dropped
    out.attrs["source"] = path
    return out.reset_index(drop=True)


def clean_outliers(df: pd.DataFrame, rules: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply documented rules (range, monotonic timestamps, duplicates). Return (clean, rejected_with_reason).

    Supported ``rules`` keys:
      * ``range``: ``{column: [lo, hi]}`` - values outside the closed interval are rejected.
      * ``monotonic``: ``{group_column: time_column}`` - within each group, rows whose time column
        is not strictly non-decreasing (after sorting by index order) are rejected.
      * ``dedupe``: list of columns (or ``true`` for all columns) - duplicate rows are rejected.

    The rejected frame carries an extra ``reject_reason`` column; both frames keep the original
    index values so they can be traced back to the source file.
    """
    reject = pd.DataFrame()

    def _mark(mask: pd.Series, reason: str) -> None:
        nonlocal reject
        new = df[mask].copy()
        new["reject_reason"] = reason
        reject = pd.concat([reject, new])

    clean = df.copy()
    ranges = rules.get("range") or {}
    for col, (lo, hi) in ranges.items():
        if col in clean.columns:
            _mark(clean[col].notna() & ((clean[col] < lo) | (clean[col] > hi)), f"range:{col}")
    dedupe_cols = rules.get("dedupe")
    if dedupe_cols:
        cols = list(clean.columns) if dedupe_cols is True else [c for c in dedupe_cols if c in clean.columns]
        if cols:
            _mark(clean.duplicated(subset=cols, keep="first"), "duplicate")
    mono = rules.get("monotonic") or {}
    for group_col, time_col in mono.items():
        if group_col in clean.columns and time_col in clean.columns:
            bad = pd.Series(False, index=clean.index)
            for _, idx in clean.groupby(group_col, sort=False).groups.items():
                sub = clean.loc[list(idx)]
                t = pd.to_numeric(sub[time_col], errors="coerce")
                bad.loc[t.index] = t.diff().fillna(t.iloc[0] if len(t) else 0) < 0
            _mark(bad, f"monotonic:{group_col}:{time_col}")
    if len(reject):
        reject = reject.sort_index()
        clean = clean.drop(index=reject.index.intersection(clean.index))
    return clean.reset_index(drop=True), reject.reset_index(drop=True)


def data_quality_report(tables: dict) -> dict:
    """Coverage, missingness, censoring, time span per table -> dict rendered into the validation report.

    ``tables`` maps a table name to a DataFrame (as produced by ``ingest_*`` or the data loader).
    Per table: ``n_rows``, ``n_cols``, ``time_span_h`` (max-min of the first ``*_h`` column, if any),
    ``missing_rate`` (fraction NaN per column), ``duplicate_rows``, and ``zero_rate`` (censoring
    hint: share of exact zeros in numeric columns, e.g. clamped durations).
    """
    report: dict[str, Any] = {}
    for name, df in tables.items():
        if not isinstance(df, pd.DataFrame):
            report[str(name)] = {"error": f"not a DataFrame (got {type(df).__name__})"}
            continue
        entry: dict[str, Any] = {"n_rows": int(len(df)), "n_cols": int(df.shape[1]),
                                 "duplicate_rows": int(df.duplicated().sum()) if len(df) else 0}
        time_cols = [c for c in df.columns if str(c).endswith("_h")]
        if time_cols:
            t = pd.to_numeric(df[time_cols[0]], errors="coerce").dropna()
            entry["time_col"] = time_cols[0]
            entry["time_span_h"] = float(t.max() - t.min()) if len(t) else 0.0
            entry["time_min_h"] = float(t.min()) if len(t) else None
            entry["time_max_h"] = float(t.max()) if len(t) else None
        entry["missing_rate"] = {c: float(df[c].isna().mean()) for c in df.columns}
        entry["zero_rate"] = {}
        for c in df.columns:
            num = pd.to_numeric(df[c], errors="coerce")
            if num.notna().any():
                entry["zero_rate"][c] = float((num == 0).mean())
        report[str(name)] = entry
    return report


def _read_tabular(path: str) -> pd.DataFrame:
    """Read CSV/TSV/Excel-ish input; keep raw strings for later mapping (no type coercion yet)."""
    import os

    if not os.path.exists(path):
        raise FileNotFoundError(path)
    sep = "\t" if path.endswith(".tsv") else ","
    return pd.read_csv(path, sep=sep, dtype=str)


def _rename_columns(df: pd.DataFrame, column_map: dict) -> pd.DataFrame:
    """Apply ``{canonical: source}`` (source names absent from the file are skipped)."""
    rename = {src: canon for canon, src in column_map.items() if src in df.columns}
    missing = [src for src in column_map.values() if src not in df.columns]
    if missing:
        logger.info("source columns not present (left unmapped): %s", missing)
    return df.rename(columns=rename)


def _require_columns(df: pd.DataFrame, column_map: dict, required: tuple, path: str) -> None:
    present = {c for c in column_map if c in df.columns} | {c for c in required if c in df.columns}
    missing = [c for c in required if c not in present]
    if missing:
        raise ValueError(f"{path}: missing required column(s) {missing} (check column_map; "
                         f"mapped columns: {sorted(set(df.columns))})")


def _to_hour_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Convert datetime-looking values in ``*_h`` columns to hours since the earliest timestamp
    found across the frame. Numeric ``*_h`` columns pass through; t0 = global min timestamp."""
    out = df.copy()
    time_cols = [c for c in out.columns if str(c).endswith("_h")]
    parsed: dict[str, pd.Series] = {}
    t0 = None
    for col in time_cols:
        series = pd.to_datetime(out[col], errors="coerce", utc=True, format="mixed")
        parsed[col] = series
        s = series.dropna()
        if len(s):
            col_t0 = s.min()
            t0 = col_t0 if t0 is None or col_t0 < t0 else t0
    for col, series in parsed.items():
        numeric = pd.to_numeric(out[col], errors="coerce")
        if series.notna().any() and numeric.isna().all():
            out[col] = (series - t0).dt.total_seconds() / 3600.0 if t0 is not None else np.nan
        elif numeric.notna().any():
            out[col] = numeric
    return out
