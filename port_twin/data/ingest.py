"""Raw operational logs -> canonical tables (Phase 0/7). Real data is the biggest risk (gist §10.4)."""
from __future__ import annotations

import pandas as pd


def ingest_vessel_log(path: str, column_map: dict) -> pd.DataFrame:
    """Map a terminal's vessel call log (ATA, ATB, ATD, ETA, LOA, draft, moves...) to ``vessels`` columns
    via ``column_map``. Parse timestamps (tz-aware -> hours since the dataset's t0). Report rows dropped."""
    raise NotImplementedError("data.ingest.ingest_vessel_log")


def ingest_gate_log(path: str, column_map: dict) -> pd.DataFrame:
    """Gate transactions (truck id, gate-in, gate-out, direction, appointment) -> ``gate_appointments`` + observed times."""
    raise NotImplementedError("data.ingest.ingest_gate_log")


def ingest_equipment_failures(path: str, column_map: dict) -> pd.DataFrame:
    """Maintenance/failure records -> (equipment_id, type, t_fail, t_repaired, cause) for MTBF/MTTR fitting."""
    raise NotImplementedError("data.ingest.ingest_equipment_failures")


def clean_outliers(df: pd.DataFrame, rules: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply documented rules (range, monotonic timestamps, duplicates). Return (clean, rejected_with_reason)."""
    raise NotImplementedError("data.ingest.clean_outliers")


def data_quality_report(tables: dict) -> dict:
    """Coverage, missingness, censoring, time span per table -> dict rendered into the validation report."""
    raise NotImplementedError("data.ingest.data_quality_report")
