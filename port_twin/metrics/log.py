"""Append-only event log and state intervals. Gist §8 (Parquet)."""
from __future__ import annotations

from typing import Any

import pandas as pd

_CORE = ("t", "event_type", "entity_type", "entity_id")


class EventLog:
    """O(1) append; columnar export.

    Columns: t, event_type, entity_type, entity_id, + type-specific fields.
    """

    def __init__(self) -> None:
        """Empty log; timestamps must stay non-decreasing."""
        self._rows: list[dict[str, Any]] = []
        self._last_t = 0.0
        self.manifest: dict[str, Any] = {}

    def record(self, t: float, event_type: str, **fields: Any) -> None:
        """Append one event (monotone non-decreasing t enforced)."""
        if t < self._last_t - 1e-9:
            raise ValueError(f"event time {t} before previous {self._last_t} (log must be non-decreasing)")
        self._last_t = max(self._last_t, t)
        et = event_type.value if hasattr(event_type, "value") else str(event_type)
        row = {"t": t, "event_type": et, "entity_type": fields.pop("entity_type", ""),
               "entity_id": fields.pop("entity_id", "")}
        row.update(fields)
        self._rows.append(row)

    def to_dataframe(self) -> pd.DataFrame:
        """Typed DataFrame (category dtype for event_type)."""
        df = pd.DataFrame(self._rows, columns=list(_CORE))
        if len(df):
            known = {c for c in df.columns if c in _CORE}
            extra = sorted({k for row in self._rows for k in row if k not in known})
            for c in extra:
                df[c] = [row.get(c, "") for row in self._rows]
        df["event_type"] = df["event_type"].astype("category")
        return df

    def to_parquet(self, path: str) -> None:
        """Write Parquet (pyarrow, zstd) with run manifest in file metadata."""
        import json

        import pyarrow as pa
        import pyarrow.parquet as pq

        table = pa.Table.from_pandas(self.to_dataframe(), preserve_index=False)
        if self.manifest:
            table = table.replace_schema_metadata(
                {"manifest": json.dumps(self.manifest, sort_keys=True).encode()})
        pq.write_table(table, path, compression="zstd")

    @staticmethod
    def from_parquet(path: str) -> pd.DataFrame:
        """Read back; schema-checked."""
        df = pd.read_parquet(path, engine="pyarrow")
        missing = [c for c in _CORE if c not in df.columns]
        if missing:
            raise ValueError(f"parquet missing core columns {missing}")
        df["event_type"] = df["event_type"].astype(str).astype("category")
        return df


class StateTracker:
    """Time-weighted state intervals per entity (utilisation, idle reasons, downtime by cause)."""

    def __init__(self) -> None:
        """Empty tracker; state intervals opened/closed via ``track_state``."""
        self._intervals: dict[str, list[tuple[float, float, str, str, str]]] = {}

    def track_state(self, entity_id: str, t: float, state: str, reason: str | None = None,
                    cause: str | None = None) -> None:
        """Close previous interval at t, open new one."""
        ivs = self._intervals.setdefault(entity_id, [])
        if ivs:
            t0, _, prev_state, prev_reason, prev_cause = ivs[-1]
            if t < t0:
                return  # out-of-order: ignore (contiguity invariant)
            # t == t0 is legal: a state change at the very instant the previous one closed (e.g. the
            # next vessel admitted the moment the berth frees) yields a zero-length interval that
            # intervals() filters out.
            ivs[-1] = (t0, t, prev_state, prev_reason, prev_cause)
        ivs.append((t, float("inf"), str(state), reason or "", cause or ""))

    def intervals(self, until: float) -> pd.DataFrame:
        """Contiguous, non-overlapping per-entity intervals: [entity_id, state, reason, cause, t0, t1].

        Open intervals are closed at ``until``.
        """
        rows: list[tuple[str, str, str, str, float, float]] = []
        for eid, ivs in self._intervals.items():
            for t0, t1, state, reason, cause in ivs:
                t1c = min(t1, until)
                if t1c <= t0:
                    continue
                rows.append((eid, state, reason, cause, t0, t1c))
        rows.sort(key=lambda r: (r[0], r[4]))
        return pd.DataFrame(rows, columns=["entity_id", "state", "reason", "cause", "t0", "t1"])