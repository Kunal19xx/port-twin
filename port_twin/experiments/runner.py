"""Run one replication. Gist §7."""
from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING, Any

from port_twin.config.schema import SimConfig

if TYPE_CHECKING:
    from port_twin.sim.engine import RunResult


def run_once(cfg: SimConfig, replication: int, out_dir: str | None = None,
             scenario_name: str = "baseline") -> RunResult:
    """Build TerminalSimulation(cfg, replication), run, and optionally persist its outputs.

    Writes events.parquet, intervals.parquet, kpis.json, manifest.json under
    ``out_dir/<scenario>/rep_<k>``. Returns RunResult. CRN: all randomness via
    StreamFactory(cfg.run.seed, replication) - the scenario never enters stream names.
    """
    from port_twin.experiments.manifest import write_manifest
    from port_twin.sim.engine import TerminalSimulation

    sim = TerminalSimulation(cfg, replication)
    sim.build()
    result = sim.run()

    if out_dir is not None:
        import pyarrow as pa
        import pyarrow.parquet as pq

        rep_dir = Path(out_dir) / scenario_name / f"rep_{replication}"
        rep_dir.mkdir(parents=True, exist_ok=True)
        pq.write_table(_as_arrow(pa, result.events), str(rep_dir / "events.parquet"), compression="zstd")
        pq.write_table(_as_arrow(pa, result.intervals), str(rep_dir / "intervals.parquet"),
                       compression="zstd")
        # kpis.json carries KPIs *and* costs so a resumed replication can rebuild the full summary row.
        (rep_dir / "kpis.json").write_text(
            json.dumps(_jsonable({**result.kpis, **result.costs}), indent=1, sort_keys=True))
        write_manifest(result.manifest, str(rep_dir / "manifest.json"))
    return result


def _as_arrow(pa: Any, df: Any) -> Any:
    """Convert a DataFrame to a pyarrow Table.

    The events table is the union of all EVENT_FIELDS, so most columns are object dtype with None
    fillers; coerce them to a single concrete type pyarrow can infer.
    """
    import pandas as pd

    out = df.copy()
    for col in out.columns:
        if out[col].dtype == object and len(out):
            non_null = out[col].dropna()
            if len(non_null) and all(isinstance(v, bool) for v in non_null):
                out[col] = out[col].astype(bool)
            elif len(non_null) and all(isinstance(v, (int, float)) and not isinstance(v, bool)
                                       for v in non_null):
                out[col] = pd.to_numeric(out[col])
            else:
                out[col] = out[col].astype(str).where(out[col].notna(), None)
    return pa.Table.from_pandas(out, preserve_index=False)


def _jsonable(value: Any) -> Any:
    """Recursively coerce numpy/pandas scalars and NaN into JSON-safe Python values."""
    import math

    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if hasattr(value, "item"):  # numpy scalar
        value = value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value