"""Replications: parallel, resumable, cached. Gist §8."""
from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from typing import Any

import pandas as pd

from port_twin.config.schema import SimConfig


def _run_one(args: tuple[SimConfig, int, str, str]) -> dict[str, Any]:
    """Worker: run one replication and return its summary row (files are written by ``run_once``)."""
    cfg, rep, out_dir, scenario_name = args
    from port_twin.experiments.runner import run_once

    result = run_once(cfg, rep, out_dir=out_dir, scenario_name=scenario_name)
    return {"replication": rep, **result.kpis, **result.costs}


def _cached_row(cfg: SimConfig, rep: int, out_dir: str, scenario_name: str) -> dict[str, Any] | None:
    """If rep's manifest exists with matching config_hash, rebuild the summary row from its kpis.json."""
    from pathlib import Path

    from port_twin.config.loader import config_hash

    rep_dir = Path(out_dir) / scenario_name / f"rep_{rep}"
    mpath, kpath = rep_dir / "manifest.json", rep_dir / "kpis.json"
    if not (mpath.exists() and kpath.exists()):
        return None
    try:
        manifest = json.loads(mpath.read_text())
        if manifest.get("config_hash") != config_hash(cfg):
            return None
        kpis = json.loads(kpath.read_text())
    except (json.JSONDecodeError, OSError):
        return None
    return {"replication": rep, **kpis}


def run_replications(cfg: SimConfig, n: int, out_dir: str, scenario_name: str, n_jobs: int = 1,
                     resume: bool = True) -> pd.DataFrame:
    """Run replications 0..n-1 (same indices across scenarios => paired).

    ``multiprocessing`` with spawn context (SimPy/numpy safe); each worker writes its own files;
    ``resume`` skips replications whose manifest exists with matching config_hash. Returns a
    DataFrame: one row per replication, columns = KPIs + costs + 'replication'.
    """
    import multiprocessing

    jobs = max(1, min(int(n_jobs), n))
    rows: list[dict[str, Any]] = []
    todo: list[tuple[SimConfig, int, str, str]] = []
    for rep in range(n):
        cached = _cached_row(cfg, rep, out_dir, scenario_name) if resume else None
        if cached is not None:
            rows.append(cached)
        else:
            todo.append((cfg, rep, out_dir, scenario_name))

    if todo:
        if jobs == 1:
            rows.extend(_run_one(args) for args in todo)
        else:
            ctx = multiprocessing.get_context("spawn")
            with ProcessPoolExecutor(max_workers=jobs, mp_context=ctx) as pool:
                rows.extend(pool.map(_run_one, todo))

    rows.sort(key=lambda r: r["replication"])
    df = pd.DataFrame(rows)
    if "replication" not in df.columns:
        df = df.assign(replication=[])
    return df