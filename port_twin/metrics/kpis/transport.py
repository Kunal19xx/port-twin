"""Internal transport KPIs."""
from __future__ import annotations

import pandas as pd

from port_twin.metrics.kpis.base import (
    _events_in_window,
    _safe_quantile,
    utilization,
)


def itv_kpis(events, intervals, window) -> dict:
    """utilisation, empty-travel ratio = empty_m/(empty_m+loaded_m), job wait, crane-waiting-for-ITV time,
    distance driven, lateness vs due.

    'crane_wait_for_itv_h' is NaN until the quay process emits an explicit waiting event (no vocabulary
    entry yet); utilisation comes from the ITV working intervals tracked by ``set_activity``.
    """
    itv_ids = sorted(str(eid) for eid in (intervals.entity_id.unique() if not intervals.empty else [])
                     if str(eid).startswith("ITV"))
    util = utilization(intervals, itv_ids, ("working",), window) if itv_ids else float("nan")
    jobs = _events_in_window(events, window, "itv_job")
    if jobs.empty:
        return {"utilisation": util, "empty_ratio": float("nan"), "job_wait_mean_h": float("nan"),
                "job_wait_p95_h": float("nan"), "crane_wait_for_itv_h": float("nan"),
                "distance_m": float("nan"), "lateness_mean_h": float("nan"),
                "lateness_p95_h": float("nan"), "frac_late": float("nan"), "n_jobs": 0.0}
    num = pd.to_numeric(jobs.get("empty_m"), errors="coerce") if "empty_m" in jobs else None
    den = (pd.to_numeric(jobs.get("loaded_m"), errors="coerce") if "loaded_m" in jobs else None)
    if num is None or den is None:
        empty_ratio = float("nan")
    else:
        total = float(num.sum() + den.sum())
        empty_ratio = float(num.sum() / total) if total > 0 else float("nan")
    wait = pd.to_numeric(jobs["wait_h"], errors="coerce") if "wait_h" in jobs else pd.Series(dtype=float)
    late = (pd.to_numeric(jobs["lateness_h"], errors="coerce")
            if "lateness_h" in jobs else pd.Series(dtype=float))
    late = late.dropna()
    dist = pd.to_numeric(jobs["distance_m"], errors="coerce").dropna()
    return {"utilisation": util, "empty_ratio": empty_ratio,
            "job_wait_mean_h": float(wait.mean()) if not wait.dropna().empty else float("nan"),
            "job_wait_p95_h": float(_safe_quantile(wait.dropna(), 0.95)),
            "crane_wait_for_itv_h": float("nan"),
            "distance_m": float(dist.sum()) if not dist.empty else float("nan"),
            "lateness_mean_h": float(late.mean()) if not late.empty else float("nan"),
            "lateness_p95_h": float(_safe_quantile(late, 0.95)),
            "frac_late": float((late > 0).mean()) if not late.empty else float("nan"),
            "n_jobs": float(len(jobs))}