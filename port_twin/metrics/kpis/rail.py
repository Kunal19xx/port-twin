"""Rail KPIs."""
from __future__ import annotations

import pandas as pd

from port_twin.metrics.kpis.base import (
    _events_in_window,
    _safe_quantile,
)
from port_twin.metrics.kpis.gate import _lanes_capacity


def rail_kpis(events, intervals, window) -> dict:
    """train dwell, delay, loading productivity, rolled containers, track utilisation.

    Dwell = train_departure - train_arrival per train (the ``dwell_h`` field when present); loading
    productivity = loaded TEU / dwell hours; track utilisation = summed dwell over tracks x span,
    clipped to [0, 1] (track count from the engine's build-time 'resource_state' emission).
    """
    tin = _events_in_window(events, window, "train_arrival")
    tout = _events_in_window(events, window, "train_departure")
    delay = _events_in_window(events, window, "train_delay")
    rolled = _events_in_window(events, window, "rail_rolled")
    if tout.empty:
        return {"dwell_mean_h": float("nan"), "dwell_p95_h": float("nan"),
                "delay_mean_h": float("nan"), "delay_max_h": float("nan"),
                "loaded_teu": 0.0, "loading_productivity_teu_h": float("nan"),
                "rolled": 0.0, "track_utilization": float("nan"), "n_trains": 0.0}
    dwell: dict[str, float] = {}
    teu: dict[str, float] = {}
    arr_by_train = tin.set_index(tin.train_id.astype(str)).t.to_dict() if "train_id" in tin else {}
    # Zip over plain lists, NOT iterrows (wide frame: a Series per row dominates).
    tid_list = tout["train_id"].astype(str).tolist() if "train_id" in tout else [""] * len(tout)
    has_dwell = "dwell_h" in tout.columns
    has_teu = "teu" in tout.columns
    dwell_vals = tout["dwell_h"].tolist() if has_dwell else [None] * len(tout)
    teu_vals = tout["teu"].tolist() if has_teu else [None] * len(tout)
    t_list = tout["t"].tolist()
    for tid, t_out, dv, tv in zip(tid_list, t_list, dwell_vals, teu_vals):
        tid = str(tid)
        if has_dwell and dv is not None and pd.notna(dv):
            dwell[tid] = float(dv)
        elif tid in arr_by_train:
            dwell[tid] = max(0.0, float(t_out) - float(arr_by_train[tid]))
        teu[tid] = float(tv) if has_teu and tv is not None and pd.notna(tv) else 0.0
    ds = pd.Series(dwell, dtype=float)
    delay_s = pd.to_numeric(delay["delay_h"], errors="coerce").dropna() if "delay_h" in delay.columns \
        else pd.Series(dtype=float)
    total_teu = sum(teu.values())
    total_dwell = float(ds.sum())
    span = max(0.0, float(window.t1) - float(window.t0))
    tracks = _lanes_capacity(events, "rail_track")
    track_util = (total_dwell / (tracks * span)) if tracks and tracks == tracks and span > 0 \
        else float("nan")
    if track_util == track_util:  # NaN-safe clip
        track_util = min(1.0, max(0.0, track_util))
    return {"dwell_mean_h": float(ds.mean()) if not ds.empty else float("nan"),
            "dwell_p95_h": float(_safe_quantile(ds, 0.95)),
            "delay_mean_h": float(delay_s.mean()) if not delay_s.empty else float("nan"),
            "delay_max_h": float(delay_s.max()) if not delay_s.empty else float("nan"),
            "loaded_teu": total_teu,
            "loading_productivity_teu_h": (total_teu / total_dwell) if total_dwell > 0 else float("nan"),
            "rolled": float(len(rolled)),
            "track_utilization": track_util,
            "n_trains": float(len(tout))}