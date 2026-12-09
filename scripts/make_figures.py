"""Generate the README figures from a simulation ``runs/`` directory.

Usage:
    python scripts/make_figures.py --runs runs/_demo --out docs/figures

The figures are committed so they render on GitHub; the ``runs/`` data they summarise is
gitignored (recreate it with ``make demo`` / the CLI). Every number plotted here comes straight
from ``paired_differences.csv`` and the per-replication parquet logs - nothing is hand-typed.
"""
from __future__ import annotations

import argparse
import os
import sys

# Make the repo root importable when run as a plain script (``python scripts/make_figures.py``).
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

plt.rcParams.update({
    "font.size": 10,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.edgecolor": "#cbd5e1",
    "xtick.color": "#475569",
    "ytick.color": "#475569",
    "figure.dpi": 140,
    "savefig.dpi": 140,
    "savefig.bbox": "tight",
    "savefig.facecolor": "white",
})

INK = "#0f172a"
GRID = "#e2e8f0"
BASE = "#64748b"
POS = "#dc2626"  # increase vs baseline
NEG = "#2563eb"  # decrease vs baseline

# Scenario display order + friendly labels.
SCEN_ORDER = ["add_one_berth", "demand_growth_25", "qc_go_slow", "quay_crane_strike", "cyber_outage"]
SCEN_LABEL = {
    "add_one_berth": "Add a 5th berth",
    "demand_growth_25": "Demand +25%",
    "qc_go_slow": "Crane go-slow (40%)",
    "quay_crane_strike": "Quay-crane strike (48h)",
    "cyber_outage": "Cyber / TOS outage (24h)",
}
# KPI column -> friendly label, in heatmap column order.
KPI_ORDER = [
    ("vessel_wait_mean_h", "vessel wait"),
    ("vessel_turnaround_mean_h", "turnaround"),
    ("throughput_teu_per_day", "throughput"),
    ("berth_utilization_mean", "berth util."),
    ("total_cost", "total cost"),
    ("qc_moves_total", "QC moves"),
]


def _load_paired(runs: str) -> pd.DataFrame:
    return pd.read_csv(os.path.join(runs, "paired_differences.csv"))


def _order(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["scenario"] = pd.Categorical(df["scenario"], categories=SCEN_ORDER, ordered=True)
    return df.sort_values("scenario")


def fig_heatmap(runs: str, out_dir: str) -> str:
    """Scenario x KPI heatmap of paired % change vs baseline (the headline 'what the twin tells you')."""
    p = _order(_load_paired(runs))
    cols = [k for k, _ in KPI_ORDER]
    grid = p.pivot(index="scenario", columns="kpi", values="pct_diff").reindex(index=SCEN_ORDER, columns=cols)
    mat = grid.to_numpy(dtype=float) * 100.0

    fig, ax = plt.subplots(figsize=(8.6, 3.6))
    cmap = plt.get_cmap("RdBu_r")
    vmax = 60.0
    norm = matplotlib.colors.TwoSlopeNorm(vmin=-vmax, vcenter=0.0, vmax=vmax)
    im = ax.imshow(np.ma.masked_invalid(mat), cmap=cmap, norm=norm, aspect="auto")

    rows = [SCEN_LABEL[s] for s in SCEN_ORDER]
    ax.set_xticks(range(len(cols)), [lbl for _, lbl in KPI_ORDER], rotation=20, ha="right")
    ax.set_yticks(range(len(rows)), rows)
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat[i, j]
            if not np.isfinite(v):
                continue
            ax.text(j, i, f"{v:+.0f}%" if abs(v) >= 0.5 else "0%", ha="center", va="center",
                    fontsize=8.5, color=INK if abs(v) < vmax * 0.6 else "white",
                    fontweight="bold" if abs(v) >= 15 else "normal")
    ax.set_title("Scenario impact vs baseline  (paired CRN, 20 reps;  red = increase, blue = decrease)")
    ax.set_xticks(np.arange(-0.5, len(cols), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(rows), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.5)
    ax.tick_params(which="minor", length=0)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cbar.set_label("% change", fontsize=9)
    cbar.ax.tick_params(labelsize=8)
    path = os.path.join(out_dir, "scenario_effects.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_absolute(runs: str, out_dir: str) -> str:
    """Two-panel absolute bars: throughput (TEU/day) and total cost, with the baseline as reference."""
    p = _load_paired(runs)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.4))
    x = np.arange(len(SCEN_ORDER))

    for ax, kpi, title, fmt in (
        (ax1, "throughput_teu_per_day", "Throughput (TEU / day)", "{:,.0f}"),
        (ax2, "total_cost", "Total cost over horizon (USD)", "{:,.0f}"),
    ):
        sub = p[p.kpi == kpi].set_index("scenario").reindex(SCEN_ORDER)
        vals = sub["scn_mean"].to_numpy(dtype=float)
        base = float(sub["base_mean"].iloc[0])
        delta = sub["mean_diff"].to_numpy(dtype=float)
        colors = [POS if d > 0 else NEG for d in delta]
        ax.bar(x, vals, color=colors, alpha=0.85, width=0.62, zorder=3)
        ax.axhline(base, color=BASE, linestyle="--", linewidth=1.2, zorder=2,
                   label=f"baseline {fmt.format(base)}")
        for xi, v, d in zip(x, vals, delta):
            ax.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=8, color=INK)
            ax.text(xi, base, f" {d / abs(base) * 100:+.1f}%", ha="left", va="center",
                    fontsize=7.5, color=BASE)
        ax.set_xticks(x, [SCEN_LABEL[s] for s in SCEN_ORDER], rotation=20, ha="right")
        ax.set_title(title)
        ax.grid(axis="y", color=GRID, linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.margins(y=0.18)
        ax.legend(fontsize=8, loc="lower right", frameon=False)
    fig.suptitle("Headline outcomes by scenario", fontweight="bold", fontsize=13, y=1.04)
    path = os.path.join(out_dir, "headline_outcomes.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_cyber(runs: str, out_dir: str) -> str:
    """Cyber/TOS outage mechanism: count of served resources held in the DEGRADED state over time."""
    iv = pd.read_parquet(os.path.join(runs, "cyber_outage", "rep_0", "intervals.parquet"))
    deg = iv[iv.state == "degraded"]
    grid = np.arange(0, 337, 0.5)
    t0, t1 = deg["t0"].to_numpy(), deg["t1"].to_numpy()
    # count of degraded intervals covering each grid time (vectorised sweep)
    count = np.array([( (t0 <= t) & (t1 >= t) ).sum() for t in grid])

    fig, ax = plt.subplots(figsize=(8.6, 3.2))
    ax.axvspan(100, 124, color=POS, alpha=0.10, zorder=0)
    ax.step(grid, count, where="mid", color=POS, linewidth=2, zorder=3)
    ax.fill_between(grid, count, step="mid", color=POS, alpha=0.15, zorder=2)
    ax.annotate("outage applied\n(t = 100 h)", xy=(100, count.max()), xytext=(120, count.max() * 0.92),
                fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="->", color=BASE, lw=1))
    ax.annotate("recovery ramp\n(8 h)", xy=(124, 4), xytext=(150, count.max() * 0.55),
                fontsize=8.5, color=INK, arrowprops=dict(arrowstyle="->", color=BASE, lw=1))
    peak = int(count.max())
    ax.set_title(f"Cyber / TOS outage degrades {peak} served resources to the 30% manual-fallback rate")
    ax.set_xlabel("simulation time (h)")
    ax.set_ylabel("resources in DEGRADED state")
    ax.set_xlim(0, 200)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.legend(handles=[Patch(color=POS, alpha=0.3, label="DEGRADED (fallback rate)")],
              fontsize=8, loc="upper right", frameon=False)
    path = os.path.join(out_dir, "cyber_outage_timeline.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def fig_tornado(runs: str, out_dir: str, reps: int) -> str | None:
    """One-at-a-time sensitivity tornado on throughput (CRN-paired +-10%)."""
    import yaml

    from port_twin.config.loader import resolve_config
    from port_twin.experiments.sensitivity import one_at_a_time

    base_cfg = resolve_config("configs/baseline.yaml", [])
    # one_at_a_time._scale_value expects plain numbers or DistSpec *dicts* (model_dump form),
    # not the pydantic DistSpec models returned by attribute access.
    dump = base_cfg.model_dump()
    params = {
        "service.quay_crane_move_time_min": dump["service"]["quay_crane_move_time_min"],
        "demand.volume_scale": dump["demand"]["volume_scale"],
        "demand.vessel_interarrival_h": dump["demand"]["vessel_interarrival_h"],
        "service.itv_speed_m_per_min": dump["service"]["itv_speed_m_per_min"],
        "service.gate_service_min": dump["service"]["gate_service_min"],
    }
    df = one_at_a_time(base_cfg, params, "throughput_teu_per_day", reps, delta=0.10)
    df = df.copy()
    df["span"] = (df.high - df.low).abs()
    df = df.sort_values("span")
    base_mean = float(df.base_mean.iloc[0])

    fig, ax = plt.subplots(figsize=(8.2, max(2.4, 0.62 * len(df))))
    for i, (_, r) in enumerate(df.iterrows()):
        lo, hi = sorted((float(r.low), float(r.high)))
        ax.barh(i, hi - lo, left=lo, height=0.6, color="#2563eb", alpha=0.8, zorder=3)
        ax.text(hi, i, f" {hi - lo:,.0f}", va="center", fontsize=8, color=INK)
    ax.axvline(base_mean, color=INK, linestyle="--", linewidth=1.1, zorder=4,
               label=f"baseline {base_mean:,.0f} TEU/day")
    ax.set_yticks(range(len(df)), df.parameter, fontsize=8.5)
    ax.set_xlabel("throughput_teu_per_day (mean over reps)")
    ax.set_title(f"Throughput sensitivity — one-at-a-time ±10% ({reps} reps, CRN-paired)")
    ax.grid(axis="x", color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    ax.margins(x=0.12)
    ax.legend(fontsize=8, loc="lower right", frameon=False)
    path = os.path.join(out_dir, "sensitivity_tornado.png")
    fig.savefig(path)
    plt.close(fig)
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs", default="runs/_demo")
    ap.add_argument("--out", default="docs/figures")
    ap.add_argument("--tornado-reps", type=int, default=8)
    ap.add_argument("--no-tornado", action="store_true")
    args = ap.parse_args(argv)

    os.makedirs(args.out, exist_ok=True)
    made = [fig_heatmap(args.runs, args.out), fig_absolute(args.runs, args.out),
            fig_cyber(args.runs, args.out)]
    if not args.no_tornado:
        try:
            made.append(fig_tornado(args.runs, args.out, args.tornado_reps))
        except Exception as exc:  # tornado needs fresh sims; don't block the other figures
            print(f"tornado skipped: {exc}")
    for p in made:
        if p:
            print(f"wrote {p} ({os.path.getsize(p) // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())