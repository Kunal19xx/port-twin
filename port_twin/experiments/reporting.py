"""Automatic report generation. Gist §8."""
from __future__ import annotations

import html as _html
import time
from pathlib import Path

import pandas as pd

_NOT_VALIDATED = "NOT VALIDATED — synthetic inputs, calibration report not attached (A-24)"
_ASSUMPTIONS_DOC = Path(__file__).resolve().parents[2] / "docs" / "ASSUMPTIONS.md"


def _load_assumption_table() -> dict[str, str]:
    """{ID: assumption text} parsed from docs/ASSUMPTIONS.md (first two table columns)."""
    out: dict[str, str] = {}
    try:
        text = _ASSUMPTIONS_DOC.read_text()
    except OSError:
        return out
    for line in text.splitlines():
        if not line.startswith("|"):
            continue
        cells = [c.strip() for c in line.strip("|").split("|")]
        if len(cells) >= 2 and cells[0].startswith("A-"):
            out[cells[0]] = cells[1]
    return out


def _resolve_assumptions(ids: list) -> list[tuple[str, str]]:
    """(ID, text) pairs; unknown IDs keep an empty text."""
    table = _load_assumption_table()
    return [(aid, table.get(aid, "(unknown assumption ID)")) for aid in ids]


def _fmt(value, nd: int = 4) -> str:
    """Compact numeric formatting for tables (NaN -> '', big/small -> scientific)."""
    try:
        f = float(value)
    except (TypeError, ValueError):
        return str(value)
    if f != f:  # NaN
        return ""
    if f == 0.0:
        return "0"
    if abs(f) >= 1e6 or abs(f) < 1e-4:
        return f"{f:.3e}"
    return f"{f:.{nd}g}"


def _md_table(rows: list[list[str]], header: list[str]) -> list[str]:
    """Markdown table lines."""
    if not rows:
        return ["_(no data)_", ""]
    out = ["| " + " | ".join(header) + " |", "| " + " | ".join("---" for _ in header) + " |"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    out.append("")
    return out


def _frame_rows(df: pd.DataFrame) -> list[list[str]]:
    """DataFrame -> string cells (index column first)."""
    return [[str(idx)] + [_fmt(v) for v in row] for idx, row in zip(df.index, df.itertuples(index=False))]


def _banner(health: dict) -> str:
    """Validation-status banner: 'NOT VALIDATED' unless a calibration report is attached (gist §10.1)."""
    calib = health.get("calibration_report")
    if calib and Path(str(calib)).is_file():
        return f"VALIDATED — calibration report attached: {calib}"
    if calib:
        return f"{_NOT_VALIDATED} (calibration report '{calib}' not found)"
    return _NOT_VALIDATED


def _health_lines(health: dict) -> list[str]:
    """Simulation-health section: conservation/invariant checks + violations."""
    lines = [
        f"- conservation checked: {health.get('conservation_checked', False)}",
        f"- invariants checked: {health.get('invariants_checked', False)}",
    ]
    violations = health.get("invariant_violations") or {}
    if violations:
        lines.append(f"- **invariant violations ({len(violations)}):**")
        lines += [f"  - {name}: {detail}" for name, detail in violations.items()]
    else:
        lines.append("- invariant violations: none")
    return lines


def _manifest_footer(health: dict) -> list[str]:
    """Footer: manifest fields when a run manifest is attached to ``health``; else a plain timestamp."""
    manifest = health.get("manifest")
    lines = ["---", ""]
    if isinstance(manifest, dict) and manifest:
        lines.append("### Run manifest")
        lines.append("")
        for key in ("config_hash", "code_commit", "seed", "replication", "python_version",
                    "schema_version", "started_utc", "finished_utc", "wall_s"):
            if key in manifest:
                lines.append(f"- {key}: `{manifest[key]}`")
    else:
        lines.append("_No run manifest attached; footer generated at report time._")
    lines.append(f"- generated: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}")
    return lines


def _figures_md(figures: dict | None) -> list[str]:
    if not figures:
        return []
    out = ["## Figures", ""]
    for path, caption in figures.items():
        out += [f"![{caption}]({path})", "", f"_{caption}_", ""]
    return out


def _figures_html(figures: dict | None) -> list[str]:
    if not figures:
        return []
    out = ["<h2>Figures</h2>"]
    for path, caption in figures.items():
        out += [f'<p><img src="{_html.escape(str(path))}" alt="{_html.escape(str(caption))}"></p>',
                f"<p><em>{_html.escape(str(caption))}</em></p>"]
    return out


def _comparison_frames(comparison) -> dict[str, pd.DataFrame]:
    """Accept a dict of named frames or a bare paired-difference DataFrame."""
    if isinstance(comparison, pd.DataFrame):
        return {"paired": comparison}
    if isinstance(comparison, dict):
        return {k: v for k, v in comparison.items() if isinstance(v, pd.DataFrame)}
    raise TypeError("comparison must be a DataFrame or a dict of DataFrames")


def _md_section(title: str, body_lines: list[str]) -> list[str]:
    return [f"## {title}", ""] + body_lines + [""]


def write_report(comparison, config_diff: list, assumptions: list, health: dict, out_path: str,
                 figures: dict | None = None) -> None:
    """Markdown/HTML: scenario description; config diff vs baseline; per-scenario assumptions (resolved from
    docs/ASSUMPTIONS.md IDs); KPI table with mean/median/p95/CI; paired differences; bottleneck table;
    resilience section; economics; simulation-health + validation status banner ('NOT VALIDATED' unless
    calibration report attached, gist §10.1); manifest footer.

    ``comparison`` is either the long paired-difference table from ``compare.compare_to_baseline``
    or a dict of named frames with any of the keys ``summary`` (``aggregate.summarize_replications``:
    mean/median/p95/ci_half), ``paired``, ``bottleneck``, ``economics``, ``resilience``.
    ``config_diff`` is a list of ``(path, baseline_value, scenario_value)`` from ``config.overlay.config_diff``.
    """
    frames = _comparison_frames(comparison)
    html = str(out_path).lower().endswith(".html")
    esc = _html.escape if html else (lambda s: str(s))

    lines: list[str] = []
    if html:
        lines += ["<html><head><meta charset='utf-8'><title>Simulation report</title></head><body>",
                  "<h1>Simulation report</h1>"]
    else:
        lines += ["# Simulation report", ""]

    lines += [f"> **{_banner(health)}**", ""]

    # config diff vs baseline
    diff_rows = [[str(path), _fmt(old), _fmt(new)] for path, old, new in config_diff]
    if html:
        lines += ["<h2>Config diff vs baseline</h2>", "<table border='1'><tr><th>path</th>"
                  "<th>baseline</th><th>scenario</th></tr>"]
        lines += [f"<tr><td>{esc(p)}</td><td>{esc(o)}</td><td>{esc(n)}</td></tr>" for p, o, n in diff_rows]
        lines += ["</table>"]
    else:
        lines += _md_section("Config diff vs baseline",
                             _md_table(diff_rows, ["path", "baseline", "scenario"]))

    # assumptions
    resolved = _resolve_assumptions(list(assumptions or []))
    if html:
        lines += ["<h2>Assumptions</h2>", "<ul>"]
        lines += [f"<li><b>{esc(aid)}</b>: {esc(text)}</li>" for aid, text in resolved]
        lines += ["</ul>"]
    else:
        lines += _md_section("Assumptions",
                             [f"- **{aid}**: {text}" for aid, text in resolved] or ["_(none declared)_"])

    # KPI summary (mean/median/p95/CI)
    summary = frames.get("summary")
    if summary is not None and len(summary):
        rows = [[str(kpi), _fmt(r.get("mean")), _fmt(r.get("median")), _fmt(r.get("p95")),
                 _fmt(r.get("ci_half")), _fmt(r.get("rel_half")), _fmt(r.get("n"))]
                for kpi, r in summary.iterrows()]
        lines += _md_section("KPI summary (mean / median / p95 / CI)",
                             _md_table(rows, ["kpi", "mean", "median", "p95", "ci_half",
                                              "rel_half", "n"]))

    # paired differences
    paired = frames.get("paired")
    if paired is not None and len(paired):
        rows = [[str(r.get("scenario")), str(r.get("kpi")), _fmt(r.get("base_mean")),
                 _fmt(r.get("scn_mean")), _fmt(r.get("mean_diff")), _fmt(r.get("pct_diff")),
                 f"[{_fmt(r.get('ci_low'))}, {_fmt(r.get('ci_high'))}]",
                 _fmt(r.get("p_paired_t")), _fmt(r.get("p_wilcoxon"))]
                for _, r in paired.iterrows()]
        lines += _md_section("Paired differences vs baseline",
                             _md_table(rows, ["scenario", "kpi", "base_mean", "scn_mean", "mean_diff",
                                              "%diff", "CI", "p (paired t)", "p (Wilcoxon)"]))

    # bottleneck
    btl = frames.get("bottleneck")
    if btl is not None and len(btl):
        rows = []
        for _, r in btl.iterrows():
            utils = ", ".join(f"{c.removeprefix('util_')}={_fmt(v)}" for c, v in r.items()
                              if str(c).startswith("util_"))
            rows.append([str(r.get("scenario")), utils, str(r.get("binding_constraint")),
                         str(r.get("baseline_binding")), str(bool(r.get("moved")))])
        lines += _md_section("Bottlenecks",
                             _md_table(rows, ["scenario", "utilisation", "binding", "baseline binding",
                                              "moved"]))

    # resilience
    res = frames.get("resilience")
    if res is not None:
        if isinstance(res, pd.DataFrame) and len(res):
            lines += _md_section("Resilience",
                                 _md_table(_frame_rows(res), list(map(str, res.columns))))
        else:
            lines += _md_section("Resilience", ["_(no resilience events in window)_"])

    # economics
    eco = frames.get("economics")
    if eco is not None and len(eco):
        rows = [[str(r.get("scenario")), _fmt(r.get("delta_margin")), _fmt(r.get("capex")),
                 _fmt(r.get("annualized_capex")), _fmt(r.get("npv")), _fmt(r.get("payback_years")),
                 _fmt(r.get("cost_per_teu"))] for _, r in eco.iterrows()]
        lines += _md_section("Economics",
                             _md_table(rows, ["scenario", "Δ margin", "capex", "annualised capex",
                                              "NPV", "payback (y)", "cost/TEU"]))

    lines += _md_section("Simulation health", _health_lines(health))
    lines += _figures_html(figures) if html else _figures_md(figures)
    lines += _manifest_footer(health)

    if html:
        lines += ["</body></html>"]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text("\n".join(lines) + "\n")


def gantt_timeline(events, intervals, out_path: str, entities: list | None = None) -> None:
    """Berth/equipment Gantt for debugging and stakeholder communication.

    ``intervals``: the contiguous interval frame ``[entity_id, state, reason, cause, t0, t1]``.
    ``entities``: subset to plot; ``None`` = the ``entities`` with the most occupied/working time
    (top 24). ``vessel_arrival``/``vessel_departure`` events (when present in ``events``) are drawn
    as vertical markers. Saved via matplotlib (format from ``out_path`` extension).
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ivs = intervals
    if entities is None:
        busy = ivs[ivs.state.astype(str).isin(("occupied", "working"))]
        total = busy.groupby("entity_id").apply(
            lambda g: float((g.t1 - g.t0).sum()), include_groups=False)
        entities = list(total.sort_values(ascending=False).head(24).index)
    sub = ivs[ivs.entity_id.isin(entities)].copy()
    fig, ax = plt.subplots(figsize=(max(8.0, 0.12 * max(len(entities), 1)),
                                    max(3.0, 0.35 * len(entities))))
    colors = {"occupied": "#1f77b4", "working": "#2ca02c", "idle": "#d9d9d9", "down": "#d62728",
              "degraded": "#ff7f0e"}
    for row, (_, r) in enumerate(sub.iterrows()):
        ax.barh(row, max(float(r.t1) - float(r.t0), 0.0), left=float(r.t0), height=0.8,
                color=colors.get(str(r.state), "#7f7f7f"), edgecolor="none")
    etypes = {"vessel_arrival", "vessel_departure"}
    if events is not None and len(events) and "event_type" in events.columns:
        mark = events[events.event_type.astype(str).isin(etypes)]
        if len(mark) and "t" in mark.columns:
            ax.vlines(pd.to_numeric(mark.t, errors="coerce"), -0.5, len(entities) - 0.5,
                      colors="k", linestyles=":", linewidths=0.5)
    ax.set_yticks(range(len(entities)))
    ax.set_yticklabels(entities, fontsize=7)
    ax.invert_yaxis()
    ax.set_xlabel("time (h)")
    ax.set_title("Resource timeline")
    ax.margins(x=0.01)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for c in
               dict.fromkeys(colors.get(str(s), "#7f7f7f") for s in sub.state)]
    ax.legend(handles, sorted({str(s) for s in sub.state}), loc="upper right", fontsize=7)
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path)
    plt.close(fig)