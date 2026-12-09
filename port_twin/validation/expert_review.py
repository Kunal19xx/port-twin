"""Structured face-validation with operations staff (sign-off artefact)."""
from __future__ import annotations

import os
from typing import Any


def generate_review_pack(results, assumptions: list, out_path: str) -> None:
    """Produce a checklist: assumptions with 'agree/disagree/comment' columns, KPI plausibility table,
    animated or Gantt timeline of one replication, and a sign-off block (name, date, scope).

    ``results`` is a mapping with optional keys ``kpis`` (per-replication summary DataFrame or
    {kpi: mean}), ``validation`` (output of ``validation.historical.validate_baseline`` /
    ``validation.replay.replay_disruption``), ``events`` (event DataFrame for the Gantt), and
    ``config_name``. The pack is a single Markdown file at ``out_path``; when
    ``results["gantt_path"]`` is given, the existing timeline image is linked instead of redrawn.
    """
    kpis = results.get("kpis") if isinstance(results, dict) else None
    validation = results.get("validation") if isinstance(results, dict) else {}
    config_name = (results or {}).get("config_name", "baseline") if isinstance(results, dict) else "baseline"

    lines: list[str] = []
    lines.append(f"# Expert review pack — {config_name}")
    lines.append("")
    lines.append("Face-validation checklist for operations staff. Mark every assumption **agree** or")
    lines.append("**disagree** and comment; the sign-off block at the bottom records who accepted the model.")
    lines.append("")

    # 1. assumptions checklist
    lines.append("## 1. Assumptions (docs/ASSUMPTIONS.md)")
    lines.append("")
    lines.append("| ID | Assumption | Agree / Disagree | Comment |")
    lines.append("| --- | --- | --- | --- |")
    for a in assumptions:
        aid = getattr(a, "id", None) or (a.get("id") if isinstance(a, dict) else str(a))
        text = getattr(a, "statement", None) or (a.get("statement", "") if isinstance(a, dict) else "")
        lines.append(f"| {aid} | {text} |  |  |")
    lines.append("")

    # 2. KPI plausibility table
    lines.append("## 2. KPI plausibility (simulated vs observed)")
    lines.append("")
    lines.append("| KPI | Sim mean | Observed / target | Within tolerance | KS pass |")
    lines.append("| --- | --- | --- | --- | --- |")
    for kpi, entry in _kpi_rows(kpis, validation):
        lines.append(f"| {kpi} | {entry['sim']} | {entry['observed']} | {entry['tol']} | {entry['ks']} |")
    lines.append("")

    # 3. timeline of one replication
    lines.append("## 3. Timeline of one replication")
    lines.append("")
    gantt_path = (results or {}).get("gantt_path") if isinstance(results, dict) else None
    if gantt_path and os.path.exists(gantt_path):
        lines.append(f"![Gantt timeline]({os.path.basename(gantt_path)})")
    else:
        lines.append("_(no Gantt timeline provided — run `cli report` for one, or attach a screenshot of one "
                     "replication's berth occupancy)_")
    lines.append("")

    # 4. sign-off
    lines.append("## 4. Sign-off")
    lines.append("")
    lines.append("| Name | Role | Date | Scope (config + run ids reviewed) | Signature |")
    lines.append("| --- | --- | --- | --- | --- |")
    lines.append("|  |  |  |  |  |")
    lines.append("")

    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or ".", exist_ok=True)
    with open(out_path, "w") as fh:
        fh.write("\n".join(lines))


def _kpi_rows(kpis: Any, validation: dict) -> list[dict]:
    """Flatten sim KPI means and validation verdicts into review-table rows."""
    means: dict[str, Any] = {}
    if kpis is not None:
        if hasattr(kpis, "mean"):  # pandas DataFrame of replications
            means = kpis.mean(numeric_only=True).to_dict()
        elif isinstance(kpis, dict):
            means = dict(kpis)
    rows: list[tuple[str, dict]] = []
    for kpi, entry in validation.items():
        if kpi in ("overall_pass",) or not isinstance(entry, dict):
            continue
        observed = entry.get("tolerance", {}).get("observed", entry.get("sim_mean", ""))
        rows.append((kpi, {
            "sim": _fmt(entry.get("sim_mean", means.get(kpi, ""))),
            "observed": _fmt(observed),
            "tol": _verdict(entry.get("tolerance", {}).get("pass", entry.get("pass"))),
            "ks": _verdict(entry.get("ks", {}).get("pass")),
        }))
    for kpi, mean in means.items():
        if kpi not in validation:
            rows.append((kpi, {"sim": _fmt(mean), "observed": "", "tol": "—", "ks": "—"}))
    return rows


def _verdict(value: Any) -> str:
    """Boolean/None -> human verdict glyph."""
    if value is True:
        return "✅ pass"
    if value is False:
        return "❌ fail"
    return "—"


def _fmt(value: Any) -> str:
    if isinstance(value, float):
        return f"{value:.3g}"
    return str(value)