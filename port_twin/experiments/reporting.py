"""Automatic report generation. Gist §8."""
from __future__ import annotations


def write_report(comparison, config_diff: list, assumptions: list, health: dict, out_path: str,
                 figures: dict | None = None) -> None:
    """Markdown/HTML: scenario description; config diff vs baseline; per-scenario assumptions (resolved from
    docs/ASSUMPTIONS.md IDs); KPI table with mean/median/p95/CI; paired differences; bottleneck table;
    resilience section; economics; simulation-health + validation status banner ('NOT VALIDATED' unless
    calibration report attached, gist §10.1); manifest footer."""
    raise NotImplementedError("reporting.write_report")


def gantt_timeline(events, intervals, out_path: str, entities: list | None = None) -> None:
    """Berth/equipment Gantt for debugging and stakeholder communication."""
    raise NotImplementedError("reporting.gantt_timeline")
