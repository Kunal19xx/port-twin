"""CLI. Gist §8: ``port-twin run --config baseline.yaml --scenario cyclone.yaml --reps 30``."""
from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    """Subcommands (all implemented as thin wrappers; no logic in the CLI):
    validate-config, run, sweep, compare, sensitivity, stress, breakeven, calibrate, validate, report, generate-data.
    ``run``: --config PATH --scenario PATH (repeatable => compound) --reps N --jobs N --out DIR --resume --seed N."""
    p = argparse.ArgumentParser(prog="port-twin")
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--config", required=True)
    r.add_argument("--scenario", action="append", default=[])
    r.add_argument("--reps", type=int)
    r.add_argument("--jobs", type=int, default=1)
    r.add_argument("--out", default="runs")
    r.add_argument("--resume", action="store_true")
    r.add_argument("--seed", type=int)
    v = sub.add_parser("validate-config")
    v.add_argument("--config", required=True)
    v.add_argument("--scenario", action="append", default=[])
    for name in ("sweep", "compare", "sensitivity", "stress", "breakeven", "calibrate", "validate", "report",
                 "generate-data"):
        s = sub.add_parser(name)
        s.add_argument("--config")
        s.add_argument("--out", default="runs")
    return p


def main(argv: list[str] | None = None) -> int:
    """Dispatch to handlers in ``experiments``/``calibration``/``validation``; exit non-zero on ConfigError
    or InvariantViolation with a readable message."""
    raise NotImplementedError("cli.main")
