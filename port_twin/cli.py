"""CLI. Gist §8: ``port-twin run --config baseline.yaml --scenario cyclone.yaml --reps 30``."""
from __future__ import annotations

import argparse

import pandas as pd

from port_twin.config.loader import config_hash, resolve_config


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
        s.add_argument("--scenario", action="append", default=[])
        s.add_argument("--reps", type=int)
        s.add_argument("--kpi")
        s.add_argument("--params")  # sensitivity: JSON {config path: value | DistSpec dict}
        s.add_argument("--param")  # breakeven: integer parameter path
        s.add_argument("--threshold", type=float)
        s.add_argument("--target", type=float)
        s.add_argument("--lo", type=float)
        s.add_argument("--hi", type=float)
    return p


def main(argv: list[str] | None = None) -> int:
    """Dispatch to handlers in ``experiments``/``calibration``/``validation``; exit non-zero on ConfigError
    or InvariantViolation with a readable message."""
    import sys

    from port_twin.config.loader import ConfigError
    from port_twin.verification.invariants import InvariantViolationError

    args = build_parser().parse_args(argv)
    try:
        return _dispatch(args)
    except ConfigError as exc:
        print(f"config error: {exc}", file=sys.stderr)
        return 2
    except InvariantViolationError as exc:
        print(f"invariant violation: {exc}", file=sys.stderr)
        return 3
    except NotImplementedError as exc:
        print(f"not implemented yet: {exc}", file=sys.stderr)
        return 2
    except (ValueError, KeyError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


def _require(args, *names):
    """Fail with exit code 2 when a required flag is missing."""
    import sys

    for name in names:
        if getattr(args, name, None) is None:
            print(f"error: --{name} is required for this subcommand", file=sys.stderr)
            raise SystemExit(2)


def _load_results(args, reps_default: int | None = None):
    """Run baseline + every --scenario overlay; return (base_cfg, {name: cfg}, {name: replications df})."""
    import os

    from port_twin.experiments.replications import run_replications

    base_cfg = resolve_config(args.config, [])
    reps = args.reps if getattr(args, "reps", None) else base_cfg.run.replications
    cfgs = {}
    for sp in getattr(args, "scenario", []):
        cfgs[os.path.splitext(os.path.basename(sp))[0]] = resolve_config(args.config, [sp])
    results = {"baseline": run_replications(base_cfg, reps, out_dir=args.out, scenario_name="baseline",
                                            resume=True)}
    for name, cfg in cfgs.items():
        results[name] = run_replications(cfg, reps, out_dir=args.out, scenario_name=name, resume=True)
    return base_cfg, cfgs, results


def _dispatch(args) -> int:
    import json
    import os
    import sys

    if args.cmd == "validate-config":
        cfg = resolve_config(args.config, args.scenario)
        print(f"config OK: {cfg.name} (hash {config_hash(cfg)[:12]})")
        return 0

    if args.cmd == "run":
        from port_twin.experiments.replications import run_replications

        cfg = resolve_config(args.config, args.scenario)
        if args.seed is not None:
            cfg.run.seed = args.seed
        reps = args.reps if args.reps else cfg.run.replications
        name = os.path.splitext(os.path.basename(args.scenario[-1]))[0] if args.scenario else cfg.name
        df = run_replications(cfg, reps, out_dir=args.out, scenario_name=name,
                              n_jobs=args.jobs, resume=args.resume)
        rep_dir = os.path.join(args.out, name)
        os.makedirs(rep_dir, exist_ok=True)
        csv_path = os.path.join(rep_dir, "replications.csv")
        df.to_csv(csv_path, index=False)
        print(f"ran {len(df)} replications -> {csv_path}")
        return 0

    if args.cmd == "sweep":
        from port_twin.experiments.scenarios import expand_scenario, load_library

        _require(args, "config")
        library = load_library(os.path.dirname(os.path.abspath(args.config)))
        from port_twin.config.loader import load_scenario

        scn = load_scenario(args.config)
        if scn.name not in library:
            library[scn.name] = scn
        base_dir = os.path.dirname(os.path.abspath(args.config))
        base_cfg = resolve_config(os.path.join(base_dir, "baseline.yaml"), [])
        points = expand_scenario(base_cfg, library[scn.name], library)
        reps = args.reps if args.reps else 1
        rows = []
        for point in points:
            df = run_replications(point.cfg, reps, out_dir=args.out, scenario_name=point.name,
                                  resume=True)
            row = {"point": point.name}
            for col in df.columns:
                if col == "replication":
                    continue
                row[col] = float(pd.to_numeric(df[col], errors="coerce").mean())
            rows.append(row)
        out_df = pd.DataFrame(rows)
        os.makedirs(args.out, exist_ok=True)
        csv_path = os.path.join(args.out, f"sweep_{scn.name}.csv")
        out_df.to_csv(csv_path, index=False)
        print(f"swept {len(points)} points -> {csv_path}")
        return 0

    if args.cmd in ("compare", "report"):
        from port_twin.experiments.compare import bottleneck_analysis, compare_to_baseline, \
            economic_impact

        _require(args, "config")
        base_cfg, cfgs, results = _load_results(args)
        paired = compare_to_baseline(results)
        btl = bottleneck_analysis(results)
        os.makedirs(args.out, exist_ok=True)
        paired.to_csv(os.path.join(args.out, "paired_differences.csv"), index=False)
        btl.to_csv(os.path.join(args.out, "bottlenecks.csv"), index=False)
        eco = economic_impact(results, base_cfg, cfgs)
        eco.to_csv(os.path.join(args.out, "economic_impact.csv"), index=False)
        print(f"compared {len(cfgs)} scenario(s) vs baseline -> {args.out}")
        if args.cmd == "report":
            from port_twin.experiments.reporting import write_report
            from port_twin.config.overlay import config_diff
            from port_twin.metrics.aggregate import summarize_replications

            diffs: list = []
            for name, cfg in cfgs.items():
                base_dict = base_cfg.model_dump()
                scn_dict = cfg.model_dump()
                for path, old, new in config_diff(base_dict, scn_dict):
                    diffs.append((f"{name}:{path}", old, new))
            health = {"conservation_checked": True, "invariants_checked": True,
                      "invariant_violations": {}}
            summary = {name: summarize_replications(df) for name, df in results.items()}
            summary = pd.concat(summary, names=["scenario"]) if summary else None
            write_report({"summary": summary, "paired": paired, "bottleneck": btl, "economics": eco},
                         diffs, list(base_cfg.assumptions), health,
                         os.path.join(args.out, "report.md"))
            print(f"report -> {os.path.join(args.out, 'report.md')}")
        return 0

    if args.cmd == "sensitivity":
        from port_twin.experiments.sensitivity import one_at_a_time, tornado_plot

        _require(args, "config", "kpi", "params")
        cfg = resolve_config(args.config, [])
        with open(args.params) as fh:
            parameters = json.load(fh)
        reps = args.reps if args.reps else 5
        df = one_at_a_time(cfg, parameters, args.kpi, reps)
        os.makedirs(args.out, exist_ok=True)
        csv_path = os.path.join(args.out, f"sensitivity_{args.kpi}.csv")
        df.to_csv(csv_path, index=False)
        try:
            tornado_plot(df, os.path.join(args.out, f"tornado_{args.kpi}.png"))
        except ImportError:
            print("warning: matplotlib unavailable, tornado chart skipped", file=sys.stderr)
        print(f"sensitivity -> {csv_path}")
        return 0

    if args.cmd == "stress":
        from port_twin.experiments.analysis_modes import stress_test

        _require(args, "config", "kpi", "threshold")
        cfg = resolve_config(args.config, [])
        kwargs = {}
        if args.lo is not None:
            kwargs["lo"] = args.lo
        if args.hi is not None:
            kwargs["hi"] = args.hi
        if args.reps:
            kwargs["reps"] = args.reps
        result = stress_test(cfg, args.kpi, args.threshold, **kwargs)
        print(json.dumps(result, indent=2))
        return 0

    if args.cmd == "breakeven":
        from port_twin.experiments.analysis_modes import break_even_search

        _require(args, "config", "kpi", "target", "param")
        cfg = resolve_config(args.config, [])
        kwargs = {}
        if args.lo is not None:
            kwargs["lo"] = int(args.lo)
        if args.hi is not None:
            kwargs["hi"] = int(args.hi)
        if args.reps:
            kwargs["reps"] = args.reps
        result = break_even_search(cfg, args.param, args.kpi, args.target, **kwargs)
        print(json.dumps(result, indent=2))
        return 0

    if args.cmd == "generate-data":
        import runpy
        import subprocess

        script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                              "scripts", "generate_data.py")
        cmd = [sys.executable, script, "--out", args.out]
        return subprocess.call(cmd)

    # calibrate / validate: Phase 8 handlers (calibration.*, validation.*) are not implemented yet
    print(f"error: '{args.cmd}' is not implemented yet (Phase 8)", file=sys.stderr)
    return 2
