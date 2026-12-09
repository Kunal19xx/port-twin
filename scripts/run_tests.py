#!/usr/bin/env python3
"""Run every pytest test case INDIVIDUALLY, time each one, and report.

Why: some tests are slow (full-simulation replications); a single suite run hides which ones and a
hang blocks everything. This script isolates each test with its own timeout.

Usage:
    scripts/run_tests.py                        # run all tests (parallel, one process per test)
    scripts/run_tests.py --exclude mmc --exclude statistical
    scripts/run_tests.py --only unit/test_phase8.py
    scripts/run_tests.py --jobs 8 --timeout 60 --slow-threshold 20

Note: tests run in separate subprocesses, so --jobs parallelism is safe even for
CPU-heavy simulation tests; total wall time ~= sum(slowest test, sum/jobs).

Opt-outs (any time):
    * CLI: repeatable --exclude SUBSTR patterns (matched against the full test id).
    * File:  scripts/test_excludes.txt - one pattern per line, '#' comments allowed.
    * Env:   TEST_EXCLUDES="pattern1,pattern2"

Output: runs/test_times.csv (test_id,status,seconds) + a summary listing SLOW tests
(default: > 20 s, keep this list in HANDOVER.md) and failures/timeouts.
"""
from __future__ import annotations

import argparse
import csv
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_PYTHON = "/home/kunal/.venv/bin/python"  # project .venv has no pytest (see HANDOVER.md §1)
EXCLUDES_FILE = os.path.join(ROOT, "scripts", "test_excludes.txt")


def collect_tests(py: str) -> list[str]:
    """All test ids via pytest --collect-only."""
    out = subprocess.run([py, "-m", "pytest", "--collect-only"], cwd=ROOT,
                         capture_output=True, text=True, timeout=300)
    return [line.strip() for line in out.stdout.splitlines() if "::" in line]


def load_excludes(args_excludes: list[str]) -> list[str]:
    patterns = list(args_excludes)
    if os.path.exists(EXCLUDES_FILE):
        with open(EXCLUDES_FILE) as fh:
            patterns += [l.strip() for l in fh if l.strip() and not l.startswith("#")]
    if os.environ.get("TEST_EXCLUDES"):
        patterns += [p.strip() for p in os.environ["TEST_EXCLUDES"].split(",") if p.strip()]
    return patterns


def run_one(py: str, test_id: str, timeout: float) -> tuple[str, float]:
    """Run one test id; return (status, seconds). Status: pass/fail/error/timeout."""
    t0 = time.monotonic()
    try:
        proc = subprocess.run([py, "-m", "pytest", test_id, "-q", "--no-header", "-p", "no:cacheprovider"],
                              cwd=ROOT, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return "timeout", timeout
    secs = time.monotonic() - t0
    tail = proc.stdout + proc.stderr
    if proc.returncode == 0:
        return ("skip" if "skipped" in tail or "deselected" in tail else "pass"), secs
    if proc.returncode == 2:
        return "error", secs
    return "fail", secs


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exclude", action="append", default=[], help="substring pattern; repeatable")
    ap.add_argument("--only", action="append", default=[], help="run only ids containing this substring")
    ap.add_argument("--timeout", type=float, default=90.0, help="per-test timeout seconds (default 90)")
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 8,
                    help="parallel test processes (default: all CPUs)")
    ap.add_argument("--slow-threshold", type=float, default=20.0,
                    help="seconds above which a test is flagged SLOW (default 20)")
    ap.add_argument("--python", default=DEFAULT_PYTHON)
    ap.add_argument("--report", default=os.path.join(ROOT, "runs", "test_times.csv"))
    args = ap.parse_args()

    py = args.python
    excludes = load_excludes(args.exclude)
    tests = collect_tests(py)
    if not tests:
        print("error: no tests collected", file=sys.stderr)
        return 2

    def keep(tid: str) -> bool:
        if args.only and not any(p in tid for p in args.only):
            return False
        return not any(p in tid for p in excludes)

    selected = [t for t in tests if keep(t)]
    print(f"{len(selected)}/{len(tests)} tests selected | jobs={args.jobs} timeout={args.timeout:g}s "
          f"(excludes: {excludes or 'none'}; only: {args.only or 'all'})", flush=True)

    rows: list[tuple[str, str, float]] = []
    lock = threading.Lock()
    done = {"n": 0}

    def work(tid: str) -> None:
        status, secs = run_one(py, tid, args.timeout)
        with lock:
            done["n"] += 1
            rows.append((tid, status, secs))
            flag = " SLOW" if secs > args.slow_threshold and status == "pass" else ""
            print(f"[{done['n']:3d}/{len(selected)}] {secs:7.1f}s  {status.upper():7s} {tid}{flag}",
                  flush=True)

    t_start = time.monotonic()
    with ThreadPoolExecutor(max_workers=max(1, args.jobs)) as pool:
        list(pool.map(work, selected))
    wall = time.monotonic() - t_start

    slow = [(tid, secs) for tid, status, secs in rows
            if status == "pass" and secs > args.slow_threshold]
    bad = [(tid, status, secs) for tid, status, secs in rows if status in ("fail", "error", "timeout")]

    os.makedirs(os.path.dirname(args.report) or ".", exist_ok=True)
    with open(args.report, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["test_id", "status", "seconds"])
        w.writerows(rows)

    total = sum(s for _, _, s in rows)
    print(f"\nwall {wall:.0f}s | cpu-sum {total:.0f}s | {len(rows)} tests; report -> {args.report}")
    if slow:
        print(f"SLOW (>{args.slow_threshold:g}s) - keep this list in HANDOVER.md:")
        for tid, secs in sorted(slow, key=lambda r: -r[1]):
            print(f"  {secs:7.1f}s  {tid}")
    if bad:
        print("PROBLEMS:")
        for tid, status, secs in bad:
            print(f"  {secs:7.1f}s  {status.upper():7s} {tid}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())