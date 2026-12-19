#!/usr/bin/env python
"""Aggregate per-epoch histories and test reports into CSVs, summary tables, and curves.

Usage:
    python scripts/aggregate_runs.py --runs-dir runs --out-dir runs/aggregate
"""

from __future__ import annotations

import argparse
import json

from scd.aggregate import aggregate


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out-dir", default=None, help="default: <runs-dir>/aggregate")
    ap.add_argument("--no-plots", action="store_true")
    args = ap.parse_args()

    res = aggregate(args.runs_dir, args.out_dir, make_plots=not args.no_plots)
    print(f"[aggregate] {res['n_runs']} runs")
    print(f"[aggregate] per-epoch metrics -> {res['epoch_metrics']}")
    print(f"[aggregate] run summary       -> {res['run_summary']}")
    print(f"[aggregate] summary           -> {res['summary_json']} / {res['summary_md']}")
    for p in res["plots"]:
        print(f"[aggregate] plot              -> {p}")
    print(json.dumps(res["aggregate"], indent=2, default=str))


if __name__ == "__main__":
    main()
