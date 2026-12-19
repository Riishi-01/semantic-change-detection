#!/usr/bin/env python
"""Bundle run artifacts (checkpoints, manifests, logs, history, plots, reports) into one archive."""

from __future__ import annotations

import argparse
import csv
import json
import tarfile
from pathlib import Path

ARTIFACT_NAMES = ("ckpt_best.pt", "manifest.json", "train.log", "history.jsonl",
                  "report.json", "report.md")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--out", default="outputs_bundle.tar.gz")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    run_dirs = sorted({p.parent for p in runs_dir.rglob("manifest.json")})
    if not run_dirs:
        raise SystemExit(f"no runs with manifest.json under {runs_dir}")

    rows = []
    for rd in run_dirs:
        man = json.loads((rd / "manifest.json").read_text())
        metric = man.get("metric", {})
        rows.append({
            "run": str(rd),
            "module": man.get("module"),
            "seed": man.get("seed"),
            "best_epoch": man.get("epoch"),
            "metric": "; ".join(f"{k}={v:.4f}" for k, v in metric.items() if isinstance(v, (int, float))),
        })

    out = Path(args.out)
    summary = out.with_name("runs_summary.csv")
    with open(summary, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["run", "module", "seed", "best_epoch", "metric"])
        writer.writeheader()
        writer.writerows(rows)

    with tarfile.open(out, "w:gz") as tar:
        tar.add(summary, arcname=summary.name)
        for rd in run_dirs:
            files = {rd / n for n in ARTIFACT_NAMES if (rd / n).exists()}
            files.update(rd.glob("*.png"))
            for f in sorted(files):
                tar.add(f, arcname=str(f))

    print(f"[bundle] {len(run_dirs)} runs -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    print(f"[bundle] summary -> {summary}")


if __name__ == "__main__":
    main()
