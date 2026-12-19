#!/usr/bin/env python
"""Aggregate the AOI validation pass into ``summary.csv`` and ``report.md``."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/aoi_validation.json")
    ap.add_argument("--aoi-root", default="data/real_world_aoi")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    root = Path(args.aoi_root)
    rows = []
    for aoi in cfg["aois"]:
        d = root / aoi["name"]
        sm_path, fm_path = d / "summary.json", d / "fetch_manifest.json"
        if not (sm_path.exists() and fm_path.exists()):
            print(f"[skip] {aoi['name']}: missing summary.json or fetch_manifest.json")
            continue
        sm = json.loads(sm_path.read_text())
        fm = json.loads(fm_path.read_text())
        top = sorted(sm["class_frac_of_changed"].items(), key=lambda kv: -kv[1])[:4]
        rows.append({
            "aoi": aoi["name"], "region": aoi.get("region"), "tile": aoi["tile"],
            "early_date": fm["early"]["date"], "late_date": fm["late"]["date"],
            "scl_bad_early": round(fm["early"]["scl_bad_frac"], 4),
            "scl_bad_late": round(fm["late"]["scl_bad_frac"], 4),
            "nodata_frac": round(sm["nodata_frac"], 4),
            "unchanged_frac": round(sm["unchanged_frac"], 4),
            "changed_frac": round(sm["changed_frac"], 4),
            "ambiguous_frac_of_changed": round(sm["ambiguous_frac_of_changed"], 4),
            "top_classes": "; ".join(f"{k}:{v:.2f}" for k, v in top if v > 0),
        })

    if not rows:
        raise SystemExit(f"no AOI results under {root}; run fetch_aoi_pair.py and run_inference.py first")

    out_csv = root / "summary.csv"
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md = [
        "# Real-world AOI validation — summary",
        "",
        "| AOI | region | tile | early | late | nodata | changed | ambiguous/changed | top classes (share of changed) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        md.append(
            f"| {r['aoi']} | {r['region']} | {r['tile']} | {r['early_date']} | {r['late_date']} | "
            f"{r['nodata_frac']} | {r['changed_frac']} | {r['ambiguous_frac_of_changed']} | {r['top_classes']} |"
        )
    (root / "report.md").write_text("\n".join(md) + "\n")
    print(f"[aoi] wrote {out_csv} and {root / 'report.md'} ({len(rows)} AOIs)")


if __name__ == "__main__":
    main()
