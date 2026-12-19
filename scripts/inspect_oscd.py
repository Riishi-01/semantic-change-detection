#!/usr/bin/env python
"""Investigate the OSCD dataset: shapes, dtypes, per-city change fraction, bands."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scd.data.oscd_dataset import OscdDataset


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/oscd")
    ap.add_argument("--out", default="data/oscd/inspect.json")
    args = ap.parse_args()

    summary = {}
    for split in ("train", "test"):
        ds = OscdDataset(args.root, split=split)
        rows = []
        for i, region in enumerate(ds.regions):
            t1, t2, mask = ds[i]
            rows.append({
                "region": region,
                "shape": list(mask.shape),
                "change_fraction": round(float(mask.float().mean()), 5),
                "t1_min_max": [float(t1.min()), float(t1.max())],
                "mask_values": sorted(int(v) for v in np.unique(mask.numpy())),
                "dtype": str(t1.dtype),
            })
        summary[split] = rows
        print(f"\n=== {split} ({len(rows)} cities) ===")
        for r in rows:
            print(f"{r['region']:12s} {r['shape']} change={r['change_fraction']:.4f} "
                  f"DN=[{r['t1_min_max'][0]:.0f},{r['t1_min_max'][1]:.0f}] values={r['mask_values']}")
        fracs = [r["change_fraction"] for r in rows]
        print(f"  shape range: {sorted({tuple(r['shape']) for r in rows})}")
        print(f"  change fraction: mean={np.mean(fracs):.4f} min={min(fracs):.4f} max={max(fracs):.4f}")

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(summary, indent=2))
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
