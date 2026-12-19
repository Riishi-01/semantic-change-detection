#!/usr/bin/env python
"""Compute per-band clip bounds + mu/sigma for Stage 2 from the train split only."""

from __future__ import annotations

import argparse
from pathlib import Path

from scd.data.worldcover_dataset import compute_stats, save_stats


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="data/stage2_worldcover")
    ap.add_argument("--out", default=None, help="default: <root>/norm_stats.json")
    args = ap.parse_args()

    stats = compute_stats(args.root, split="train")
    out = Path(args.out) if args.out else Path(args.root) / "norm_stats.json"
    save_stats(stats, out)
    print(f"[stats] wrote {out}")
    print(f"[stats] mu={[round(v, 4) for v in stats['mu']]} sigma={[round(v, 4) for v in stats['sigma']]}")


if __name__ == "__main__":
    main()
