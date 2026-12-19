#!/usr/bin/env python
"""Write report.json / report.md and plots for a trained checkpoint (val and/or test)."""

from __future__ import annotations

import argparse

import torch

from scd.report import make_report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--config", default=None, help="default: config chosen from the manifest module")
    ap.add_argument("--splits", nargs="+", default=None, help="default: stage2 val+test, stage1 test")
    ap.add_argument("--out-dir", default=None, help="default: checkpoint directory")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    device = None if args.device == "auto" else torch.device(args.device)
    report = make_report(args.checkpoint, config_path=args.config, splits=args.splits,
                         out_dir=args.out_dir, device=device)
    for split, res in report["splits"].items():
        if report["module"] == "stage2":
            print(f"{split}: mIoU {res['mIoU']:.4f} | mIoU_support>=0.5% {res['mIoU_support_0.5pct']:.4f} "
                  f"| pixel_acc {res['pixel_acc']:.4f}")
        else:
            print(f"{split}: best F1 {res['best']['f1']:.4f} @ threshold {res['best']['threshold']:.2f} "
                  f"| F1@0.5 {res['at_0.5']['f1']:.4f}")


if __name__ == "__main__":
    main()
