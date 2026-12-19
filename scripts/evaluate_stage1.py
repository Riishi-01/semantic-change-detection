#!/usr/bin/env python
"""Evaluate a frozen Stage-1 checkpoint with full-scene tiled inference + threshold sweep."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from scd.config import Config
from scd.data.oscd_dataset import OscdDataset
from scd.evaluate import evaluate_stage1
from scd.models.factory import build_model
from scd.training.checkpoint import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/stage1_oscd.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    device = torch.device(args.device) if args.device != "auto" else (
        torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    )
    ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    ds = OscdDataset(cfg.data_root, args.split)
    stats = ckpt["manifest"].get("norm_stats")
    result = evaluate_stage1(model, ds, device, window=cfg.window_size, stride=cfg.stride, norm_stats=stats)
    print(json.dumps({
        "split": args.split,
        "n_cities": len(ds),
        "best": result["best"],
        "at_0.5": result["at_0.5"],
        "confusion_best": result["confusion_best"],
    }, indent=2))


if __name__ == "__main__":
    main()
