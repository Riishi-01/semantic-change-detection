#!/usr/bin/env python
"""Evaluate a frozen Stage-2 checkpoint on the val or test split (docs/plan/02 §9)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from scd.config import Config
from scd.data.worldcover_dataset import WorldCoverDataset
from scd.data.worldcover_labels import INDEX_TO_NAME
from scd.evaluate import evaluate_stage2
from scd.models.factory import build_model
from scd.training.checkpoint import load_checkpoint


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/stage2_worldcover.yaml")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    device = torch.device(args.device) if args.device != "auto" else (
        torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    )
    ckpt = load_checkpoint(args.checkpoint, map_location="cpu")
    manifest = ckpt["manifest"]
    root = Path(cfg.data_root)
    stats = manifest.get("norm_stats") or json.loads((root / "norm_stats.json").read_text())

    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    ds = WorldCoverDataset(root, args.split, norm_stats=stats)
    loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
    result = evaluate_stage2(model, loader, device, cfg.num_classes, cfg.ignore_index, INDEX_TO_NAME)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
