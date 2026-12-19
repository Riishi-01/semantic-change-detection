#!/usr/bin/env python
"""Stage-3 integration inference: co-registered (T1, T2) GeoTIFF pair -> uint8 state GeoTIFF.

State codes: 0 unchanged, 1..11 changed -> class, 12 ambiguous, 255 nodata.
Inputs must be 4-band [B2,B3,B4,B8] L2A DN rasters with the same CRS/transform/shape.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
import torch
import yaml

from scd.config import Config
from scd.inference import compose_pair_maps, write_class_raster
from scd.models.factory import build_model
from scd.training.checkpoint import load_checkpoint


def _read_raster(path: str):
    with rasterio.open(path) as ds:
        arr = ds.read()  # [C, H, W]
        profile = ds.profile.copy()
    return arr, profile


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/inference.yaml")
    ap.add_argument("--t1", required=True)
    ap.add_argument("--t2", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    inf = yaml.safe_load(Path(args.config).read_text())
    device = torch.device(args.device) if args.device != "auto" else (
        torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    )

    c1 = load_checkpoint(inf["stage1"]["checkpoint"], map_location="cpu")
    c2 = load_checkpoint(inf["stage2"]["checkpoint"], map_location="cpu")
    cfg1, cfg2 = Config.from_yaml(inf["stage1"]["config"]), Config.from_yaml(inf["stage2"]["config"])
    m1 = build_model(cfg1)
    m1.load_state_dict(c1["model"])
    m1.to(device).eval()
    m2 = build_model(cfg2)
    m2.load_state_dict(c2["model"])
    m2.to(device).eval()
    stats1, stats2 = c1["manifest"]["norm_stats"], c2["manifest"]["norm_stats"]

    t1_np, prof1 = _read_raster(args.t1)
    t2_np, prof2 = _read_raster(args.t2)
    if t1_np.shape != t2_np.shape:
        raise ValueError(f"T1/T2 shape mismatch: {t1_np.shape} vs {t2_np.shape}")
    if t1_np.shape[0] != 4:
        raise ValueError(f"expected 4 bands [B2,B3,B4,B8]; got {t1_np.shape[0]}")
    for key in ("crs", "transform"):
        if prof1.get(key) != prof2.get(key):
            raise ValueError(f"T1/T2 {key} differ: {prof1.get(key)} vs {prof2.get(key)}")

    t1 = torch.from_numpy(t1_np.astype(np.float32))
    t2 = torch.from_numpy(t2_np.astype(np.float32))
    nodata = (t1_np == 0).all(axis=0) | (t2_np == 0).all(axis=0)

    result = compose_pair_maps(
        t1, t2, m1, m2, stats1, stats2, device,
        tau1=float(inf["stage1"]["tau1"]), cmin=float(inf["cmin"]),
        window=int(inf["window_size"]), stride=int(inf["stride"]), nodata=nodata,
    )
    write_class_raster(args.out, result["state"], prof1)
    vals, counts = np.unique(result["state"], return_counts=True)
    print(json.dumps({
        "out": args.out, "shape": list(result["state"].shape),
        "state_counts": {str(int(v)): int(c) for v, c in zip(vals, counts)},
    }, indent=2))


if __name__ == "__main__":
    main()
