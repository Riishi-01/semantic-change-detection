#!/usr/bin/env python
"""Validate the OSCD and WorldCover + Sentinel-2 datasets against the project contracts."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from scd.contracts import BANDS, IGNORE_INDEX, NUM_CLASSES, TILE_SIZE
from scd.data.oscd_dataset import OscdDataset
from scd.data.worldcover_dataset import WorldCoverDataset


def validate_oscd(root: Path) -> list[str]:
    errors: list[str] = []
    if not (root / "Onera Satellite Change Detection dataset - Images").is_dir():
        return [f"OSCD not found at {root}; run scripts/fetch_oscd.py"]
    for split, expected in (("train", 14), ("test", 10)):
        ds = OscdDataset(root, split)
        if len(ds) != expected:
            errors.append(f"OSCD {split}: expected {expected} cities, found {len(ds)}")
        for i, region in enumerate(ds.regions):
            t1, t2, mask = ds[i]
            if t1.shape != t2.shape or t1.shape[0] != 4 or t1.shape[1:] != mask.shape:
                errors.append(f"OSCD {region}: shape mismatch t1={tuple(t1.shape)} t2={tuple(t2.shape)} mask={tuple(mask.shape)}")
            if set(torch.unique(mask).tolist()) - {0, 1}:
                errors.append(f"OSCD {region}: mask values outside {{0,1}}")
    return errors


def validate_worldcover(root: Path) -> list[str]:
    errors: list[str] = []
    manifest_path = root / "manifest.json"
    if not manifest_path.exists():
        return [f"missing {manifest_path}; run scripts/ingest_worldcover.py"]
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("bands") != list(BANDS):
        errors.append(f"worldcover: bands {manifest.get('bands')} != {list(BANDS)}")
    if manifest.get("num_classes") != NUM_CLASSES:
        errors.append(f"worldcover: num_classes {manifest.get('num_classes')} != {NUM_CLASSES}")
    patches = manifest.get("patches", [])
    if not patches:
        errors.append("worldcover: manifest has no patches")
        return errors
    counts = manifest.get("patch_counts", {})
    for split in ("train", "val", "test"):
        if counts.get(split, 0) == 0:
            errors.append(f"worldcover: split {split!r} has no patches")
    step = max(1, len(patches) // 50)
    allowed = set(range(NUM_CLASSES)) | {IGNORE_INDEX}
    for p in patches[::step]:
        f = root / "patches" / p["file"]
        if not f.exists():
            errors.append(f"worldcover: missing patch file {f}")
            continue
        d = np.load(f)
        img, lab = d["image"], d["label"]
        if img.shape != (4, TILE_SIZE, TILE_SIZE) or img.dtype != np.uint16:
            errors.append(f"worldcover: {p['file']} image {img.shape} {img.dtype}")
        if lab.shape != (TILE_SIZE, TILE_SIZE):
            errors.append(f"worldcover: {p['file']} label {lab.shape}")
        extra = set(np.unique(lab).tolist()) - allowed
        if extra:
            errors.append(f"worldcover: {p['file']} label values {sorted(extra)} not in 0..{NUM_CLASSES - 1} or {IGNORE_INDEX}")
    norm_path = root / "norm_stats.json"
    if not norm_path.exists():
        errors.append(f"missing {norm_path}; run scripts/compute_norm_stats.py")
    else:
        s = json.loads(norm_path.read_text())
        if s.get("bands") != list(BANDS):
            errors.append(f"worldcover: norm_stats bands {s.get('bands')} != {list(BANDS)}")
        for k in ("clip_lo", "clip_hi", "mu", "sigma"):
            if len(s.get(k, [])) != len(BANDS):
                errors.append(f"worldcover: norm_stats[{k}] length != {len(BANDS)}")
    for split in ("train", "val", "test"):
        try:
            if len(WorldCoverDataset(root, split, norm_stats=json.loads(norm_path.read_text()) if norm_path.exists() else None)) == 0:
                errors.append(f"worldcover: dataset split {split!r} is empty")
        except Exception as exc:
            errors.append(f"worldcover: split {split!r} failed to load: {exc}")
    return errors


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--oscd-root", default="data/oscd")
    ap.add_argument("--worldcover-root", default="data/stage2_worldcover")
    args = ap.parse_args()

    failed = False
    for name, errors in (
        ("oscd", validate_oscd(Path(args.oscd_root))),
        ("worldcover", validate_worldcover(Path(args.worldcover_root))),
    ):
        if errors:
            failed = True
            print(f"[FAIL] {name}: {len(errors)} issue(s)")
            for e in errors[:20]:
                print("  -", e)
        else:
            print(f"[OK]   {name}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
