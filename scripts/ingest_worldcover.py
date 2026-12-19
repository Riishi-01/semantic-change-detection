#!/usr/bin/env python
"""Ingest WorldCover 2020 + Sentinel-2 L2A into 256x256 training patches (Phase 0).

For each fetched S2 tile:
  1. reproject the covering WorldCover tile onto the S2 10 m grid (nearest),
  2. map WorldCover codes -> 0..10 (ignore 255),
  3. read B02/B03/B04/B08 + SCL over 256x256 windows,
  4. drop windows with too much cloud/nodata or nodata labels,
  5. save (image [4,256,256] uint16, label [256,256] uint8) as ``.npz``,
  6. assign a spatial 70/15/15 split by (tile, block) and write a manifest.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as warp_transform
from rasterio.windows import Window

from scd.data.worldcover_labels import INDEX_TO_NAME, to_index

LOGGER = logging.getLogger("scd.ingest")

TILE = 256
# Spatial grouping for splits: patches in the same ~0.05 degree cell share a split.
# This also groups the ~10 km overlap between adjacent same-zone S2 tiles.
BLOCK_DEG = 0.05
BANDS = ["B02", "B03", "B04", "B08"]
# SCL classes that are not usable land observation: no-data, saturated, cloud shadow,
# cloud medium/high probability, thin cirrus, snow/ice.
BAD_SCL = {0, 1, 3, 8, 9, 10, 11}
MAX_BAD_FRAC = 0.05


def _read_label_on_s2_grid(gdir: Path, info: dict, wc_root: Path, crs, transform, width, height) -> np.ndarray:
    raw = np.zeros((height, width), dtype=np.uint8)
    for wc in info["worldcover_tiles"]:
        wc_path = wc_root / f"ESA_WorldCover_10m_2020_v100_{wc}_Map.tif"
        with rasterio.open(wc_path) as src:
            with WarpedVRT(
                src, crs=crs, transform=transform, width=width, height=height,
                resampling=Resampling.nearest, src_nodata=0, dst_nodata=0,
            ) as vrt:
                part = vrt.read(1)
        # Tiles only cover their own 3x3 degree extent; combine non-nodata pixels.
        valid = part > 0
        raw[valid] = part[valid]
    return to_index(raw)


def _process_tile(tile: str, info: dict, s2_root: Path, wc_root: Path, out_patches: Path) -> list[dict]:
    gdir = s2_root / tile / info["granule"]
    with rasterio.open(gdir / "B02.tif") as ds:
        width, height, transform, crs = ds.width, ds.height, ds.transform, ds.crs

    label = _read_label_on_s2_grid(gdir, info, wc_root, crs, transform, width, height)
    with rasterio.open(gdir / "SCL.tif") as sds:
        scl = sds.read(1, out_shape=(height, width), resampling=Resampling.nearest)

    patches: list[dict] = []
    with ExitStack() as stack:
        band_ds = [stack.enter_context(rasterio.open(gdir / f"{b}.tif")) for b in BANDS]
        for r in range(0, height - TILE + 1, TILE):
            for c in range(0, width - TILE + 1, TILE):
                win = Window(c, r, TILE, TILE)
                img = np.stack([d.read(1, window=win) for d in band_ds], axis=0)  # [4,256,256] uint16
                lab = label[r:r + TILE, c:c + TILE]
                scl_w = scl[r:r + TILE, c:c + TILE]

                s2_valid = (img > 0).all(axis=0)
                bad = (~s2_valid) | np.isin(scl_w, list(BAD_SCL))
                if bad.mean() > MAX_BAD_FRAC or (lab == 255).mean() > MAX_BAD_FRAC:
                    continue

                fname = f"{tile}_{r:05d}_{c:05d}.npz"
                np.savez(out_patches / fname, image=img, label=lab)
                x, y = transform * (c + TILE / 2, r + TILE / 2)
                lon, lat = warp_transform(crs, "EPSG:4326", [x], [y])
                block = f"{int(math.floor(lon[0] / BLOCK_DEG))}_{int(math.floor(lat[0] / BLOCK_DEG))}"
                patches.append({
                    "file": fname, "tile": tile, "row": int(r), "col": int(c),
                    "block": block, "lon": round(float(lon[0]), 5), "lat": round(float(lat[0]), 5),
                })
    LOGGER.info("%s: %d patches from %s", tile, len(patches), info["granule"])
    return patches


def _assign_splits(patches: list[dict], fractions=(0.7, 0.15, 0.15), seed: int = 0) -> None:
    """Greedy spatial split: whole (tile, block) groups go to one split."""
    blocks: dict[str, list[int]] = {}
    for i, p in enumerate(patches):
        blocks.setdefault(p["block"], []).append(i)
    keys = sorted(blocks)
    random.Random(seed).shuffle(keys)

    names = ("train", "val", "test")
    n = len(patches)
    targets = {name: f * n for name, f in zip(names, fractions)}
    counts = {name: 0 for name in names}
    block_split: dict[str, str] = {}
    for k in keys:
        s = max(names, key=lambda name: (targets[name] - counts[name]) / max(targets[name], 1e-9))
        block_split[k] = s
        counts[s] += len(blocks[k])
    for p in patches:
        p["split"] = block_split[p["block"]]


def _histogram(labels: list[np.ndarray]) -> dict[str, int]:
    counts = np.zeros(12, dtype=np.int64)  # 0..10 classes + 255 ignore
    for lab in labels:
        counts[:11] += np.bincount(lab[lab < 11].ravel(), minlength=11)
        counts[11] += int((lab == 255).sum())
    return {**{str(i): int(counts[i]) for i in range(11)}, "ignore": int(counts[11])}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--s2-root", default="data/s2_l2a")
    ap.add_argument("--wc-root", default="data/worldcover")
    ap.add_argument("--out", default="data/stage2_worldcover")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s")
    s2_root, wc_root, out = Path(args.s2_root), Path(args.wc_root), Path(args.out)
    patches_dir = out / "patches"
    patches_dir.mkdir(parents=True, exist_ok=True)

    fetch = json.loads((s2_root / "fetch_manifest.json").read_text())
    patches: list[dict] = []
    for tile, info in fetch["tiles"].items():
        patches.extend(_process_tile(tile, info, s2_root, wc_root, patches_dir))
    if not patches:
        raise SystemExit("no patches produced")

    _assign_splits(patches, seed=args.seed)

    # class histograms per split
    labels_by_split: dict[str, list[np.ndarray]] = {}
    for p in patches:
        lab = np.load(patches_dir / p["file"])["label"]
        labels_by_split.setdefault(p["split"], []).append(lab)

    split_counts = {s: sum(1 for p in patches if p["split"] == s) for s in ("train", "val", "test")}
    manifest = {
        "dataset": "worldcover2020_s2l2a",
        "aoi_tiles": list(fetch["tiles"].keys()),
        "worldcover_tiles": fetch["worldcover_tiles"],
        "bands": ["B2", "B3", "B4", "B8"],
        "tile_size": TILE,
        "num_classes": 11,
        "index_to_name": {str(k): v for k, v in INDEX_TO_NAME.items()},
        "reflectance": {"offset": 0, "scale": 10000, "note": "2020 granules have processing baseline 02.xx (DN/10000)"},
        "granules": {t: {"granule": i["granule"], "cloud": i["cloud"], "bbox": i["bbox"]}
                     for t, i in fetch["tiles"].items()},
        "patch_counts": {"total": len(patches), **split_counts},
        "class_histogram": {
            "overall": _histogram([np.load(patches_dir / p["file"])["label"] for p in patches]),
            **{s: _histogram(labels_by_split.get(s, [])) for s in ("train", "val", "test")},
        },
        "patches": patches,
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
    LOGGER.info("wrote %s (total=%d, %s)", out / "manifest.json", len(patches), split_counts)


if __name__ == "__main__":
    main()
