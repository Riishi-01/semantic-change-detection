#!/usr/bin/env python
"""Fetch 512x512 Sentinel-2 L2A windows for the AOI validation set (anonymous COG reads).

For each AOI in ``configs/aoi_validation.json`` it reads the 10 m bands B02/B03/B04/B08
and the 20 m SCL window for the early and late granule and writes, under
``data/real_world_aoi/<aoi>/``:

    T1.tif, T2.tif         4-band uint16, contract order [B2, B3, B4, B8], nodata 0
    SCL1.tif, SCL2.tif     1-band uint8 at 20 m (exactly half the window)
    T1_rgb.png, T2_rgb.png percentile-stretched RGB previews
    fetch_manifest.json    tile/window/dates/baseline/SCL statistics
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests
from PIL import Image
from rasterio.windows import Window

from scd.data.aoi import rgb_preview, scl_bad_mask, tile_prefix

S3 = "https://sentinel-cogs.s3.us-west-2.amazonaws.com"
BAND_FILES = ["B02", "B03", "B04", "B08"]  # contract order [B2, B3, B4, B8]


def _read(url: str, window: Window):
    with rasterio.open(url) as ds:
        arr = ds.read(1, window=window)
        return arr, ds.window_transform(window), ds.crs


def _write_tif(path: Path, arrays: np.ndarray, crs, transform, dtype: str) -> None:
    count, height, width = arrays.shape
    profile = dict(driver="GTiff", height=height, width=width, count=count, dtype=dtype,
                   crs=crs, transform=transform, nodata=0, compress="deflate")
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(arrays)


def fetch_date(tile: str, granule: str, date: str, row: int, col: int, size: int,
               out_dir: Path, tag: str) -> dict:
    year, month = int(date[:4]), int(date[5:7])
    base = f"{S3}/sentinel-s2-l2a-cogs/{tile_prefix(tile)}/{year}/{month}/{granule}"
    win = Window(col, row, size, size)
    scl_win = Window(col // 2, row // 2, size // 2, size // 2)

    with ThreadPoolExecutor(max_workers=5) as ex:
        band_futs = [ex.submit(_read, f"{base}/{b}.tif", win) for b in BAND_FILES]
        scl_fut = ex.submit(_read, f"{base}/SCL.tif", scl_win)
        bands = [f.result() for f in band_futs]
        scl, scl_transform, scl_crs = scl_fut.result()

    img = np.stack([b[0] for b in bands], axis=0).astype(np.uint16)  # [4, size, size]
    _write_tif(out_dir / f"T{tag}.tif", img, bands[0][2], bands[0][1], "uint16")
    _write_tif(out_dir / f"SCL{tag}.tif", scl[None].astype(np.uint8), scl_crs, scl_transform, "uint8")
    Image.fromarray(rgb_preview(img)).save(out_dir / f"T{tag}_rgb.png")

    try:
        meta = requests.get(f"{base}/{granule}.json", timeout=60).json().get("properties", {})
    except Exception:
        meta = {}
    return {
        "granule": granule,
        "date": date,
        "processing_baseline": meta.get("s2:processing_baseline"),
        "boa_offset_applied": meta.get("earthsearch:boa_offset_applied"),
        "scene_cloud": meta.get("eo:cloud_cover"),
        "scl_bad_frac": float(scl_bad_mask(scl).mean()),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/aoi_validation.json")
    ap.add_argument("--out", default="data/real_world_aoi")
    ap.add_argument("--names", nargs="*", default=None, help="subset of AOI names to fetch")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    size = int(cfg.get("size", 512))
    out_root = Path(args.out)

    for aoi in cfg["aois"]:
        if args.names and aoi["name"] not in args.names:
            continue
        row, col = int(aoi["row"]), int(aoi["col"])
        if row % 2 or col % 2 or size % 2:
            raise ValueError(f"{aoi['name']}: row/col/size must be even for the 2x SCL alignment")
        out_dir = out_root / aoi["name"]
        out_dir.mkdir(parents=True, exist_ok=True)

        early = fetch_date(aoi["tile"], aoi["early"]["granule"], aoi["early"]["date"],
                           row, col, size, out_dir, "1")
        late = fetch_date(aoi["tile"], aoi["late"]["granule"], aoi["late"]["date"],
                          row, col, size, out_dir, "2")
        with rasterio.open(out_dir / "T1.tif") as ds:
            crs = str(ds.crs)
        manifest = {
            "name": aoi["name"], "region": aoi.get("region"), "tile": aoi["tile"],
            "row": row, "col": col, "size": size, "crs": crs,
            "early": early, "late": late,
        }
        (out_dir / "fetch_manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"[aoi] {aoi['name']}: {early['date']} -> {late['date']} | "
              f"scl_bad e={early['scl_bad_frac']:.3f} l={late['scl_bad_frac']:.3f} | "
              f"baseline {early['processing_baseline']}->{late['processing_baseline']} | "
              f"offset_applied {early['boa_offset_applied']}->{late['boa_offset_applied']}", flush=True)


if __name__ == "__main__":
    main()
