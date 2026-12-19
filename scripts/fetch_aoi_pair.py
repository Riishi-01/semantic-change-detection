#!/usr/bin/env python
"""Fetch Sentinel-2 L2A windows for the AOI validation set (anonymous COG reads).

For each AOI in ``configs/aoi_validation.json`` it reads the 10 m bands B02/B03/B04/B08
and the 20 m SCL window for the early and late granule and writes, under
``data/real_world_aoi/<aoi>/``:

    T1.tif, T2.tif         4-band uint16, contract order [B2, B3, B4, B8], nodata 0
    SCL1.tif, SCL2.tif     1-band uint8 at 20 m (exactly half the window)
    T1_rgb.png, T2_rgb.png percentile-stretched RGB previews
    fetch_manifest.json    tile/window/dates/baseline/SCL statistics

The window size is per-AOI (``aoi["size"]``, falling back to the config-level
``size``, default 512), in 10 m pixels, and must be even so the 20 m SCL window
aligns exactly (``size // 2``).

``--check`` is a read-only pre-download gate: it resolves the exact even window
from the granule's COG transform for a lon/lat target, reads only the SCL window
and reports ``scl_bad_frac`` plus granule metadata. Nothing is written; the exit
status is 0 only if both dates are in bounds, resolve to the same window and pass
the ``--max-bad-frac`` SCL gate.
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import requests
from PIL import Image
from rasterio.windows import Window

from scd.data.aoi import rgb_preview, scl_bad_mask, tile_prefix, window_from_lonlat

S3 = "https://sentinel-cogs.s3.us-west-2.amazonaws.com"
BAND_FILES = ["B02", "B03", "B04", "B08"]  # contract order [B2, B3, B4, B8]


def _granule_base(tile: str, granule: str, date: str) -> str:
    year, month = int(date[:4]), int(date[5:7])
    return f"{S3}/sentinel-s2-l2a-cogs/{tile_prefix(tile)}/{year}/{month}/{granule}"


def _granule_meta(base: str) -> dict:
    granule = base.rsplit("/", 1)[-1]
    try:
        meta = requests.get(f"{base}/{granule}.json", timeout=60).json().get("properties", {})
    except Exception:
        meta = {}
    return {
        "processing_baseline": meta.get("s2:processing_baseline"),
        "boa_offset_applied": meta.get("earthsearch:boa_offset_applied"),
        "scene_cloud": meta.get("eo:cloud_cover"),
    }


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


def resolve_window(tile: str, granule: str, date: str, lon: float, lat: float, size: int) -> dict:
    """Resolve the target window from the granule's own 10 m COG transform."""
    base = _granule_base(tile, granule, date)
    with rasterio.open(f"{base}/B02.tif") as ds:
        return window_from_lonlat(ds.transform, ds.crs, lon, lat, size, ds.width, ds.height)


def screen_date(tile: str, granule: str, date: str, row: int, col: int, size: int) -> dict:
    """Read only the SCL window and metadata for a candidate granule (no writes)."""
    base = _granule_base(tile, granule, date)
    with rasterio.open(f"{base}/SCL.tif") as ds:
        scl_win = Window(col // 2, row // 2, size // 2, size // 2)
        if not (0 <= col // 2 and 0 <= row // 2
                and col // 2 + size // 2 <= ds.width and row // 2 + size // 2 <= ds.height):
            raise ValueError(f"{granule}: window col={col} row={row} size={size} outside SCL "
                             f"{ds.height}x{ds.width}")
        scl = ds.read(1, window=scl_win)
    bad = scl_bad_mask(scl)
    return {
        "granule": granule, "date": date, "row": row, "col": col, "size": size,
        **_granule_meta(base),
        "scl_bad_frac": float(bad.mean()),
        "scl_bad_pixels": int(bad.sum()),
        "scl_pixels": int(scl.size),
    }


def check_candidate(tile: str, lon: float, lat: float, size: int,
                    early: dict, late: dict, max_bad_frac: float) -> dict:
    """Dry-run one lon/lat candidate: resolve both windows and SCL-screen both dates."""
    result = {"tile": tile, "lon": lon, "lat": lat, "size": size, "dates": {}}
    for tag, spec in (("early", early), ("late", late)):
        win = resolve_window(tile, spec["granule"], spec["date"], lon, lat, size)
        item = {**win, "granule": spec["granule"], "date": spec["date"]}
        if win["in_bounds"]:
            item.update(screen_date(tile, spec["granule"], spec["date"],
                                    win["row"], win["col"], size))
        result["dates"][tag] = item
    e, l = result["dates"]["early"], result["dates"]["late"]
    result["same_window"] = (e["row"], e["col"]) == (l["row"], l["col"])
    result["in_bounds"] = bool(e["in_bounds"] and l["in_bounds"])
    result["scl_ok"] = bool(
        result["in_bounds"]
        and e.get("scl_bad_frac", 1.0) <= max_bad_frac
        and l.get("scl_bad_frac", 1.0) <= max_bad_frac
    )
    result["pass"] = bool(result["same_window"] and result["scl_ok"])
    return result


def fetch_date(tile: str, granule: str, date: str, row: int, col: int, size: int,
               out_dir: Path, tag: str) -> dict:
    base = _granule_base(tile, granule, date)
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

    return {
        "granule": granule,
        "date": date,
        **_granule_meta(base),
        "scl_bad_frac": float(scl_bad_mask(scl).mean()),
    }


def _aoi_size(aoi: dict, cfg: dict) -> int:
    return int(aoi.get("size", cfg.get("size", 512)))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/aoi_validation.json")
    ap.add_argument("--out", default="data/real_world_aoi")
    ap.add_argument("--names", nargs="*", default=None,
                    help="subset of AOI names to fetch (or check, with --check)")
    ap.add_argument("--check", action="store_true",
                    help="read-only pre-download SCL gate; writes nothing")
    ap.add_argument("--tile", default="44QKE")
    ap.add_argument("--lon", type=float, default=None)
    ap.add_argument("--lat", type=float, default=None)
    ap.add_argument("--size", type=int, default=None)
    ap.add_argument("--early-date", default=None)
    ap.add_argument("--early-granule", default=None)
    ap.add_argument("--late-date", default=None)
    ap.add_argument("--late-granule", default=None)
    ap.add_argument("--max-bad-frac", type=float, default=0.005)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())

    if args.check:
        results = []
        if args.lon is not None or args.lat is not None:
            if args.lon is None or args.lat is None or not all(
                    [args.early_granule, args.early_date, args.late_granule, args.late_date]):
                ap.error("--check with --lon/--lat requires --early-granule/--early-date/"
                         "--late-granule/--late-date")
            size = int(args.size or cfg.get("size", 512))
            if size % 2:
                ap.error("--size must be even for the 2x SCL alignment")
            results.append(check_candidate(
                args.tile, args.lon, args.lat, size,
                {"granule": args.early_granule, "date": args.early_date},
                {"granule": args.late_granule, "date": args.late_date},
                args.max_bad_frac,
            ))
        else:
            if not args.names:
                ap.error("--check needs either --lon/--lat or --names")
            for aoi in cfg["aois"]:
                if aoi["name"] not in args.names:
                    continue
                size = _aoi_size(aoi, cfg)
                early = screen_date(aoi["tile"], aoi["early"]["granule"], aoi["early"]["date"],
                                    int(aoi["row"]), int(aoi["col"]), size)
                late = screen_date(aoi["tile"], aoi["late"]["granule"], aoi["late"]["date"],
                                   int(aoi["row"]), int(aoi["col"]), size)
                ok = (early["scl_bad_frac"] <= args.max_bad_frac
                      and late["scl_bad_frac"] <= args.max_bad_frac)
                results.append({"name": aoi["name"], "tile": aoi["tile"],
                                "row": int(aoi["row"]), "col": int(aoi["col"]), "size": size,
                                "dates": {"early": early, "late": late}, "pass": bool(ok)})
        print(json.dumps(results[0] if len(results) == 1 else results, indent=2))
        sys.exit(0 if results and all(r["pass"] for r in results) else 1)

    out_root = Path(args.out)
    for aoi in cfg["aois"]:
        if args.names and aoi["name"] not in args.names:
            continue
        size = _aoi_size(aoi, cfg)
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
            **{k: aoi[k] for k in ("lon", "lat") if k in aoi},
            "early": early, "late": late,
        }
        (out_dir / "fetch_manifest.json").write_text(json.dumps(manifest, indent=2))
        print(f"[aoi] {aoi['name']} ({size}x{size}): {early['date']} -> {late['date']} | "
              f"scl_bad e={early['scl_bad_frac']:.3f} l={late['scl_bad_frac']:.3f} | "
              f"baseline {early['processing_baseline']}->{late['processing_baseline']} | "
              f"offset_applied {early['boa_offset_applied']}->{late['boa_offset_applied']}", flush=True)


if __name__ == "__main__":
    main()
