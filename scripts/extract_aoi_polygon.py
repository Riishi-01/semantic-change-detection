#!/usr/bin/env python
"""Extract a lake/region polygon from an AOI window for polygon-only ML inference.

Takes an already-fetched AOI directory (T1/T2 4-band uint16, SCL1/SCL2 20 m) and a
lon/lat polygon (GeoJSON Polygon/MultiPolygon or the OSM API ``full.json`` elements),
rasterises the polygon on the AOI 10 m grid, and writes a square crop under
``<out-dir>/lake_polygon/`` (same file layout as ``fetch_aoi_pair.py``) in which every
pixel outside the polygon is set to nodata (0 in T1/T2, 0 in SCL). Running
``run_inference.py`` on that directory therefore evaluates only the polygon pixels.

The crop is centred on the polygon bounding box, has an even top-left offset (so the
20 m SCL window aligns 2x), and defaults to 256x256 (the model window size).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.features import rasterize
from rasterio.transform import from_origin
from rasterio.warp import transform as transform_xy
from rasterio.windows import Window


def load_polygon_lonlat(path: Path) -> list[list[tuple[float, float]]]:
    """Return a list of closed lon/lat rings from GeoJSON or an OSM full.json export."""
    data = json.loads(path.read_text())
    if data.get("type") == "FeatureCollection":
        geoms = [f["geometry"] for f in data["features"]]
    elif data.get("type") == "Feature":
        geoms = [data["geometry"]]
    elif "type" in data and data["type"] in ("Polygon", "MultiPolygon"):
        geoms = [data]
    elif "elements" in data:  # OSM API /full.json
        nodes = {e["id"]: (e["lon"], e["lat"]) for e in data["elements"] if e["type"] == "node"}
        rings = []
        for e in data["elements"]:
            if e["type"] == "way":
                ring = [nodes[n] for n in e["nodes"]]
                rings.append(ring if ring[0] == ring[-1] else ring + [ring[0]])
        return rings
    else:
        raise ValueError(f"unsupported polygon file: {path}")
    rings = []
    for geom in geoms:
        if geom["type"] == "Polygon":
            coords = geom["coordinates"]
        elif geom["type"] == "MultiPolygon":
            coords = [poly[0] for poly in geom["coordinates"]]
        else:
            raise ValueError(f"unsupported geometry type {geom['type']}")
        for ring in coords:
            ring = [(float(p[0]), float(p[1])) for p in ring]
            rings.append(ring if ring[0] == ring[-1] else ring + [ring[0]])
    return rings


def _write(path: Path, arr: np.ndarray, crs, transform, dtype: str) -> None:
    count, h, w = arr.shape
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=count,
                       dtype=dtype, crs=crs, transform=transform, nodata=0,
                       compress="deflate") as dst:
        dst.write(arr)


def extract(aoi_dir: Path, polygon_path: Path, out_dir: Path, crop_size: int = 256,
            name: str | None = None) -> dict:
    if crop_size % 16 or crop_size < 256:
        raise ValueError("crop_size must be a multiple of 16 and >= 256")
    with rasterio.open(aoi_dir / "T1.tif") as ds:
        transform, crs, shape = ds.transform, ds.crs, ds.shape
        t1 = ds.read()
    with rasterio.open(aoi_dir / "T2.tif") as ds:
        t2 = ds.read()
    with rasterio.open(aoi_dir / "SCL1.tif") as ds:
        scl1, scl_tf, scl_crs = ds.read(1), ds.transform, ds.crs
    with rasterio.open(aoi_dir / "SCL2.tif") as ds:
        scl2 = ds.read(1)
    if shape != (1024, 1024) and shape[0] < crop_size:
        raise ValueError(f"AOI shape {shape} smaller than crop_size {crop_size}")

    rings = load_polygon_lonlat(polygon_path)
    geoms = []
    for ring in rings:
        xs, ys = transform_xy("EPSG:4326", crs, [p[0] for p in ring], [p[1] for p in ring])
        geoms.append(({"type": "Polygon", "coordinates": [list(zip(xs, ys))]}, 1))
    mask = rasterize(geoms, out_shape=shape, transform=transform, fill=0,
                     dtype="uint8").astype(bool)
    if not mask.any():
        raise ValueError("polygon does not intersect the AOI")
    rows, cols = np.where(mask)
    r_lo, r_hi, c_lo, c_hi = rows.min(), rows.max(), cols.min(), cols.max()
    if (r_hi - r_lo + 1) > crop_size or (c_hi - c_lo + 1) > crop_size:
        raise ValueError(f"polygon bbox {r_hi - r_lo + 1}x{c_hi - c_lo + 1} exceeds crop {crop_size}")
    r0 = int(round((r_lo + r_hi) / 2 - crop_size / 2))
    c0 = int(round((c_lo + c_hi) / 2 - crop_size / 2))
    r0 = max(0, min(shape[0] - crop_size, r0))
    c0 = max(0, min(shape[1] - crop_size, c0))
    r0 -= r0 % 2
    c0 -= c0 % 2

    crop_mask = mask[r0:r0 + crop_size, c0:c0 + crop_size]
    ct1 = t1[:, r0:r0 + crop_size, c0:c0 + crop_size].copy()
    ct2 = t2[:, r0:r0 + crop_size, c0:c0 + crop_size].copy()
    ct1[:, ~crop_mask] = 0
    ct2[:, ~crop_mask] = 0
    hs = crop_size // 2
    cscl1 = scl1[r0 // 2:r0 // 2 + hs, c0 // 2:c0 // 2 + hs].copy()
    cscl2 = scl2[r0 // 2:r0 // 2 + hs, c0 // 2:c0 // 2 + hs].copy()
    mask20 = crop_mask.reshape(hs, 2, hs, 2).any(axis=(1, 3))
    cscl1[~mask20] = 0
    cscl2[~mask20] = 0

    out_dir.mkdir(parents=True, exist_ok=True)
    crop_tf = from_origin(transform.c + c0 * transform.a, transform.f + r0 * transform.e,
                          transform.a, -transform.e)
    _write(out_dir / "T1.tif", ct1, crs, crop_tf, "uint16")
    _write(out_dir / "T2.tif", ct2, crs, crop_tf, "uint16")
    _write(out_dir / "SCL1.tif", cscl1[None], scl_crs, scl_tf, "uint8")
    _write(out_dir / "SCL2.tif", cscl2[None], scl_crs, scl_tf, "uint8")
    _write(out_dir / "polygon_mask.tif", crop_mask.astype(np.uint8)[None], crs, crop_tf, "uint8")

    parent = json.loads((aoi_dir / "fetch_manifest.json").read_text())
    px = int(crop_mask.sum())
    manifest = {
        "name": name or f"{parent.get('name', aoi_dir.name)}_polygon",
        "region": parent.get("region"), "tile": parent.get("tile"),
        "row": int(parent.get("row", 0)) + r0, "col": int(parent.get("col", 0)) + c0,
        "size": crop_size, "crs": str(crs),
        "early": parent.get("early"), "late": parent.get("late"),
        "parent_aoi": parent.get("name", aoi_dir.name),
        "crop_offset_in_parent": {"row": r0, "col": c0},
        "polygon_file": str(polygon_path), "polygon_pixels": px,
        "polygon_area_ha": round(px * 100.0 / 10000.0, 4),
    }
    (out_dir / "fetch_manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--aoi-dir", required=True)
    ap.add_argument("--polygon-file", required=True,
                    help="GeoJSON polygon or OSM full.json containing the way geometry")
    ap.add_argument("--out-dir", default=None,
                    help="default: <aoi-dir>/lake_polygon")
    ap.add_argument("--crop-size", type=int, default=256)
    ap.add_argument("--name", default=None)
    args = ap.parse_args()
    aoi_dir = Path(args.aoi_dir)
    out_dir = Path(args.out_dir) if args.out_dir else aoi_dir / "lake_polygon"
    m = extract(aoi_dir, Path(args.polygon_file), out_dir, args.crop_size, args.name)
    print(json.dumps(m, indent=2))


if __name__ == "__main__":
    main()
