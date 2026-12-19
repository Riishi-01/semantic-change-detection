"""Prepare the static Satamrai imagery assets consumed by the web demo.

Reads the existing local AOI outputs (ignored by git) and writes lightweight,
tracked assets under web/public/data/satamrai/. Run from anywhere:

    python web/scripts/prepare_imagery.py
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from PIL import Image
import rasterio
from rasterio.warp import transform as warp_transform

ROOT = Path(__file__).resolve().parents[2]
AOI_DIR = ROOT / "data" / "real_world_aoi" / "out_hyderabad"
OUT_DIR = ROOT / "web" / "public" / "data" / "satamrai"

# Output code -> name / colour (matches src/scd/inference.py CLASS_COLOURS and the README legend).
CLASS_LEGEND = [
    (1, "tree_cover", (0, 100, 0)),
    (2, "shrubland", (160, 120, 60)),
    (3, "grassland", (170, 220, 80)),
    (4, "cropland", (240, 200, 60)),
    (5, "built_up", (220, 40, 40)),
    (6, "bare_sparse", (200, 170, 140)),
    (7, "snow_ice", (170, 220, 255)),
    (8, "water", (0, 90, 255)),
    (9, "herbaceous_wetland", (0, 180, 200)),
    (10, "mangroves", (140, 80, 200)),
    (11, "moss_lichen", (110, 160, 110)),
]

STATE_LEGEND = [
    (0, "unchanged", (230, 230, 230)),
    (12, "ambiguous", (255, 0, 255)),
    (255, "nodata", (0, 0, 0)),
]


def hex_color(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    # 1. Satellite RGB previews -> WebP
    for src_name, dst_name in (("T1_rgb.png", "before.webp"), ("T2_rgb.png", "after.webp")):
        img = Image.open(AOI_DIR / src_name).convert("RGB")
        img.save(OUT_DIR / dst_name, format="WEBP", quality=82, method=6)

    # 2. Predicted semantic-change overlay (RGBA, unchanged/nodata transparent)
    with rasterio.open(AOI_DIR / "state.tif") as ds:
        state = ds.read(1)
        height, width = state.shape
        transform = ds.transform
        crs = ds.crs
        bounds = ds.bounds

    overlay = np.zeros((height, width, 4), dtype=np.uint8)
    for code, _, colour in CLASS_LEGEND:
        overlay[state == code] = (*colour, 255)
    overlay[state == 12] = (255, 0, 255, 255)
    # Nodata is shown as a dark transparent veil only where present.
    overlay[state == 255] = (30, 30, 30, 200)
    Image.fromarray(overlay, mode="RGBA").save(
        OUT_DIR / "overlay.webp", format="WEBP", quality=88, method=6
    )

    # 3. Compact binary rasters for instant hover lookups
    with rasterio.open(AOI_DIR / "stage2_t1_class.tif") as ds:
        from_class = ds.read(1)
    with rasterio.open(AOI_DIR / "stage2_t2_class.tif") as ds:
        to_class = ds.read(1)
    (OUT_DIR / "state.bin").write_bytes(np.ascontiguousarray(state, dtype=np.uint8).tobytes())
    (OUT_DIR / "from.bin").write_bytes(np.ascontiguousarray(from_class, dtype=np.uint8).tobytes())
    (OUT_DIR / "to.bin").write_bytes(np.ascontiguousarray(to_class, dtype=np.uint8).tobytes())

    # 4. Metadata: UTM bounds + centre lat/lon + dates + legend
    cx = (bounds.left + bounds.right) / 2
    cy = (bounds.bottom + bounds.top) / 2
    lons, lats = warp_transform(crs, "EPSG:4326", [cx], [cy])
    manifest = json.loads((AOI_DIR / "fetch_manifest.json").read_text())

    legend = [
        {
            "code": code,
            "name": name,
            "color": hex_color(colour),
            "kind": "state",
        }
        for code, name, colour in STATE_LEGEND
    ] + [
        {
            "code": code,
            "name": name,
            "color": hex_color(colour),
            "kind": "class",
        }
        for code, name, colour in CLASS_LEGEND
    ]

    meta = {
        "name": "Satamrai, Shamshabad, Hyderabad",
        "shortName": "Satamrai",
        "aoi": "out_hyderabad",
        "tile": manifest.get("tile", "44QKE"),
        "width": int(width),
        "height": int(height),
        "crs": str(crs),
        "utmZone": 44,
        "northern": True,
        "pixelSizeM": abs(float(transform.a)),
        "bounds": {
            "left": float(bounds.left),
            "bottom": float(bounds.bottom),
            "right": float(bounds.right),
            "top": float(bounds.top),
        },
        "center": {"lat": round(float(lats[0]), 6), "lon": round(float(lons[0]), 6)},
        "dates": {
            "before": manifest["early"]["date"],
            "after": manifest["late"]["date"],
        },
        "legend": legend,
    }
    (OUT_DIR / "meta.json").write_text(json.dumps(meta, indent=2) + "\n")

    print(f"Wrote imagery assets to {OUT_DIR.relative_to(ROOT)}")
    for path in sorted(OUT_DIR.iterdir()):
        print(f"  {path.name:14s} {path.stat().st_size / 1024:7.1f} KB")


if __name__ == "__main__":
    main()
