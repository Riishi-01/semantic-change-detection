"""Prepare the static AOI imagery assets consumed by the web demo.

Reads the existing local AOI outputs (ignored by git) and writes lightweight,
tracked assets under web/public/data/aois/ plus web/public/data/aois.json.
Run from anywhere:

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
AOI_ROOT = ROOT / "data" / "real_world_aoi"
OUT_ROOT = ROOT / "web" / "public" / "data"
OUT_AOI_ROOT = OUT_ROOT / "aois"
WEB_SIZE = 512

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

CLASS_NAMES = {code: name for code, name, _ in CLASS_LEGEND}

# Ordered list of AOIs shown in the web viewer. Tukkuguda–Raviryal is the default.
AOIS = [
    {
        "id": "tukkuguda",
        "aoi": "in_tukkuguda_raviryal",
        "name": "Tukkuguda–Raviryal, Hyderabad",
        "shortName": "Tukkuguda–Raviryal",
        "group": "hyderabad",
        "groupLabel": "Hyderabad, India",
    },
    {
        "id": "satamrai",
        "aoi": "out_hyderabad",
        "name": "Satamrai, Shamshabad, Hyderabad",
        "shortName": "Satamrai",
        "group": "hyderabad",
        "groupLabel": "Hyderabad, India",
    },
    {
        "id": "kokapet",
        "aoi": "in_kokapet_neopolis",
        "name": "Kokapet–Neopolis, Hyderabad",
        "shortName": "Kokapet–Neopolis",
        "group": "hyderabad",
        "groupLabel": "Hyderabad, India",
    },
    {
        "id": "sunnam",
        "aoi": "in_sunnam_cheruvu",
        "name": "Sunnam Cheruvu, Hyderabad",
        "shortName": "Sunnam Cheruvu",
        "group": "hyderabad",
        "groupLabel": "Hyderabad, India",
        "note": (
            "The Dec-2026 lake surface is green/turbid and is classified as "
            "bare_sparse rather than water — a known limitation."
        ),
    },
    {
        "id": "uppal",
        "aoi": "in_uppal_nalla_cheruvu",
        "name": "Uppal Nalla Cheruvu, Hyderabad",
        "shortName": "Uppal Nalla Cheruvu",
        "group": "hyderabad",
        "groupLabel": "Hyderabad, India",
        "note": (
            "The water-level increase is only partly flagged as change; lake-polygon "
            "validation shows spectral water rising from 6.1% to 68.7%."
        ),
    },
    {
        "id": "amsterdam",
        "aoi": "out_amsterdam",
        "name": "Amsterdam, Netherlands",
        "shortName": "Amsterdam",
        "group": "out_of_domain",
        "groupLabel": "Out-of-domain · Europe",
    },
    {
        "id": "bordeaux",
        "aoi": "out_bordeaux",
        "name": "Bordeaux, France",
        "shortName": "Bordeaux",
        "group": "out_of_domain",
        "groupLabel": "Out-of-domain · Europe",
    },
    {
        "id": "grenoble",
        "aoi": "out_grenoble",
        "name": "Grenoble, France",
        "shortName": "Grenoble",
        "group": "out_of_domain",
        "groupLabel": "Out-of-domain · Europe",
    },
    {
        "id": "orleans",
        "aoi": "out_orleans",
        "name": "Orléans, France",
        "shortName": "Orléans",
        "group": "out_of_domain",
        "groupLabel": "Out-of-domain · Europe",
    },
    {
        "id": "32ulu",
        "aoi": "in_32ULU",
        "name": "32ULU · Vosges, France",
        "shortName": "32ULU",
        "group": "in_domain",
        "groupLabel": "In-domain · WorldCover tile",
        "note": (
            "WorldCover tile near the training area; most flagged change is "
            "grassland/cropland same-season shifts and should be checked visually."
        ),
    },
    {
        "id": "32ulv",
        "aoi": "in_32ULV",
        "name": "32ULV · Moselle border, France",
        "shortName": "32ULV",
        "group": "in_domain",
        "groupLabel": "In-domain · WorldCover tile",
    },
]


def hex_color(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def resampling(name: str) -> int:
    module = getattr(Image, "Resampling", Image)
    return getattr(module, name)


def resize_nearest(array: np.ndarray, size: int) -> np.ndarray:
    img = Image.fromarray(np.ascontiguousarray(array, dtype=np.uint8))
    return np.asarray(img.resize((size, size), resampling("NEAREST")), dtype=np.uint8)


def resized_rgb(path: Path, size: int) -> Image.Image:
    img = Image.open(path).convert("RGB")
    if img.size != (size, size):
        img = img.resize((size, size), resampling("LANCZOS"))
    return img


def build_legend() -> list[dict]:
    return [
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


def prepare_aoi(spec: dict) -> dict:
    aoi_dir = AOI_ROOT / spec["aoi"]
    out_dir = OUT_AOI_ROOT / spec["id"]
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Satellite RGB previews -> 512px WebP
    resized_rgb(aoi_dir / "T1_rgb.png", WEB_SIZE).save(
        out_dir / "before.webp", format="WEBP", quality=80, method=6
    )
    resized_rgb(aoi_dir / "T2_rgb.png", WEB_SIZE).save(
        out_dir / "after.webp", format="WEBP", quality=80, method=6
    )

    # 2. Rasters, normalized to 512x512 (nearest-neighbour keeps every code exact)
    with rasterio.open(aoi_dir / "state.tif") as ds:
        state_src = ds.read(1)
        src_height, src_width = state_src.shape
        transform = ds.transform
        crs = ds.crs
        bounds = ds.bounds

    with rasterio.open(aoi_dir / "stage2_t1_class.tif") as ds:
        from_src = ds.read(1)
    with rasterio.open(aoi_dir / "stage2_t2_class.tif") as ds:
        to_src = ds.read(1)

    if state_src.shape == (WEB_SIZE, WEB_SIZE):
        state = np.ascontiguousarray(state_src, dtype=np.uint8)
        from_class = np.ascontiguousarray(from_src, dtype=np.uint8)
        to_class = np.ascontiguousarray(to_src, dtype=np.uint8)
    else:
        state = resize_nearest(state_src, WEB_SIZE)
        from_class = resize_nearest(from_src, WEB_SIZE)
        to_class = resize_nearest(to_src, WEB_SIZE)

    # 3. Predicted semantic-change overlay (RGBA, unchanged transparent)
    overlay = np.zeros((WEB_SIZE, WEB_SIZE, 4), dtype=np.uint8)
    for code, _, colour in CLASS_LEGEND:
        overlay[state == code] = (*colour, 255)
    overlay[state == 12] = (255, 0, 255, 255)
    # Nodata is shown as a dark transparent veil only where present.
    overlay[state == 255] = (30, 30, 30, 200)
    Image.fromarray(overlay, mode="RGBA").save(
        out_dir / "overlay.webp", format="WEBP", quality=88, method=6
    )

    # 4. Compact binary rasters for instant hover lookups
    (out_dir / "state.bin").write_bytes(state.tobytes())
    (out_dir / "from.bin").write_bytes(from_class.tobytes())
    (out_dir / "to.bin").write_bytes(to_class.tobytes())

    # 5. Metadata: UTM bounds + centre lat/lon + dates + summary stats
    cx = (bounds.left + bounds.right) / 2
    cy = (bounds.bottom + bounds.top) / 2
    lons, lats = warp_transform(crs, "EPSG:4326", [cx], [cy])
    manifest = json.loads((aoi_dir / "fetch_manifest.json").read_text())
    summary = json.loads((aoi_dir / "summary.json").read_text())

    epsg = crs.to_epsg()
    utm_zone = epsg % 100
    northern = epsg < 32700

    class_frac = summary.get("class_frac_of_changed", {})
    top_classes = [
        {
            "code": code,
            "name": CLASS_NAMES.get(code, str(code)),
            "pct": round(float(frac) * 100, 2),
        }
        for code, frac in sorted(
            ((int(k), float(v)) for k, v in class_frac.items() if float(v) > 0),
            key=lambda pair: pair[1],
            reverse=True,
        )[:3]
    ]

    transitions = summary.get("transitions", {})
    classes = transitions.get("classes", [])
    matrix = transitions.get("counts", [])
    pairs = []
    for i, row in enumerate(matrix):
        for j, count in enumerate(row):
            if int(count) > 0 and i < len(classes) and j < len(classes):
                pairs.append(
                    {
                        "from": classes[i],
                        "to": classes[j],
                        "count": int(count),
                    }
                )
    pairs.sort(key=lambda item: item["count"], reverse=True)
    top_transitions = pairs[:3]

    areas = summary.get("areas_ha", {})
    counts = summary.get("counts", {})
    total_ha = float(areas.get("valid", 0.0))

    # Full-window Stage-2 class areas on T1 (before) and T2 (after), ranked by
    # absolute net change. Unchanged is a state code (0), not a land-cover class.
    landcover = summary.get("landcover_stats", {})
    before_stats = landcover.get("from", {})
    after_stats = landcover.get("to", {})
    class_areas = []
    for code, name, colour in CLASS_LEGEND:
        before_ha = float(before_stats.get(name, {}).get("area_ha", 0.0))
        after_ha = float(after_stats.get(name, {}).get("area_ha", 0.0))
        change_ha = after_ha - before_ha
        denom = total_ha if total_ha > 0 else 1.0
        class_areas.append(
            {
                "code": code,
                "name": name,
                "color": hex_color(colour),
                "beforeHa": round(before_ha, 2),
                "afterHa": round(after_ha, 2),
                "changeHa": round(change_ha, 2) + 0.0,
                "beforePct": round(before_ha / denom * 100, 2),
                "afterPct": round(after_ha / denom * 100, 2),
                "changePct": round(change_ha / denom * 100, 2) + 0.0,
            }
        )
    class_areas.sort(key=lambda row: abs(row["changeHa"]), reverse=True)
    class_table = [row for row in class_areas if abs(row["changeHa"]) > 0]

    stats = {
        "changedPct": round(float(summary.get("changed_frac", 0.0)) * 100, 2),
        "confidentPct": round(
            float(summary.get("confident_change_frac_of_valid", 0.0)) * 100, 2
        ),
        "confidentHa": round(float(areas.get("confident_changed", 0.0)), 1),
        "ambiguousHa": round(float(areas.get("ambiguous", 0.0)), 1),
        "ambiguousPctOfChanged": round(
            float(summary.get("ambiguous_frac_of_changed", 0.0)) * 100, 2
        ),
        "totalHa": round(total_ha, 1),
        "changedPixels": int(counts.get("confident_changed", 0)),
        "ambiguousPixels": int(counts.get("ambiguous", 0)),
        "topClasses": top_classes,
        "topTransitions": top_transitions,
        "classAreas": class_areas,
        "classTable": class_table,
    }

    meta = {
        "id": spec["id"],
        "aoi": spec["aoi"],
        "name": spec["name"],
        "shortName": spec["shortName"],
        "group": spec["group"],
        "groupLabel": spec["groupLabel"],
        "tile": manifest.get("tile", ""),
        "width": WEB_SIZE,
        "height": WEB_SIZE,
        "sourceWidth": int(src_width),
        "sourceHeight": int(src_height),
        "crs": str(crs),
        "utmZone": utm_zone,
        "northern": northern,
        "pixelSizeM": abs(float(transform.a)),
        "bounds": {
            "left": float(bounds.left),
            "bottom": float(bounds.bottom),
            "right": float(bounds.right),
            "top": float(bounds.top),
        },
        "center": {
            "lat": round(float(lats[0]), 6),
            "lon": round(float(lons[0]), 6),
        },
        "dates": {
            "before": manifest["early"]["date"],
            "after": manifest["late"]["date"],
        },
        "stats": stats,
    }
    if spec.get("note"):
        meta["note"] = spec["note"]

    total_kb = sum(path.stat().st_size for path in out_dir.iterdir() if path.is_file()) / 1024
    print(f"Prepared {spec['id']:10s} <- {spec['aoi']:24s} ({total_kb:6.1f} KB)")
    return meta


def main() -> None:
    OUT_AOI_ROOT.mkdir(parents=True, exist_ok=True)
    aois = [prepare_aoi(spec) for spec in AOIS]
    index = {
        "defaultAoi": AOIS[0]["id"],
        "legend": build_legend(),
        "aois": aois,
    }
    index_path = OUT_ROOT / "aois.json"
    index_path.write_text(json.dumps(index, indent=2, ensure_ascii=False) + "\n")

    total_bytes = sum(
        path.stat().st_size
        for path in OUT_AOI_ROOT.rglob("*")
        if path.is_file() and path.name != "meta.json"
    )
    print(f"\nWrote {len(aois)} AOIs -> {OUT_AOI_ROOT.relative_to(ROOT)}")
    print(f"Manifest -> {index_path.relative_to(ROOT)}")
    print(f"Total web asset size: {total_bytes / (1024 * 1024):.2f} MB")


if __name__ == "__main__":
    main()
