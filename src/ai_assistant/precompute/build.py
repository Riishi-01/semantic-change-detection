"""Build ``src/ai_assistant/aoi.json`` from the local AOI outputs.

Run from anywhere::

    python -m ai_assistant.precompute.build

Reads the raw, gitignored pipeline outputs under ``data/real_world_aoi`` and
writes a small deterministic JSON context per AOI that the assistant chain can
load without touching GeoTIFFs or models.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import rasterio
from rasterio.warp import transform as warp_transform

from .registry import AOIS, CLASS_COLOURS, CLASS_LEGEND, CLASS_NAMES, DEFAULT_AOI

ROOT = Path(__file__).resolve().parents[3]
AOI_ROOT = ROOT / "data" / "real_world_aoi"
OUT_PATH = Path(__file__).resolve().parents[1] / "aoi.json"

SCHEMA_VERSION = 1


def _hex(rgb: tuple[int, int, int]) -> str:
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def _round(value: float, digits: int = 2) -> float:
    return round(float(value), digits) + 0.0


def _center_from_raster(state_path: Path, manifest: dict) -> tuple[float, float]:
    if state_path.exists():
        with rasterio.open(state_path) as ds:
            bounds = ds.bounds
            crs = ds.crs
        cx = (bounds.left + bounds.right) / 2
        cy = (bounds.bottom + bounds.top) / 2
        lons, lats = warp_transform(crs, "EPSG:4326", [cx], [cy])
        return float(lats[0]), float(lons[0])
    if "lat" in manifest and "lon" in manifest:
        return float(manifest["lat"]), float(manifest["lon"])
    return 0.0, 0.0


def _build_class_tables(summary: dict, total_ha: float) -> tuple[list[dict], list[dict]]:
    landcover = summary.get("landcover_stats", {})
    before_stats = landcover.get("from", {})
    after_stats = landcover.get("to", {})
    denom = total_ha if total_ha > 0 else 1.0
    rows = []
    for code, name, colour in CLASS_LEGEND:
        before_ha = float(before_stats.get(name, {}).get("area_ha", 0.0))
        after_ha = float(after_stats.get(name, {}).get("area_ha", 0.0))
        change_ha = after_ha - before_ha
        rows.append(
            {
                "code": code,
                "name": name,
                "color": _hex(colour),
                "beforeHa": _round(before_ha),
                "afterHa": _round(after_ha),
                "changeHa": _round(change_ha),
                "beforePct": _round(before_ha / denom * 100),
                "afterPct": _round(after_ha / denom * 100),
                "changePct": _round(change_ha / denom * 100),
            }
        )
    rows.sort(key=lambda row: abs(row["changeHa"]), reverse=True)
    table = [row for row in rows if abs(row["changeHa"]) > 0]
    return rows, table


def _top_changed_classes(summary: dict) -> list[dict]:
    class_frac = summary.get("class_frac_of_changed", {})
    ranked = sorted(
        ((int(k), float(v)) for k, v in class_frac.items() if float(v) > 0),
        key=lambda pair: pair[1],
        reverse=True,
    )[:3]
    return [
        {
            "code": code,
            "name": CLASS_NAMES.get(code, str(code)),
            "pct": _round(frac * 100),
        }
        for code, frac in ranked
    ]


def _top_transitions(summary: dict) -> list[dict]:
    transitions = summary.get("transitions", {})
    top = transitions.get("top", [])
    result = []
    for item in top[:5]:
        result.append(
            {
                "from": item.get("from", ""),
                "to": item.get("to", ""),
                "pixels": int(item.get("pixels", 0)),
                "areaHa": _round(item.get("area_ha", 0.0)),
                "sharePct": _round(float(item.get("share_of_confident_changed", 0.0)) * 100),
                "sameClass": bool(item.get("same_class", False)),
            }
        )
    return result


def _confidence_summary(summary: dict) -> dict:
    confidence = summary.get("confidence", {})
    result = {}
    for key in ("to_changed", "to_ambiguous", "change_prob_changed", "change_prob_ambiguous"):
        stats = confidence.get(key)
        if not isinstance(stats, dict):
            continue
        result[key] = {
            "n": int(stats.get("n", 0)),
            "mean": _round(stats.get("mean", 0.0), 3),
            "median": _round(stats.get("median", 0.0), 3),
            "p10": _round(stats.get("p10", 0.0), 3),
            "p90": _round(stats.get("p90", 0.0), 3),
        }
    return result


def _caveats(spec: dict) -> list[str]:
    notes = ["Predictions from frozen models, not ground truth."]
    if spec["group"] == "out_of_domain":
        notes.append(
            "Out-of-domain AOI; external evaluation is weaker than on in-domain tiles."
        )
    elif spec["group"] == "in_domain":
        notes.append("In-domain WorldCover tile; outputs remain qualitative predictions.")
    else:
        notes.append("Hyderabad evaluation AOI evaluated qualitatively (no ground truth).")
    if spec.get("note"):
        notes.append(spec["note"])
    return notes


def build_aoi(spec: dict) -> dict:
    aoi_dir = AOI_ROOT / spec["aoi"]
    summary = json.loads((aoi_dir / "summary.json").read_text())
    manifest = json.loads((aoi_dir / "fetch_manifest.json").read_text())
    lat, lon = _center_from_raster(aoi_dir / "state.tif", manifest)

    areas = summary.get("areas_ha", {})
    counts = summary.get("counts", {})
    stage1 = summary.get("stage1", {})
    provenance = summary.get("provenance", {})
    transitions = summary.get("transitions", {})
    total_ha = float(areas.get("valid", 0.0))

    class_areas, class_table = _build_class_tables(summary, total_ha)

    return {
        "meta": {
            "id": spec["id"],
            "aoi": spec["aoi"],
            "name": spec["name"],
            "shortName": spec["shortName"],
            "group": spec["group"],
            "groupLabel": spec["groupLabel"],
            "tile": manifest.get("tile", ""),
            "crs": manifest.get("crs", ""),
            "dates": {
                "before": manifest["early"]["date"],
                "after": manifest["late"]["date"],
            },
            "granules": {
                "before": manifest["early"].get("granule", ""),
                "after": manifest["late"].get("granule", ""),
            },
            "center": {"lat": round(lat, 6), "lon": round(lon, 6)},
            "areaHa": _round(total_ha),
            "pixelAreaHa": _round(summary.get("pixel_area_ha", 0.0), 4),
        },
        "change": {
            "changedPct": _round(summary.get("changed_frac", 0.0) * 100),
            "confidentPct": _round(
                summary.get("confident_change_frac_of_valid", 0.0) * 100
            ),
            "confidentHa": _round(areas.get("confident_changed", 0.0)),
            "ambiguousHa": _round(areas.get("ambiguous", 0.0)),
            "ambiguousPctOfChanged": _round(
                summary.get("ambiguous_frac_of_changed", 0.0) * 100
            ),
            "changedPixels": int(counts.get("confident_changed", 0)),
            "ambiguousPixels": int(counts.get("ambiguous", 0)),
            "stage1ChangedPct": _round(
                stage1.get("predicted_change_frac_of_valid", 0.0) * 100
            ),
            "stage1ChangedHa": _round(stage1.get("predicted_change_area_ha", 0.0)),
        },
        "classTable": class_table,
        "classAreas": class_areas,
        "topChangedClasses": _top_changed_classes(summary),
        "topTransitions": _top_transitions(summary),
        "transitionMatrix": {
            "classes": transitions.get("classes", []),
            "counts": transitions.get("counts", []),
        },
        "confidence": _confidence_summary(summary),
        "provenance": {
            "thresholds": {
                "tau1": provenance.get("thresholds", {}).get("tau1"),
                "cmin": provenance.get("thresholds", {}).get("cmin"),
            },
            "windowSize": provenance.get("window_size"),
            "stride": provenance.get("stride"),
            "stage1EnsembleSize": provenance.get("stage1_ensemble_size"),
            "stage1Tta": provenance.get("stage1_tta"),
            "stage2Checkpoint": provenance.get("stage2_checkpoint", {}).get("path")
            if isinstance(provenance.get("stage2_checkpoint"), dict)
            else provenance.get("stage2_checkpoint"),
        },
        "caveats": _caveats(spec),
    }


def build_aoi_manifest() -> dict:
    aois = {spec["id"]: build_aoi(spec) for spec in AOIS}
    payload = json.dumps(aois, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    version = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]
    return {
        "schemaVersion": SCHEMA_VERSION,
        "version": version,
        "defaultAoi": DEFAULT_AOI,
        "order": [spec["id"] for spec in AOIS],
        "aois": aois,
    }


def main() -> None:
    manifest = build_aoi_manifest()
    OUT_PATH.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {len(manifest['aois'])} AOIs -> {OUT_PATH}")
    print(f"Version: {manifest['version']}  size: {OUT_PATH.stat().st_size / 1024:.1f} KB")


if __name__ == "__main__":
    main()
