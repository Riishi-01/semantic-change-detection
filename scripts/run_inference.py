#!/usr/bin/env python
"""Stage-3 integration inference: co-registered (T1, T2) GeoTIFF pair -> uint8 state GeoTIFF.

State codes: 0 unchanged, 1..11 changed -> class, 12 ambiguous, 255 nodata.
Inputs must be 4-band [B2,B3,B4,B8] L2A DN rasters with the same CRS/transform/shape.
Optional SCL rasters (20 m, half the window size) mask cloud/shadow/nodata to 255.

Besides the composed ``state`` raster, the full per-pixel model outputs are saved next
to it by default (disable with ``--no-extra-outputs``):

    stage1_change_prob.tif     float32  Stage-1 change probability
    stage1_change_mask.tif     uint8    0/1 at tau1, 255 nodata
    stage2_t2_class_prob.tif   float32[11]  T2 softmax, band k = class code k
    stage2_t2_class.tif        uint8    predicted "to" class 1..11, 255 nodata
    stage2_t2_confidence.tif   float32  T2 max softmax
    stage2_t1_class_prob.tif   float32[11]  T1 softmax (predicted "from")
    stage2_t1_class.tif        uint8    predicted "from" class 1..11, 255 nodata
    stage2_t1_confidence.tif   float32  T1 max softmax
    changed_pixels.csv.gz      one row per confident changed pixel (row, col, from, to, ...)
    summary.json               structured summary for AI agents (with --summary-out)
    outputs_manifest.json      file hashes, shapes, band names, CRS, provenance
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import rasterio
import torch
import yaml

from scd.config import Config
from scd.contracts import NUM_CLASSES
from scd.data.aoi import scl_bad_mask
from scd.data.worldcover_labels import INDEX_TO_NAME
from scd.inference import (
    change_mask_raster,
    class_code_raster,
    compose_pair_maps,
    detailed_state_summary,
    mask_probability,
    write_changed_pixels_csv,
    write_class_raster,
    write_float_raster,
    write_review_png,
)
from scd.models.factory import build_model
from scd.stage1_ensemble import Stage1Member, stage1_ensemble_probs
from scd.training.checkpoint import load_checkpoint

BAND_NAMES = [INDEX_TO_NAME[i] for i in range(NUM_CLASSES)]


def _read_raster(path: str):
    with rasterio.open(path) as ds:
        arr = ds.read()  # [C, H, W]
        profile = ds.profile.copy()
    return arr, profile


def _read_scl(path: str, shape_hw: tuple[int, int]) -> np.ndarray:
    """Read an SCL raster and nearest-upsample it to the image shape if needed."""
    with rasterio.open(path) as ds:
        scl = ds.read(1)
    h, w = shape_hw
    if scl.shape != (h, w):
        fy, fx = h // scl.shape[0], w // scl.shape[1]
        if fy < 1 or fx < 1 or (scl.shape[0] * fy, scl.shape[1] * fx) != (h, w):
            raise ValueError(f"SCL {path} shape {scl.shape} cannot be aligned to {(h, w)}")
        scl = np.repeat(np.repeat(scl, fy, axis=0), fx, axis=1)
    return scl


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _file_entry(path: Path) -> dict:
    import rasterio as rio

    entry = {"file": path.name, "bytes": path.stat().st_size, "sha256": _sha256(path)}
    if path.suffix.lower() in (".tif", ".tiff"):
        with rio.open(path) as ds:
            entry.update({
                "shape": [ds.height, ds.width],
                "count": ds.count,
                "dtype": ds.dtypes[0],
                "crs": str(ds.crs),
                "nodata": ds.nodata,
                "band_descriptions": list(ds.descriptions),
            })
    return entry


def _checkpoint_info(path: str, ckpt: dict) -> dict:
    man = ckpt.get("manifest", {})
    return {
        "path": path,
        "module": man.get("module"),
        "seed": man.get("seed"),
        "fold": man.get("fold"),
        "epoch": ckpt.get("epoch"),
        "git_sha": man.get("git_sha"),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/inference.yaml")
    ap.add_argument("--t1", required=True)
    ap.add_argument("--t2", required=True)
    ap.add_argument("--scl1", default=None, help="optional SCL raster for T1 (cloud/shadow/nodata -> 255)")
    ap.add_argument("--scl2", default=None, help="optional SCL raster for T2")
    ap.add_argument("--out", required=True)
    ap.add_argument("--review-out", default=None, help="optional PNG: T1 | T2 | state with legend")
    ap.add_argument("--summary-out", default=None, help="optional JSON: structured state/class/transition statistics")
    ap.add_argument("--no-extra-outputs", action="store_true",
                    help="only write state.tif (+ optional review/summary), skip probability rasters/CSV")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    inf = yaml.safe_load(Path(args.config).read_text())
    if args.device != "auto":
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    s1_cfg = inf["stage1"]
    stage1_paths = list(s1_cfg.get("checkpoints") or [s1_cfg["checkpoint"]])
    stage1_tta = bool(s1_cfg.get("tta", False))
    c1_list = [load_checkpoint(p, map_location="cpu") for p in stage1_paths]
    for p, c in zip(stage1_paths, c1_list):
        if c.get("manifest", {}).get("module") != "stage1":
            raise ValueError(f"{p} is not a stage1 checkpoint")
    c2 = load_checkpoint(inf["stage2"]["checkpoint"], map_location="cpu")
    cfg1, cfg2 = Config.from_yaml(s1_cfg["config"]), Config.from_yaml(inf["stage2"]["config"])
    stage1_members: list[Stage1Member] = []
    for p, c in zip(stage1_paths, c1_list):
        m = build_model(cfg1)
        m.load_state_dict(c["model"])
        m.to(device).eval()
        stage1_members.append(Stage1Member(name=str(p), model=m, norm_stats=c["manifest"]["norm_stats"]))
    m2 = build_model(cfg2)
    m2.load_state_dict(c2["model"])
    m2.to(device).eval()
    stats2 = c2["manifest"]["norm_stats"]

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
    for scl_path in (args.scl1, args.scl2):
        if scl_path:
            nodata |= scl_bad_mask(_read_scl(scl_path, t1_np.shape[1:]))

    tau1, cmin = float(inf["stage1"]["tau1"]), float(inf["cmin"])
    window, stride = int(inf["window_size"]), int(inf["stride"])
    stage1_prob = stage1_ensemble_probs(
        stage1_members, t1, t2, device, window=window, stride=stride, tta=stage1_tta,
    )
    result = compose_pair_maps(
        t1, t2, None, m2, None, stats2, device,
        tau1=tau1, cmin=cmin, window=window, stride=stride, nodata=nodata, with_from=True,
        stage1_prob=stage1_prob,
    )
    state = result["state"]
    out_path = Path(args.out)
    out_dir = out_path.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    write_class_raster(out_path, state, prof1)

    # All per-pixel model outputs (probabilities, classes, confidence, pixel table).
    if not args.no_extra_outputs:
        write_float_raster(out_dir / "stage1_change_prob.tif",
                           mask_probability(result["change_prob"], nodata), prof1)
        write_class_raster(out_dir / "stage1_change_mask.tif",
                           change_mask_raster(result["mask"], nodata), prof1)

        write_float_raster(out_dir / "stage2_t2_class_prob.tif",
                           mask_probability(result["to_probs"], nodata), prof1, band_names=BAND_NAMES)
        write_class_raster(out_dir / "stage2_t2_class.tif",
                           class_code_raster(result["class_map"], nodata), prof1)
        write_float_raster(out_dir / "stage2_t2_confidence.tif",
                           mask_probability(result["confidence"], nodata), prof1)

        if "from_probs" in result:
            write_float_raster(out_dir / "stage2_t1_class_prob.tif",
                               mask_probability(result["from_probs"], nodata), prof1, band_names=BAND_NAMES)
            write_class_raster(out_dir / "stage2_t1_class.tif",
                               class_code_raster(result["from_class"], nodata), prof1)
            write_float_raster(out_dir / "stage2_t1_confidence.tif",
                               mask_probability(result["from_confidence"], nodata), prof1)

        write_changed_pixels_csv(
            out_dir / "changed_pixels.csv.gz", state,
            from_class=result.get("from_class"), to_class=result["class_map"],
            to_confidence=result["confidence"], change_prob=result["change_prob"],
        )

    # Structured summary (legacy keys + class stats / transitions / confidence / areas).
    aoi_meta = {}
    fm_path = out_dir / "fetch_manifest.json"
    if fm_path.exists():
        try:
            aoi_meta = json.loads(fm_path.read_text())
        except Exception:
            aoi_meta = {}
    summary = detailed_state_summary(
        state,
        change_prob=result["change_prob"],
        mask=result["mask"],
        to_class=result["class_map"],
        to_confidence=result["confidence"],
        from_class=result.get("from_class"),
        from_confidence=result.get("from_confidence"),
        nodata=nodata,
        pixel_size_m=10.0,
    )
    summary["generated"] = datetime.now(timezone.utc).isoformat()
    if aoi_meta:
        summary["aoi"] = {
            k: aoi_meta.get(k) for k in ("name", "region", "tile", "row", "col", "size", "crs", "early", "late")
        }
    s1_infos = [_checkpoint_info(p, c) for p, c in zip(stage1_paths, c1_list)]
    summary["provenance"] = {
        "thresholds": {"tau1": tau1, "cmin": cmin},
        "window_size": window,
        "stride": stride,
        "stage1_checkpoint": s1_infos[0],
        "stage1_checkpoints": s1_infos,
        "stage1_ensemble_size": len(s1_infos),
        "stage1_tta": stage1_tta,
        "stage2_checkpoint": _checkpoint_info(inf["stage2"]["checkpoint"], c2),
        "inference_config": str(args.config),
        "band_order": ["B2", "B3", "B4", "B8"],
        "class_codes": {str(i + 1): INDEX_TO_NAME[i] for i in range(NUM_CLASSES)},
    }
    if args.summary_out:
        Path(args.summary_out).write_text(json.dumps(summary, indent=2))
    if args.review_out:
        write_review_png(t1_np, t2_np, state, args.review_out, title=out_path.stem)

    # Output manifest with hashes/dtypes/bands/provenance for downstream agents.
    candidate_names = [out_path.name]
    if not args.no_extra_outputs:
        candidate_names += [
            "stage1_change_prob.tif", "stage1_change_mask.tif",
            "stage2_t1_class_prob.tif", "stage2_t1_class.tif", "stage2_t1_confidence.tif",
            "stage2_t2_class_prob.tif", "stage2_t2_class.tif", "stage2_t2_confidence.tif",
            "changed_pixels.csv.gz",
        ]
    if args.summary_out:
        sp = Path(args.summary_out)
        if sp.parent.resolve() == out_dir.resolve():
            candidate_names.append(sp.name)
    if args.review_out:
        rp = Path(args.review_out)
        if rp.parent.resolve() == out_dir.resolve():
            candidate_names.append(rp.name)
    files = []
    for name in candidate_names:
        p = out_dir / name
        if p.exists():
            files.append(_file_entry(p))
    manifest = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "aoi": summary.get("aoi"),
        "provenance": summary["provenance"],
        "classes": {str(i + 1): INDEX_TO_NAME[i] for i in range(NUM_CLASSES)},
        "files": files,
    }
    (out_dir / "outputs_manifest.json").write_text(json.dumps(manifest, indent=2))

    print(json.dumps({
        "out": args.out, "shape": list(state.shape),
        "state_counts": summary["state_counts"],
        "changed_frac": round(summary["changed_frac"], 4),
        "ambiguous_frac_of_changed": round(summary["ambiguous_frac_of_changed"], 4),
        "nodata_frac": round(summary["nodata_frac"], 4),
        "confident_changed": summary["counts"]["confident_changed"],
        "ambiguous": summary["counts"]["ambiguous"],
        "top_transitions": (summary.get("transitions") or {}).get("top", [])[:5],
    }, indent=2))


if __name__ == "__main__":
    main()
