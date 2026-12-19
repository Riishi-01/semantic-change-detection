#!/usr/bin/env python
"""Extended Dynamic World 300 evaluation (critique-driven, read-only on the test split).

For each supplied Stage-2 checkpoint (default: all 3 seeds) and every one of the 49
DW300 test scenes, this evaluates:
  * patch mode: the original 2x2 256x256 crops (offsets 0/254) -> protocol parity;
  * tiled mode: full 510x510 scenes with 256 / stride 128 Hann-blended softmax,
    matching AOI deployment inference.

Outputs per-seed + aggregate:
  - pooled metrics (patch + tiled), per-class IoU, confusion matrices;
  - per-scene metrics CSV and scene-level cluster bootstrap 95% CI (1000 resamples);
  - mapping-sensitivity variants computed from the confusion matrix;
  - confidence coverage / selective accuracy at cmin thresholds;
  - optional visual-audit montage for selected scenes.

This script never trains or selects on DW300; it only reports performance of frozen
checkpoints.
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml

from scd.config import Config
from scd.contracts import NUM_CLASSES
from scd.data.aoi import rgb_preview
from scd.data.preprocessing import apply_normalisation
from scd.data.worldcover_labels import INDEX_TO_NAME
from scd.eval_external import (
    DEFAULT_SELECT_BANDS,
    RAW_BANDS,
    SCL_BAD_CLASSES,
    DW300PatchDataset,
    band_indices,
    dw300_class_mapping,
)
from scd.evaluate import tiled_probability_map
from scd.inference import CLASS_COLOURS
from scd.metrics import confusion_matrix
from scd.models.factory import build_model
from scd.training.checkpoint import load_checkpoint


# ---------------------------------------------------------------------------
# metric helpers (computed from confusion matrices; tested locally)
# ---------------------------------------------------------------------------

def metrics_from_cm(cm: np.ndarray, num_classes: int = NUM_CLASSES,
                    support_threshold: float = 0.005) -> dict[str, Any]:
    """mIoU over present classes, support-gated mIoU, mIoU_all, pixel accuracy, per-class IoU."""
    cm = np.asarray(cm, dtype=np.float64)
    row = cm.sum(axis=1)
    col = cm.sum(axis=0)
    diag = np.diag(cm)
    union = row + col - diag
    iou = np.divide(diag, union, out=np.zeros_like(diag), where=union > 0)
    total = row.sum()
    support = row / (total + 1e-12)
    present = row > 0
    substantive = support >= float(support_threshold)
    return {
        "mIoU": float(iou[present].mean()) if present.any() else 0.0,
        "mIoU_all": float(iou.mean()),
        "mIoU_support_0.5pct": float(iou[substantive].mean()) if substantive.any() else 0.0,
        "pixel_acc": float(diag.sum() / total) if total > 0 else 0.0,
        "n_pixels": int(total),
        "per_class_iou": {INDEX_TO_NAME[i]: float(iou[i]) for i in range(num_classes)},
        "support": {INDEX_TO_NAME[i]: float(support[i]) for i in range(num_classes)},
        "present": [bool(x) for x in present],
        "substantive": [bool(x) for x in substantive],
    }


def mapping_sensitivity(total_cm: np.ndarray) -> dict[str, Any]:
    """Metrics under 3 label-schema treatments, all derived from the same confusion matrix."""
    cm = np.asarray(total_cm, dtype=np.float64)
    present = {i for i in range(cm.shape[0]) if cm[i].sum() > 0}
    variants = {
        "nine_class_remap": sorted(present),
        "exclude_shrubland_snow": sorted(present - {1, 6}),
        "ignore_flooded_and_shrub": sorted(present - {1, 8}),
    }
    out: dict[str, Any] = {}
    for name, classes in variants.items():
        sub = cm[classes, :]  # only pixels whose ground truth is in the evaluated classes
        row = sub.sum(axis=1)                      # truth-pixel counts for evaluated classes
        col = sub[:, classes].sum(axis=0)          # predictions of evaluated classes on those pixels
        diag = np.asarray([cm[i, i] for i in classes], dtype=np.float64)
        union = row + col - diag
        iou = np.divide(diag, union, out=np.zeros_like(diag), where=union > 0)
        present_rows = row > 0
        out[name] = {
            "classes": [INDEX_TO_NAME[i] for i in classes],
            "n_pixels": int(row.sum()),
            "mIoU": float(iou[present_rows].mean()) if present_rows.any() else 0.0,
            "pixel_acc": float(diag.sum() / row.sum()) if row.sum() > 0 else 0.0,
            "per_class_iou": {INDEX_TO_NAME[i]: float(iou[k]) for k, i in enumerate(classes)},
        }
    return out


def cluster_bootstrap(scene_cms: list[np.ndarray], *, n_boot: int = 1000, seed: int = 0,
                      num_classes: int = NUM_CLASSES) -> dict[str, Any]:
    """Scene-level cluster bootstrap 95% CI for pooled metrics (resamples scenes)."""
    cms = np.asarray(scene_cms, dtype=np.float64)  # [S, C, C]
    n = cms.shape[0]
    rng = np.random.default_rng(seed)
    keys = ("mIoU", "mIoU_support_0.5pct", "pixel_acc")
    samples: dict[str, list[float]] = {k: [] for k in keys}
    class_samples: dict[str, list[float]] = {INDEX_TO_NAME[i]: [] for i in range(num_classes)}
    for _ in range(int(n_boot)):
        idx = rng.integers(0, n, size=n)
        m = metrics_from_cm(cms[idx].sum(axis=0), num_classes=num_classes)
        for k in keys:
            samples[k].append(m[k])
        for name, val in m["per_class_iou"].items():
            class_samples[name].append(val)
    out: dict[str, Any] = {"n_scenes": int(n), "n_boot": int(n_boot), "seed": int(seed), "metrics": {}}
    for k in keys:
        arr = np.asarray(samples[k])
        out["metrics"][k] = {
            "mean": float(arr.mean()),
            "ci_low": float(np.percentile(arr, 2.5)),
            "ci_high": float(np.percentile(arr, 97.5)),
        }
    out["per_class_iou"] = {
        name: {
            "mean": float(np.mean(vals)),
            "ci_low": float(np.percentile(vals, 2.5)),
            "ci_high": float(np.percentile(vals, 97.5)),
        }
        for name, vals in class_samples.items()
    }
    return out


def coverage_selective(correct: np.ndarray, confidence: np.ndarray,
                       thresholds: list[float]) -> list[dict[str, Any]]:
    """Pixel-pooled coverage / selective accuracy at confidence thresholds."""
    correct = np.asarray(correct, dtype=bool)
    conf = np.asarray(confidence, dtype=np.float32)
    n = int(correct.size)
    rows = []
    for t in thresholds:
        sel = conf >= float(t)
        cov = int(sel.sum())
        rows.append({
            "threshold": float(t),
            "coverage": cov / max(n, 1),
            "selective_accuracy": float(correct[sel].mean()) if cov > 0 else None,
            "n_covered": cov,
            "n_total": n,
        })
    return rows


# ---------------------------------------------------------------------------
# data helpers
# ---------------------------------------------------------------------------

def _load_rows(data_root: Path, split: str) -> list[dict]:
    import pyarrow.parquet as pq

    rows = []
    for r in pq.read_table(data_root / "processed" / "tiles.parquet").to_pylist():
        if r.get("split") != split:
            continue
        rels = [r.get("image"), r.get("target"), r.get("scl")]
        if all(rels) and all((data_root / "processed" / rel).exists() for rel in rels):
            rows.append(r)
    return rows


def _numpy_cm(pred: np.ndarray, target: np.ndarray, num_classes: int = NUM_CLASSES,
              ignore_index: int = 255) -> np.ndarray:
    p = torch.from_numpy(np.asarray(pred, dtype=np.int64))
    y = torch.from_numpy(np.asarray(target, dtype=np.int64))
    return confusion_matrix(p, y, num_classes, ignore_index).numpy().astype(np.int64)


def _predict_patches(model, image_dn: np.ndarray, label: np.ndarray, stats: dict, device: torch.device,
                     tile: int = 256, offsets=(0, 254), ignore_index: int = 255,
                     num_classes: int = NUM_CLASSES) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (stitched pred, conf, confusion matrix) for the 2x2 crops.

    The confusion matrix is accumulated per crop before stitching so the 2-pixel overlap
    is counted twice exactly like the original `DW300PatchDataset` + `evaluate_stage2` path.
    """
    h, w = image_dn.shape[1:]
    pred = np.full((h, w), 255, dtype=np.uint8)
    conf = np.zeros((h, w), dtype=np.float32)
    cm = np.zeros((num_classes, num_classes), dtype=np.int64)
    for top in offsets:
        for left in offsets:
            crop = torch.from_numpy(image_dn[:, top:top + tile, left:left + tile].astype(np.float32))
            x = apply_normalisation(crop, stats).unsqueeze(0).to(device)
            with torch.no_grad():
                logits = model(x)
                probs = torch.softmax(logits[0], dim=0).cpu()
            c, idx = probs.max(dim=0)
            pred_crop = idx.numpy().astype(np.uint8)
            pred[top:top + tile, left:left + tile] = pred_crop
            conf[top:top + tile, left:left + tile] = c.numpy().astype(np.float32)
            cm += _numpy_cm(pred_crop, label[top:top + tile, left:left + tile], num_classes, ignore_index)
    return pred, conf, cm


def _predict_tiled(model, image_dn: np.ndarray, stats: dict, device: torch.device,
                   window: int = 256, stride: int = 128) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Full-scene sliding-window Hann-blended prediction (matching AOI inference)."""
    x = apply_normalisation(torch.from_numpy(image_dn.astype(np.float32)), stats)

    def predict(win: torch.Tensor) -> torch.Tensor:
        with torch.no_grad():
            logits = model(win.unsqueeze(0).to(device))
            return torch.softmax(logits[0], dim=0).cpu()

    probs = tiled_probability_map(predict, x, window=window, stride=stride).numpy()  # [K,H,W]
    pred = probs.argmax(axis=0).astype(np.uint8)
    conf = probs.max(axis=0).astype(np.float32)
    return pred, conf, probs


def _color_map(idx: np.ndarray) -> np.ndarray:
    rgb = np.zeros((*idx.shape, 3), dtype=np.uint8)
    rgb[:] = (40, 40, 40)
    for i in range(NUM_CLASSES):
        rgb[idx == i] = CLASS_COLOURS[i + 1]
    return rgb


def _write_visual_audit(scene_cache: dict, out_path: Path, seed: int) -> dict:
    """Stratified 6-scene montage: RGB | GT | prediction | error map."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    scenes = list(scene_cache.values())
    # Pick scenes covering weak / rare classes + worst accuracy, unique by scene index.
    chosen: list[dict] = []
    used: set[int] = set()

    def add_best(score_fn, reason, n=1):
        for sc in sorted(scenes, key=score_fn, reverse=True):
            if len(chosen) >= 6:
                return
            if sc["idx"] in used:
                continue
            used.add(sc["idx"])
            chosen.append({**sc, "reason": reason})
            if sum(1 for c in chosen if c["reason"].startswith(reason)) >= n:
                return

    add_best(lambda s: s["support"].get("shrubland", 0.0), "highest shrubland truth share")
    add_best(lambda s: s["support"].get("snow_ice", 0.0), "highest snow_ice truth share")
    add_best(lambda s: s["support"].get("built_up", 0.0), "highest built_up truth share")
    add_best(lambda s: s["support"].get("bare_sparse", 0.0), "highest bare_sparse truth share")
    add_best(lambda s: -s["tiled"]["pixel_acc"], "lowest pixel accuracy")
    add_best(lambda s: s["tiled"]["pixel_acc"], "highest pixel accuracy")
    for sc in scenes:
        if len(chosen) >= 6:
            break
        if sc["idx"] not in used:
            used.add(sc["idx"])
            chosen.append({**sc, "reason": "additional scene"})

    fig, axes = plt.subplots(len(chosen), 4, figsize=(16, 3.5 * len(chosen)))
    if len(chosen) == 1:
        axes = np.asarray(axes).reshape(1, 4)
    for r, sc in enumerate(chosen):
        gt = sc["label"]
        pred = sc["pred"]
        valid = gt != 255
        rgb = rgb_preview(sc["image_dn"])
        err = np.zeros((*gt.shape, 3), dtype=np.uint8)
        err[:] = (230, 230, 230)
        err[~valid] = (0, 0, 0)
        wrong = valid & (pred != gt)
        err[wrong] = (220, 30, 30)
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_title(f"scene {sc['idx']} RGB", fontsize=8)
        axes[r, 1].imshow(_color_map(np.where(valid, gt, 255)))
        axes[r, 1].set_title("Ground truth (DW300 remap)", fontsize=8)
        axes[r, 2].imshow(_color_map(np.where(valid, pred, 255)))
        axes[r, 2].set_title("Prediction (tiled argmax)", fontsize=8)
        axes[r, 3].imshow(err)
        axes[r, 3].set_title(
            f"Error red=wrong | {sc['reason']}\nacc {sc['tiled']['pixel_acc']:.3f} mIoU {sc['tiled']['mIoU']:.3f}",
            fontsize=8,
        )
        for ax in axes[r]:
            ax.axis("off")
    fig.suptitle(f"DW300 external visual audit — Stage-2 seed {seed} (tiled full-scene inference)", fontsize=11)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    meta = {
        "seed": seed, "scenes": [
            {"idx": sc["idx"], "image": sc["image"], "reason": sc["reason"],
             "tiled": {k: sc["tiled"][k] for k in ("mIoU", "pixel_acc")},
             "top_support": dict(sorted(sc["support"].items(), key=lambda kv: -kv[1])[:4])}
            for sc in chosen
        ],
    }
    (out_path.parent / "visual_audit.json").write_text(json.dumps(meta, indent=2))
    return meta


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/external_eval.yaml")
    ap.add_argument("--checkpoints", nargs="+", required=True)
    ap.add_argument("--out-dir", default="runs/eval/dynamicworld300_extended")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--visual-seed", type=int, default=2)
    ap.add_argument("--no-visual", action="store_true")
    args = ap.parse_args()

    raw_cfg = yaml.safe_load(Path(args.config).read_text())
    ecfg = raw_cfg["dynamicworld300"]
    data_root = Path(ecfg["data_root"])
    split = ecfg.get("split", "test")
    tile = int(ecfg.get("tile_size", 256))
    scene_size = int(ecfg.get("scene_size", 510))
    offsets = tuple(ecfg.get("crop_offsets", (0, 254)))
    raw_bands = tuple(ecfg.get("raw_bands", RAW_BANDS))
    select_bands = tuple(ecfg.get("select_bands", DEFAULT_SELECT_BANDS))
    scl_bad = tuple(ecfg.get("scl_bad_classes", SCL_BAD_CLASSES))
    if args.device != "auto":
        device = torch.device(args.device)
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")

    if not (data_root / "processed" / "tiles.parquet").exists():
        raise SystemExit(f"missing {data_root}/processed/tiles.parquet; fetch DW300 first")
    rows = _load_rows(data_root, split)
    if not rows:
        raise SystemExit(f"no usable {split} scenes with assets under {data_root}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cfg2 = Config.from_yaml("configs/stage2_worldcover.yaml")
    num_classes = int(cfg2.num_classes)
    thresholds = [0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99]
    t0 = time.perf_counter()
    print(f"[dw300-ext] key={split} scenes={len(rows)} checkpoints={len(args.checkpoints)} device={device}", flush=True)

    # Load raw images/labels once via the existing dataset helper (independent of checkpoint stats).
    first_ckpt = load_checkpoint(args.checkpoints[0], map_location="cpu")
    first_stats = first_ckpt["manifest"]["norm_stats"]
    ds = DW300PatchDataset(
        data_root, rows, first_stats, raw_bands=raw_bands, select_bands=select_bands,
        tile_size=tile, crop_offsets=offsets, scene_size=scene_size, scl_bad_classes=scl_bad,
    )
    scenes_raw = []
    for i in range(len(rows)):
        image_dn, label = ds._load_scene(i)
        scenes_raw.append((image_dn, label.astype(np.int64)))
    print(f"[dw300-ext] loaded {len(scenes_raw)} scenes ({time.perf_counter()-t0:.1f}s)", flush=True)

    per_seed: dict[str, Any] = {}
    visual_cache: dict[int, dict] = {}
    for ckpt_path in args.checkpoints:
        ckpt = load_checkpoint(ckpt_path, map_location="cpu")
        if ckpt["manifest"].get("module") != "stage2":
            raise SystemExit(f"{ckpt_path} is not a stage2 checkpoint")
        seed = int(ckpt["manifest"].get("seed", -1))
        stats = ckpt["manifest"]["norm_stats"]
        model = build_model(cfg2)
        model.load_state_dict(ckpt["model"])
        model.to(device).eval()
        key = f"s{seed}"
        sd = out_dir / key
        sd.mkdir(parents=True, exist_ok=True)
        t_seed = time.perf_counter()
        print(f"[dw300-ext] {key}: {ckpt_path} (epoch {ckpt.get('epoch')})", flush=True)

        cm_patch_total = np.zeros((num_classes, num_classes), dtype=np.int64)
        cm_tiled_total = np.zeros((num_classes, num_classes), dtype=np.int64)
        patch_scene_cms: list[np.ndarray] = []
        tiled_scene_cms: list[np.ndarray] = []
        scene_rows: list[dict] = []
        cov_counts: dict[float, list[int]] = {t: [0, 0] for t in thresholds}  # [covered, correct]
        cache_this_seed: dict[int, dict] = {}

        for idx, (image_dn, label) in enumerate(scenes_raw):
            valid = label != 255
            # --- patch mode (original protocol: 2x2 overlapping 256 crops) ---
            pred_p, conf_p, cm_p = _predict_patches(
                model, image_dn, label, stats, device, tile, offsets,
                cfg2.ignore_index, num_classes,
            )
            cm_patch_total += cm_p
            patch_scene_cms.append(cm_p)
            mp = metrics_from_cm(cm_p, num_classes)

            # --- tiled mode (deployment parity: full 510 scene, 256/128 Hann blend) ---
            pred_t, conf_t, _ = _predict_tiled(model, image_dn, stats, device,
                                               cfg2.window_size, cfg2.stride)
            cm_t = _numpy_cm(pred_t, label, num_classes, cfg2.ignore_index)
            cm_tiled_total += cm_t
            tiled_scene_cms.append(cm_t)
            mt = metrics_from_cm(cm_t, num_classes)

            correct = valid & (pred_t == label)
            for t in thresholds:
                sel = valid & (conf_t >= t)
                cov_counts[t][0] += int(sel.sum())
                cov_counts[t][1] += int((sel & correct).sum())

            scene_rows.append({
                "scene_idx": idx,
                "image": rows[idx].get("image"),
                "n_valid": int(valid.sum()),
                "patch_pixel_acc": mp["pixel_acc"], "patch_mIoU": mp["mIoU"],
                "patch_mIoU_support": mp["mIoU_support_0.5pct"],
                "tiled_pixel_acc": mt["pixel_acc"], "tiled_mIoU": mt["mIoU"],
                "tiled_mIoU_support": mt["mIoU_support_0.5pct"],
                "shrubland_support": mt["support"].get("shrubland", 0.0),
                "snow_support": mt["support"].get("snow_ice", 0.0),
                "built_up_support": mt["support"].get("built_up", 0.0),
            })
            cache_this_seed[idx] = {
                "idx": idx, "image": rows[idx].get("image"), "image_dn": image_dn,
                "label": label, "pred": pred_t, "conf": conf_t,
                "tiled": mt, "support": mt["support"], "patch": mp,
            }
        print(f"[dw300-ext] {key}: scenes evaluated ({time.perf_counter()-t_seed:.1f}s)", flush=True)

        # Per-scene CSV.
        with open(sd / "per_scene_metrics.csv", "w", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(scene_rows[0].keys()))
            writer.writeheader()
            writer.writerows(scene_rows)

        def _seed_block(cm_total: np.ndarray, scene_cms: list[np.ndarray]) -> dict[str, Any]:
            pooled = metrics_from_cm(cm_total, num_classes)
            boot = cluster_bootstrap(scene_cms, n_boot=args.n_boot, seed=0, num_classes=num_classes)
            return {
                "pooled": pooled,
                "bootstrap": boot,
                "mapping_sensitivity": mapping_sensitivity(cm_total),
                "confusion_matrix": cm_total.tolist(),
            }

        total_valid = int(sum(int((label != 255).sum()) for _, label in scenes_raw))
        coverage = []
        for t in thresholds:
            cov_n, cor_n = cov_counts[t]
            coverage.append({
                "threshold": t,
                "coverage": cov_n / max(total_valid, 1),
                "selective_accuracy": (cor_n / cov_n) if cov_n > 0 else None,
                "n_covered": cov_n,
                "n_total": total_valid,
            })

        block = {
            "checkpoint": str(ckpt_path),
            "seed": seed,
            "epoch": ckpt.get("epoch"),
            "generated": datetime.now(timezone.utc).isoformat(),
            "dataset": {
                "name": "dynamicworld300", "split": split, "n_scenes": len(rows),
                "band_order": list(select_bands), "band_indices": band_indices(raw_bands, select_bands),
                "scene_size": scene_size, "tile_size": tile, "crop_offsets": list(offsets),
                "scl_bad_classes": list(scl_bad),
            },
            "patch": _seed_block(cm_patch_total, patch_scene_cms),
            "tiled": _seed_block(cm_tiled_total, tiled_scene_cms),
            "confidence_coverage_tiled": coverage,
            "visual_audit": None,
        }
        if seed == args.visual_seed:
            visual_cache = cache_this_seed
        (sd / "report.json").write_text(json.dumps(block, indent=2, default=str))
        per_seed[key] = block
        print(f"[dw300-ext] {key}: patch mIoU {block['patch']['pooled']['mIoU']:.4f} "
              f"tiled mIoU {block['tiled']['pooled']['mIoU']:.4f} "
              f"tiled acc {block['tiled']['pooled']['pixel_acc']:.4f}", flush=True)

    if visual_cache and not args.no_visual:
        vis_path = out_dir / "visual_audit.png"
        meta = _write_visual_audit(visual_cache, vis_path, args.visual_seed)
        per_seed[f"s{args.visual_seed}"]["visual_audit"] = {"image": str(vis_path), "scenes": meta["scenes"]}
        (out_dir / f"s{args.visual_seed}" / "report.json").write_text(
            json.dumps(per_seed[f"s{args.visual_seed}"], indent=2, default=str)
        )
        print(f"[dw300-ext] visual audit -> {vis_path}", flush=True)

    # Aggregate across seeds (mean ± std for pooled & bootstrap metrics).
    def _agg(path_fn):
        vals = [path_fn(b) for b in per_seed.values()]
        vals = [v for v in vals if v is not None and np.isfinite(v)]
        if not vals:
            return {"mean": None, "std": None, "n": 0}
        return {"mean": float(np.mean(vals)), "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "n": len(vals)}

    summary: dict[str, Any] = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "n_seeds": len(per_seed),
        "seeds": sorted(per_seed),
        "patch": {
            "mIoU": _agg(lambda b: b["patch"]["pooled"]["mIoU"]),
            "mIoU_support_0.5pct": _agg(lambda b: b["patch"]["pooled"]["mIoU_support_0.5pct"]),
            "pixel_acc": _agg(lambda b: b["patch"]["pooled"]["pixel_acc"]),
        },
        "tiled": {
            "mIoU": _agg(lambda b: b["tiled"]["pooled"]["mIoU"]),
            "mIoU_support_0.5pct": _agg(lambda b: b["tiled"]["pooled"]["mIoU_support_0.5pct"]),
            "pixel_acc": _agg(lambda b: b["tiled"]["pooled"]["pixel_acc"]),
        },
        "per_class_tiled": {},
        "ci_tiled": {},
        "per_seed": per_seed,
    }
    for name in INDEX_TO_NAME.values():
        summary["per_class_tiled"][name] = _agg(
            lambda b: b["tiled"]["pooled"]["per_class_iou"].get(name)
        )
    for k in ("mIoU", "mIoU_support_0.5pct", "pixel_acc"):
        vals = [b["tiled"]["bootstrap"]["metrics"][k] for b in per_seed.values()]
        summary["ci_tiled"][k] = {
            "mean_of_ci_low": float(np.mean([v["ci_low"] for v in vals])),
            "mean_of_ci_high": float(np.mean([v["ci_high"] for v in vals])),
            "per_seed": [{"seed": b["seed"], **v} for b, v in zip(per_seed.values(), vals)],
        }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))

    # Markdown summary.
    lines = [
        "# Dynamic World 300 — extended external evaluation",
        "",
        f"- **Generated:** {summary['generated']}",
        f"- **Seeds:** {', '.join(summary['seeds'])}; scenes: {len(rows)} (test split; never used for training/selection)",
        "- **Patch mode:** original 2×2 256×256 crops (offsets 0/254); **Tiled mode:** full 510×510, 256/128 Hann-blended (AOI deployment parity).",
        f"- **Bootstrap:** {args.n_boot} scene-level cluster resamples per seed (95% percentile CI).",
        "",
        "## Headline (mean ± std across seeds)",
        "",
        "| mode | mIoU (present) | mIoU (support ≥0.5%) | pixel accuracy |",
        "|---|---|---|---|",
    ]
    for mode in ("patch", "tiled"):
        row = [f"{summary[mode][k]['mean']:.4f} ± {summary[mode][k]['std']:.4f}"
               for k in ("mIoU", "mIoU_support_0.5pct", "pixel_acc")]
        lines.append(f"| {mode} | " + " | ".join(row) + " |")
    lines += ["", "## Tiled mode — scene-bootstrap 95% CI (mean across seeds)", "",
              "| metric | CI low | CI high |", "|---|---|---|"]
    for k, v in summary["ci_tiled"].items():
        lines.append(f"| {k} | {v['mean_of_ci_low']:.4f} | {v['mean_of_ci_high']:.4f} |")
    lines += ["", "## Mapping sensitivity (tiled, seed " + str(args.visual_seed) + " example; see JSON for all seeds)", "",
              "| variant | classes | mIoU | pixel acc |", "|---|---|---|---|"]
    ex = per_seed.get(f"s{args.visual_seed}") or next(iter(per_seed.values()))
    for name, v in ex["tiled"]["mapping_sensitivity"].items():
        lines.append(f"| {name} | {len(v['classes'])} | {v['mIoU']:.4f} | {v['pixel_acc']:.4f} |")
    lines += ["", "## Confidence coverage / selective accuracy (tiled, seed " + str(ex["seed"]) + ")", "",
              "| threshold | coverage | selective accuracy |", "|---|---|---|"]
    for row_cov in ex["confidence_coverage_tiled"]:
        acc = "—" if row_cov["selective_accuracy"] is None else f"{row_cov['selective_accuracy']:.4f}"
        lines.append(f"| {row_cov['threshold']:.2f} | {row_cov['coverage']:.4f} | {acc} |")
    lines += ["", "## Per-seed pooled results (tiled)", "",
              "| seed | epoch | mIoU | mIoU support | pixel acc | mIoU CI |", "|---|---|---|---|---|---|"]
    for key, b in per_seed.items():
        t = b["tiled"]["pooled"]
        ci = b["tiled"]["bootstrap"]["metrics"]["mIoU"]
        lines.append(f"| {key} | {b.get('epoch')} | {t['mIoU']:.4f} | {t['mIoU_support_0.5pct']:.4f} | "
                     f"{t['pixel_acc']:.4f} | [{ci['ci_low']:.4f}, {ci['ci_high']:.4f}] |")
    lines += ["", "## Notes", "",
              "- DW300 test labels were never used for training or model selection.",
              "- `mIoU_support_0.5pct == mIoU` on DW300 because all 9 present classes exceed 0.5% support.",
              "- Mapping variants are computed from the same 11×11 confusion matrix; predicted columns for shrubland/snow are zero.",
              "- Confidence coverage uses tiled max-softmax confidence on all valid pixels; Stage-3 applies cmin only on Stage-1 change pixels.",
              ""]
    (out_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)
    print(f"[dw300-ext] done in {time.perf_counter()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
