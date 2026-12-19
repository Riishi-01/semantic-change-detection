#!/usr/bin/env python
"""Evaluate the frozen Stage-2 semantic U-Net on Dynamic World 300 expert labels.

Uses the held-out ``test`` split (49 scenes with image+SCL by default), selects the
4 native 10 m Sentinel-2 bands [B02, B03, B04, B08], crops 256x256 tiles, remaps the
9 Dynamic World expert classes onto WorldCover indices, ignores nodata/cloud/SCL-bad
pixels, and applies the checkpoint's own normalisation stats.

Outputs under ``--out-dir``: report.json, report.md, per_class_iou.png, confusion.png.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from torch.utils.data import DataLoader

from scd.config import Config
from scd.contracts import NUM_CLASSES
from scd.data.worldcover_labels import INDEX_TO_NAME
from scd.eval_external import (
    DW300_CLASS_TO_WORLDCOVER_INDEX,
    DW300_IGNORE_CODES,
    DW300_ORIGINAL_CLASSES,
    RAW_BANDS,
    SCL_BAD_CLASSES,
    DW300PatchDataset,
    band_indices,
    dw300_class_mapping,
)
from scd.evaluate import evaluate_stage2
from scd.models.factory import build_model
from scd.report import _bar_plot, _confusion_plot
from scd.training.checkpoint import load_checkpoint


def _read_tiles(path: Path) -> list[dict]:
    import pyarrow.parquet as pq

    return pq.read_table(path).to_pylist()


def _device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _markdown(report: dict) -> str:
    res = report["splits"]["test"]
    lines = [
        "# External ground-truth evaluation — Dynamic World 300 (expert labels)",
        "",
        f"- **Dataset:** `{report['dataset']['repo_id']}` (`{report['dataset']['split']}` split), "
        f"commit `{report['dataset']['commit_sha']}`",
        f"- **Scenes / patches:** {report['dataset']['n_scenes']} scenes → {report['dataset']['n_patches']} "
        f"patches of {report['dataset']['tile_size']}×{report['dataset']['tile_size']} at 10 m",
        f"- **Bands:** {', '.join(report['dataset']['band_order'])} (indices "
        f"{report['dataset']['band_indices']} of the 9-band COG)",
        f"- **Checkpoint:** `{report['checkpoint']}` (seed {report['seed']}, epoch {report['epoch']})",
        f"- **mIoU (present classes):** {res['mIoU']:.4f}",
        f"- **mIoU (support ≥ 0.5%):** {res['mIoU_support_0.5pct']:.4f}",
        f"- **Pixel accuracy:** {res['pixel_acc']:.4f}",
        "",
        "## Per-class IoU",
        "",
        "| WorldCover class | IoU | support |",
        "|---|---|---|",
    ]
    names = list(INDEX_TO_NAME.values())
    for i, name in enumerate(names):
        sup = res["support"].get(str(i), res["support"].get(i, 0.0))
        lines.append(f"| {name} | {res['per_class_iou_named'][name]:.4f} | {sup * 100:.2f}% |")
    lines += [
        "",
        "## Class mapping (Dynamic World expert → WorldCover)",
        "",
        "| DW code | DW expert class | WorldCover class |",
        "|---|---|---|",
    ]
    for code, info in dw300_class_mapping().items():
        lines.append(f"| {code} | {info['original']} | {info['worldcover_name']} |")
    lines += [
        "",
        "## Notes / caveats",
        "",
        "- Dynamic World 300 provides **expert annotations** (PANGAEA) with same-day Sentinel-2 L2A; "
        "this test split was never used for training or checkpoint selection.",
        "- The 9 Dynamic World classes are remapped onto WorldCover indices: "
        "`flooded_vegetation → herbaceous_wetland` and `shrub_and_scrub → shrubland` are close but not "
        "identical definitions.",
        "- WorldCover `mangroves` and `moss_lichen` have no Dynamic World counterpart and are absent "
        "from this evaluation (their support is zero).",
        "- Labels are ignored (255) at Dynamic World nodata (0), annotated cloud (10), SCL-bad classes "
        "`[0, 1, 3, 8, 9, 10, 11]`, and all-zero image pixels; correspondence with training/AOI masking.",
        "- Input reflectance is converted from the GeoTIFF band scale/offset to the training convention "
        "(reflectance × 10000, offset 0) before applying the checkpoint manifest normalisation stats.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/external_eval.yaml")
    ap.add_argument("--checkpoint", default=None, help="default: config checkpoint")
    ap.add_argument("--out-dir", default=None, help="default: config out_dir")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--max-scenes", type=int, default=None, help="debug: only the first N test scenes")
    args = ap.parse_args()

    raw_cfg = yaml.safe_load(Path(args.config).read_text())
    ecfg = raw_cfg["dynamicworld300"]
    data_root = Path(ecfg["data_root"])
    checkpoint = Path(args.checkpoint or ecfg["checkpoint"])
    out_dir = Path(args.out_dir or ecfg["out_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    device = _device(args.device)

    tiles_path = data_root / "processed" / "tiles.parquet"
    if not tiles_path.exists():
        raise SystemExit(f"missing {tiles_path}; run scripts/fetch_dynamicworld300.py first")
    split = ecfg.get("split", "test")
    rows = []
    for r in _read_tiles(tiles_path):
        if r.get("split") != split:
            continue
        rels = [r.get("image"), r.get("target"), r.get("scl")]
        if not all(rels):
            continue
        if all((data_root / "processed" / rel).exists() for rel in rels):
            rows.append(r)
    if args.max_scenes:
        rows = rows[: args.max_scenes]
    if not rows:
        raise SystemExit(f"no usable {split} scenes under {data_root}; re-run fetch_dynamicworld300.py")

    ckpt = load_checkpoint(checkpoint, map_location="cpu")
    manifest = ckpt["manifest"]
    if manifest.get("module") != "stage2":
        raise SystemExit(f"checkpoint {checkpoint} is not a stage2 checkpoint")
    model_cfg = Config.from_yaml("configs/stage2_worldcover.yaml")
    model = build_model(model_cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()
    stats = manifest["norm_stats"]

    raw_bands = tuple(ecfg.get("raw_bands", RAW_BANDS))
    select_bands = tuple(ecfg.get("select_bands", ("B02", "B03", "B04", "B08")))
    tile_size = int(ecfg.get("tile_size", 256))
    scene_size = int(ecfg.get("scene_size", 510))
    offsets = tuple(ecfg.get("crop_offsets", (0, 254)))
    ds = DW300PatchDataset(
        data_root, rows, stats,
        raw_bands=raw_bands, select_bands=select_bands, tile_size=tile_size,
        crop_offsets=offsets, scene_size=scene_size,
        scl_bad_classes=tuple(ecfg.get("scl_bad_classes", SCL_BAD_CLASSES)),
    )
    loader = DataLoader(ds, batch_size=int(args.batch_size or ecfg.get("batch_size", 16)),
                        shuffle=False, num_workers=0)
    print(f"[eval-dw300] checkpoint={checkpoint} scenes={len(rows)} patches={len(ds)} device={device}", flush=True)
    res = evaluate_stage2(model, loader, device, NUM_CLASSES, model_cfg.ignore_index, INDEX_TO_NAME)

    fetch = {}
    fm_path = data_root / "fetch_manifest.json"
    if fm_path.exists():
        try:
            fm = json.loads(fm_path.read_text())
            fetch = {k: fm.get(k) for k in ("repo_id", "revision", "commit_sha", "split", "n_with_assets",
                                            "total_mb", "tiles_parquet_sha256", "downloaded_at")}
        except Exception:
            fetch = {}
    names = [INDEX_TO_NAME[i] for i in range(NUM_CLASSES)]
    _bar_plot(names, [res["per_class_iou_named"][n] for n in names],
              out_dir / "per_class_iou.png", "Dynamic World 300 test — per-class IoU")
    _confusion_plot(res["confusion_matrix"], names, out_dir / "confusion.png",
                    "Dynamic World 300 test — confusion matrix")

    report = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "dynamicworld300",
            "repo_id": ecfg.get("repo_id"),
            "split": split,
            "fetch_manifest": fetch,
            "commit_sha": fetch.get("commit_sha"),
            "n_scenes": len(rows),
            "n_patches": len(ds),
            "scene_size": scene_size,
            "tile_size": tile_size,
            "crop_offsets": list(offsets),
            "band_order": list(select_bands),
            "raw_bands": list(raw_bands),
            "band_indices": band_indices(raw_bands, select_bands),
            "scl_bad_classes": list(ecfg.get("scl_bad_classes", SCL_BAD_CLASSES)),
            "label_ignore_codes": list(DW300_IGNORE_CODES),
            "class_mapping": dw300_class_mapping(),
            "original_classes": DW300_ORIGINAL_CLASSES,
        },
        "checkpoint": str(checkpoint),
        "module": "stage2",
        "seed": manifest.get("seed"),
        "epoch": ckpt.get("epoch"),
        "git_sha": manifest.get("git_sha"),
        "splits": {split: res},
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    (out_dir / "report.md").write_text(_markdown(report))
    print(
        f"[eval-dw300] {split}: mIoU {res['mIoU']:.4f} | mIoU_support>=0.5% {res['mIoU_support_0.5pct']:.4f} "
        f"| pixel_acc {res['pixel_acc']:.4f} | reports -> {out_dir}",
        flush=True,
    )


if __name__ == "__main__":
    main()
