#!/usr/bin/env python
"""Train Stage 2 (WorldCover 11-class U-Net) per docs/plan/02 and docs/plan/04.

Usage:
    python scripts/train_stage2.py --config configs/stage2_worldcover.yaml --run-dir runs/stage2/s0 --seed 0
    python scripts/train_stage2.py --config configs/stage2_worldcover.yaml --run-dir runs/stage2/overfit --overfit
"""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from scd.config import Config
from scd.contracts import BANDS
from scd.data.worldcover_dataset import WorldCoverDataset
from scd.data.worldcover_labels import INDEX_TO_NAME
from scd.evaluate import evaluate_stage2
from scd.logging_utils import setup_logging
from scd.losses import stage2_loss
from scd.models.factory import build_model
from scd.seed import make_worker_init_fn, seed_everything
from scd.training.checkpoint import build_manifest, write_done_marker
from scd.training.engine import train


def get_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def class_weights_from_hist(hist: dict, num_classes: int, lo: float, hi: float) -> torch.Tensor:
    """Median-frequency balance, clipped to [lo, hi] (docs/plan/02 §6)."""
    counts = np.array([hist.get(str(i), 0) for i in range(num_classes)], dtype=np.float64)
    present = counts > 0
    freq = counts / counts.sum()
    median_freq = float(np.median(freq[present])) if present.any() else 1.0
    w = np.ones(num_classes, dtype=np.float64)
    w[present] = median_freq / freq[present]
    return torch.tensor(np.clip(w, lo, hi), dtype=torch.float32)


def _repeat_batch(batch, steps: int):
    """A tiny iterable that yields the same batch ``steps`` times (overfit gate)."""

    class _Repeat:
        def __iter__(self):
            for _ in range(steps):
                yield batch

        def __len__(self):
            return steps

    return _Repeat()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/stage2_worldcover.yaml")
    ap.add_argument("--run-dir", default="runs/stage2/run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=None,
                    help="override config epochs (cosine schedule decays over this horizon)")
    ap.add_argument("--early-stop-patience", type=int, default=None,
                    help="override config early_stop_patience")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--dice-weight", type=float, default=None,
                    help="override loss_weights -> (1-w, w) = (CE, Dice)")
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--overfit", action="store_true", help="overfit-one-batch gate")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--num-workers", type=int, default=0)
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    if args.epochs is not None:
        cfg.epochs = int(args.epochs)
    if args.early_stop_patience is not None:
        cfg.early_stop_patience = int(args.early_stop_patience)
    if args.lr is not None:
        cfg.lr = args.lr
    if args.dice_weight is not None:
        cfg.loss_weights = (1.0 - args.dice_weight, args.dice_weight)
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(run_dir)
    seed_everything(args.seed)
    device = get_device(args.device)
    logger.info("device=%s seed=%d config=%s epochs=%d patience=%d",
                device, args.seed, args.config, cfg.epochs, cfg.early_stop_patience)

    root = Path(cfg.data_root)
    stats = json.loads((root / "norm_stats.json").read_text())
    data_manifest = json.loads((root / "manifest.json").read_text())
    split_hash = hashlib.sha256((root / "manifest.json").read_bytes()).hexdigest()[:16]

    weights = class_weights_from_hist(
        data_manifest["class_histogram"]["train"], cfg.num_classes,
        cfg.class_weight_min, cfg.class_weight_max,
    )
    logger.info("class weights: %s", [round(v, 2) for v in weights.tolist()])

    train_ds = WorldCoverDataset(root, "train", norm_stats=stats, augment=True)
    val_ds = WorldCoverDataset(root, "val", norm_stats=stats)
    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=args.num_workers,
        worker_init_fn=make_worker_init_fn(args.seed), drop_last=False,
    )
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)

    model = build_model(cfg).to(device)
    loss_fn = stage2_loss(
        class_weights=weights.to(device), ignore_index=cfg.ignore_index,
        dice_weight=cfg.loss_weights[1], label_smoothing=cfg.label_smoothing,
        num_classes=cfg.num_classes,
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.lr, betas=tuple(cfg.betas), weight_decay=cfg.weight_decay,
    )

    def val_fn(m: torch.nn.Module) -> dict:
        return evaluate_stage2(m, val_loader, device, cfg.num_classes, cfg.ignore_index, INDEX_TO_NAME)

    manifest = build_manifest(
        module="stage2", seed=args.seed, config=asdict(cfg), band_order=BANDS,
        norm_stats=stats, label_map={str(k): v for k, v in INDEX_TO_NAME.items()},
        dataset="worldcover2020_s2l2a", split_manifest_hash=split_hash,
        class_weights=weights.tolist(),
    )

    if args.overfit:
        batch = next(iter(train_loader))
        images, targets = batch[0].to(device), batch[1].to(device)
        model.eval()
        with torch.no_grad():
            initial = float(loss_fn(model(images), targets))
        steps = args.max_steps or 100
        logger.info("overfit gate: 1 batch (%d patches), %d steps, initial loss %.4f",
                    images.shape[0], steps, initial)
        result = train(model, _repeat_batch(batch, steps), val_fn, loss_fn, optimizer, cfg,
                       device, run_dir, logger, manifest, max_steps=steps)
        model.eval()
        with torch.no_grad():
            final = float(loss_fn(model(images), targets))
        logger.info("overfit gate: loss %.4f -> %.4f (best val mIoU %.4f)",
                    initial, final, result.best_metric)
        return

    result = train(model, train_loader, val_fn, loss_fn, optimizer, cfg, device, run_dir,
                   logger, manifest, epochs=cfg.epochs)
    write_done_marker(
        run_dir, module="stage2", seed=args.seed, epochs_planned=cfg.epochs,
        best_epoch=result.best_epoch, best_metric=result.best_metric, metric_key="mIoU",
        epochs_run=len(result.history), stopped_early=result.stopped_early,
        git_sha=manifest.get("git_sha"),
    )
    logger.info("done: best epoch %d, best val mIoU %.4f, epochs_run=%d, early_stopped=%s",
                result.best_epoch, result.best_metric, len(result.history), result.stopped_early)


if __name__ == "__main__":
    main()
