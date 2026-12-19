#!/usr/bin/env python
"""Train Stage 1 (OSCD Siamese change U-Net) per docs/plan/01 and docs/plan/04.

City-grouped validation: fold f holds out cities ``sorted(regions)[f::3]``.

Usage:
    python scripts/train_stage1.py --config configs/stage1_oscd.yaml --fold 0 --run-dir runs/stage1/s0f0 --seed 0
    python scripts/train_stage1.py --config configs/stage1_oscd.yaml --fold 0 --run-dir runs/stage1/overfit --overfit --lr 1e-3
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
from scd.data.oscd_dataset import OscdCropDataset, OscdDataset, city_folds, oscd_norm_stats
from scd.evaluate import evaluate_stage1
from scd.logging_utils import setup_logging
from scd.losses import stage1_loss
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


def positive_weight(base: OscdDataset, regions: list[str], cap: float) -> float:
    pos = 0
    total = 0
    for r in regions:
        m = base.load_mask(r)
        pos += int(m.sum())
        total += int(m.size)
    neg = total - pos
    return float(min(neg / max(pos, 1), cap))


def _repeat_batch(batch, steps: int):
    class _Repeat:
        def __iter__(self):
            for _ in range(steps):
                yield batch

        def __len__(self):
            return steps

    return _Repeat()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/stage1_oscd.yaml")
    ap.add_argument("--run-dir", default="runs/stage1/run")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--fold", type=int, default=0, choices=[0, 1, 2])
    ap.add_argument("--epochs", type=int, default=None,
                    help="override config epochs (cosine schedule decays over this horizon)")
    ap.add_argument("--early-stop-patience", type=int, default=None,
                    help="override config early_stop_patience")
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--weight-decay", type=float, default=None)
    ap.add_argument("--dropout", type=float, default=None)
    ap.add_argument("--pos-weight-cap", type=float, default=None)
    ap.add_argument("--warmup-epochs", type=int, default=None)
    ap.add_argument("--dice-weight", type=float, default=None,
                    help="override loss_weights -> (1-w, w) = (BCE, Dice)")
    ap.add_argument("--radiometric-jitter", type=float, default=None,
                    help="per-date per-band gain/bias jitter in z-score space (e.g. 0.15)")
    ap.add_argument("--noise-std", type=float, default=None,
                    help="additive Gaussian noise std in z-score space (e.g. 0.05)")
    ap.add_argument("--positive-fraction", type=float, default=None)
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
    if args.weight_decay is not None:
        cfg.weight_decay = args.weight_decay
    if args.dropout is not None:
        cfg.dropout = args.dropout
    if args.pos_weight_cap is not None:
        cfg.pos_weight_cap = args.pos_weight_cap
    if args.warmup_epochs is not None:
        cfg.warmup_epochs = args.warmup_epochs
    if args.dice_weight is not None:
        cfg.loss_weights = (1.0 - args.dice_weight, args.dice_weight)
    if args.radiometric_jitter is not None:
        cfg.radiometric_jitter = args.radiometric_jitter
    if args.noise_std is not None:
        cfg.noise_std = args.noise_std
    if args.positive_fraction is not None:
        cfg.positive_fraction = args.positive_fraction
    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logging(run_dir)
    seed_everything(args.seed)
    device = get_device(args.device)
    logger.info("device=%s seed=%d fold=%d config=%s epochs=%d patience=%d", device, args.seed,
                args.fold, args.config, cfg.epochs, cfg.early_stop_patience)
    logger.info("hparams: lr=%.2e wd=%.2e dropout=%.2f loss=(%.2f, %.2f) pos_cap=%.1f warmup=%d jitter=%.2f noise=%.3f",
                cfg.lr, cfg.weight_decay, cfg.dropout, cfg.loss_weights[0], cfg.loss_weights[1],
                cfg.pos_weight_cap, cfg.warmup_epochs, cfg.radiometric_jitter, cfg.noise_std)

    full = OscdDataset(cfg.data_root, "train")
    folds = city_folds(full.regions, n_folds=3)
    val_regions = folds[args.fold]
    train_regions = [r for r in full.regions if r not in set(val_regions)]
    logger.info("fold %d: train=%s val=%s", args.fold, train_regions, val_regions)

    w = positive_weight(full, train_regions, cfg.pos_weight_cap)
    logger.info("pos_weight = %.3f (cap %.1f)", w, cfg.pos_weight_cap)

    stats = oscd_norm_stats(cfg.data_root, train_regions)
    logger.info("norm stats: mu=%s sigma=%s", [round(v, 4) for v in stats["mu"]], [round(v, 4) for v in stats["sigma"]])

    train_base = OscdDataset(cfg.data_root, "train", regions=train_regions)
    val_ds = OscdDataset(cfg.data_root, "train", regions=val_regions)
    crop_ds = OscdCropDataset(
        train_base, crops_per_epoch=cfg.crops_per_epoch, crop_size=cfg.tile_size,
        change_fraction_threshold=cfg.change_fraction_threshold,
        positive_fraction=cfg.positive_fraction, augment=True, norm_stats=stats,
        radiometric_jitter=cfg.radiometric_jitter, noise_std=cfg.noise_std,
    )
    train_loader = DataLoader(
        crop_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=args.num_workers,
        worker_init_fn=make_worker_init_fn(args.seed), drop_last=False,
    )

    model = build_model(cfg).to(device)
    loss_fn = stage1_loss(pos_weight=w, dice_weight=cfg.loss_weights[1])
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=tuple(cfg.betas),
                                  weight_decay=cfg.weight_decay)

    def val_fn(m: torch.nn.Module) -> dict:
        r = evaluate_stage1(m, val_ds, device, window=cfg.window_size, stride=cfg.stride, norm_stats=stats)
        return {
            "f1": r["f1"], "iou": r["iou"],
            "precision": r["precision"], "recall": r["recall"],
            "best_f1": r["best"]["f1"], "best_iou": r["best"]["iou"],
            "best_precision": r["best"]["precision"], "best_recall": r["best"]["recall"],
            "best_threshold": r["best"]["threshold"],
        }

    split_hash = hashlib.sha256(json.dumps({"train": train_regions, "val": val_regions}, sort_keys=True).encode()).hexdigest()[:16]
    manifest = build_manifest(
        module="stage1", seed=args.seed, config=asdict(cfg), band_order=BANDS,
        norm_stats=stats, label_map={"0": "unchanged", "1": "change"}, dataset="oscd",
        fold=args.fold, train_regions=train_regions, val_regions=val_regions,
        pos_weight=w, split_manifest_hash=split_hash,
    )

    if args.overfit:
        batch = next(iter(train_loader))
        t1, t2, targets = batch[0].to(device), batch[1].to(device), batch[2].to(device)
        model.eval()
        with torch.no_grad():
            initial = float(loss_fn(model(t1, t2), targets))
        steps = args.max_steps or 100
        logger.info("overfit gate: 1 batch (%d pairs), %d steps, initial loss %.4f",
                    t1.shape[0], steps, initial)
        result = train(model, _repeat_batch(batch, steps), val_fn, loss_fn, optimizer, cfg,
                       device, run_dir, logger, manifest, metric_key="iou", max_steps=steps)
        model.eval()
        with torch.no_grad():
            final = float(loss_fn(model(t1, t2), targets))
        logger.info("overfit gate: loss %.4f -> %.4f (best val IoU %.4f)", initial, final, result.best_metric)
        return

    result = train(model, train_loader, val_fn, loss_fn, optimizer, cfg, device, run_dir,
                   logger, manifest, metric_key="iou", epochs=cfg.epochs)
    write_done_marker(
        run_dir, module="stage1", seed=args.seed, fold=args.fold, epochs_planned=cfg.epochs,
        best_epoch=result.best_epoch, best_metric=result.best_metric, metric_key="iou",
        epochs_run=len(result.history), stopped_early=result.stopped_early,
        git_sha=manifest.get("git_sha"),
    )
    logger.info("done: best epoch %d, best val IoU %.4f (F1 %.4f), epochs_run=%d, early_stopped=%s",
                result.best_epoch, result.best_metric,
                result.history[result.best_epoch - 1].get("f1", float("nan")) if result.history else float("nan"),
                len(result.history), result.stopped_early)


if __name__ == "__main__":
    main()
