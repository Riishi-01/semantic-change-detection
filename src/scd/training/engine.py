"""Generic training engine: one loop for both stages (docs/plan/04).

Handles: AMP (fp16 + GradScaler on CUDA/MPS), warmup + cosine LR, gradient clipping,
validation hook, best-checkpoint selection and early stopping.

Stage-specific behaviour comes from arguments:
  - ``loss_fn(logits, targets)``        (stage 1 or stage 2)
  - ``val_fn(model) -> dict``           returns metrics; the primary one is ``metric_key``
  - the data loader may yield ``(image, mask)`` or ``((t1, t2), mask)``
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import torch
from torch.utils.data import DataLoader

from .checkpoint import save_checkpoint, save_manifest
from .monitor import append_history, plot_curves


@dataclass
class TrainResult:
    best_epoch: int
    best_metric: float
    history: list[dict[str, Any]] = field(default_factory=list)
    stopped_early: bool = False


def make_warmup_cosine(
    optimizer: torch.optim.Optimizer,
    warmup_steps: int,
    total_steps: int,
    min_lr: float = 1e-6,
) -> torch.optim.lr_scheduler.LambdaLR:
    """Linear warmup then cosine decay to ``min_lr`` (absolute)."""
    base_lr = optimizer.param_groups[0]["lr"]
    floor = min(1.0, min_lr / base_lr) if base_lr > 0 else 0.0

    def lr_lambda(step: int) -> float:
        if warmup_steps > 0 and step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        return floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * progress))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _forward(model: torch.nn.Module, images: Any, device: torch.device) -> torch.Tensor:
    if isinstance(images, (tuple, list)):
        return model(*[x.to(device, non_blocking=True) for x in images])
    return model(images.to(device, non_blocking=True))


def train(
    model: torch.nn.Module,
    train_loader: DataLoader,
    val_fn: Callable[[torch.nn.Module], dict[str, Any]],
    loss_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
    optimizer: torch.optim.Optimizer,
    config: Any,
    device: torch.device,
    run_dir: str | Path,
    logger: Any,
    manifest: dict[str, Any],
    *,
    metric_key: str = "mIoU",
    epochs: int | None = None,
    steps_per_epoch: int | None = None,
    max_steps: int | None = None,
) -> TrainResult:
    """Run the training loop and save the best checkpoint.

    ``max_steps`` overrides the epoch loop (used for the overfit-one-batch gate):
    it runs for a single epoch of at most ``max_steps`` batches.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(device)
    device_type = device.type
    epochs = int(epochs or config.epochs)
    steps_per_epoch = int(steps_per_epoch or (max_steps or len(train_loader)))
    n_epochs = 1 if max_steps else epochs
    total_steps = steps_per_epoch if max_steps else epochs * steps_per_epoch
    warmup_steps = 0 if max_steps else int(config.warmup_epochs) * steps_per_epoch

    use_amp = bool(config.amp) and device_type in ("cuda", "mps")
    amp_dtype = torch.bfloat16 if "bfloat16" in str(config.amp_dtype) else torch.float16
    scaler = torch.amp.GradScaler(device_type, enabled=use_amp)
    # The overfit gate (max_steps) uses constant LR; full runs use warmup + cosine.
    scheduler = None if max_steps is not None else make_warmup_cosine(optimizer, warmup_steps, total_steps)

    best_metric = float("-inf")
    best_epoch = -1
    patience = 0
    history: list[dict[str, Any]] = []
    stopped_early = False

    for epoch in range(1, n_epochs + 1):
        epoch_start = time.perf_counter()
        model.train()
        running_loss = 0.0
        n_batches = 0

        for step, batch in enumerate(train_loader):
            if max_steps is not None and step >= max_steps:
                break
            if len(batch) == 3:  # Stage 1: (t1, t2, mask)
                images, targets = (batch[0], batch[1]), batch[2]
            else:               # Stage 2: (image, mask)
                images, targets = batch
            targets = targets.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device_type, dtype=amp_dtype, enabled=use_amp):
                logits = _forward(model, images, device)
                loss = loss_fn(logits, targets)
            if not torch.isfinite(loss):
                logger.warning("non-finite loss at epoch %d step %d; skipping", epoch, step)
                continue
            scaler.scale(loss).backward()
            if config.grad_clip_norm and config.grad_clip_norm > 0:
                if use_amp:
                    scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), config.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None:
                scheduler.step()
            running_loss += float(loss.detach())
            n_batches += 1

        train_loss = running_loss / max(1, n_batches)
        metrics = val_fn(model)
        metric = float(metrics.get(metric_key, float("nan")))
        lr_now = optimizer.param_groups[0]["lr"]
        epoch_sec = time.perf_counter() - epoch_start
        entry = {"epoch": epoch, "train_loss": train_loss, "lr": lr_now,
                 "epoch_sec": round(epoch_sec, 3), **metrics}
        history.append(entry)
        try:
            append_history(run_dir / "history.jsonl", entry)
            plot_curves(history, run_dir / "curves.png", title=str(manifest.get("module", "")))
        except Exception as exc:  # plotting must never abort training
            logger.warning("monitoring update failed: %s", exc)
        logger.info(
            "epoch %d/%d | train_loss %.4f | %s | lr %.2e",
            epoch, n_epochs, train_loss,
            " | ".join(f"{k} {v:.4f}" for k, v in metrics.items() if isinstance(v, (int, float))),
            lr_now,
        )

        if metric > best_metric + 1e-9:
            best_metric = metric
            best_epoch = epoch
            patience = 0
            ckpt_manifest = {**manifest, "epoch": epoch, "metric": {metric_key: metric}, "history": history}
            save_checkpoint(run_dir / "ckpt_best.pt", epoch=epoch, model=model,
                            optimizer=optimizer, manifest=ckpt_manifest)
            save_manifest(run_dir / "manifest.json", ckpt_manifest)
        else:
            patience += 1
            if patience >= int(config.early_stop_patience):
                logger.info("early stop at epoch %d (patience %d)", epoch, config.early_stop_patience)
                stopped_early = True
                break

        if max_steps is not None:
            break

    return TrainResult(best_epoch=best_epoch, best_metric=best_metric, history=history,
                       stopped_early=stopped_early)
