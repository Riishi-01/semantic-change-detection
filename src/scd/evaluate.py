"""Evaluation: Stage-2 metrics and tiled sliding-window probability maps."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import torch

from .contracts import DOWNSAMPLE, IGNORE_INDEX, NUM_CLASSES
from .data.preprocessing import apply_normalisation
from .data.tiling import crop_back, pad_to_multiple, weighted_blend, window_starts
from .metrics import confusion_matrix, iou, per_class_iou, pixel_accuracy, precision_recall_f1


@torch.no_grad()
def evaluate_stage2(
    model: torch.nn.Module,
    loader: Any,
    device: torch.device,
    num_classes: int = NUM_CLASSES,
    ignore_index: int = IGNORE_INDEX,
    names: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Per-class IoU, mIoU (present classes and all), pixel accuracy, confusion matrix."""
    model.eval()
    cm = torch.zeros(num_classes, num_classes, dtype=torch.long)
    n = 0
    for images, targets in loader:
        images = images.to(device)
        logits = model(images)
        pred = logits.argmax(dim=1)
        cm += confusion_matrix(pred.cpu(), targets.cpu(), num_classes, ignore_index)
        n += targets.shape[0]

    pc = per_class_iou(cm)
    row_sums = cm.sum(dim=1).float()
    support = row_sums / (row_sums.sum() + 1e-9)
    present = row_sums > 0
    substantive = support >= 0.005  # >= 0.5% of labelled pixels
    result: dict[str, Any] = {
        "mIoU": float(pc[present].mean()) if present.any() else 0.0,
        "mIoU_all": float(pc.mean()),
        "mIoU_support_0.5pct": float(pc[substantive].mean()) if substantive.any() else 0.0,
        "pixel_acc": pixel_accuracy(cm),
        "n_patches": n,
        "support": {int(i): float(support[i]) for i in range(num_classes)},
        "per_class_iou": {int(i): float(pc[i]) for i in range(num_classes)},
        "present": present.tolist(),
        "substantive": substantive.tolist(),
        "confusion_matrix": cm.tolist(),
    }
    if names is not None:
        result["per_class_iou_named"] = {names.get(i, str(i)): float(pc[i]) for i in range(num_classes)}
    return result


@torch.no_grad()
def tiled_probability_map(
    predict_fn: Callable[..., torch.Tensor],
    arrays: torch.Tensor | Sequence[torch.Tensor],
    window: int = 256,
    stride: int = 128,
) -> torch.Tensor:
    """Sliding-window Hann-blended probability map for a full scene (or scene pair).

    ``arrays`` is a single ``[C,H,W]`` tensor (Stage 2) or a tuple of tensors (Stage 1
    pair). ``predict_fn`` receives each window tensor (or pair) and must return
    probabilities ``[K, window, window]`` (sigmoid or softmax already applied).
    Returns ``[K, H, W]`` cropped back to the original size.
    """
    if isinstance(arrays, torch.Tensor):
        arrays = (arrays,)
    padded: list[torch.Tensor] = []
    orig = None
    for a in arrays:
        p, orig = pad_to_multiple(a, multiple=DOWNSAMPLE, mode="reflect")
        padded.append(p)
    h, w = padded[0].shape[-2:]
    if window > min(h, w):
        raise ValueError(f"window {window} larger than padded scene {h}x{w}")
    starts_h = window_starts(h, window, stride)
    starts_w = window_starts(w, window, stride)

    windows: list[torch.Tensor] = []
    for r in starts_h:
        for c in starts_w:
            win_in = [p[..., r : r + window, c : c + window] for p in padded]
            windows.append(predict_fn(*win_in))
    blended = weighted_blend(windows, starts_h, starts_w, h, w, window)
    return crop_back(blended, orig)


@torch.no_grad()
def stage1_scene_probs(
    model: torch.nn.Module,
    t1: torch.Tensor,
    t2: torch.Tensor,
    device: torch.device,
    window: int = 256,
    stride: int = 128,
    norm_stats: dict | None = None,
) -> torch.Tensor:
    """Full-scene tiled change probability for one OSCD pair -> ``[1, H, W]``."""
    model.eval()
    if norm_stats is not None:
        t1 = apply_normalisation(t1, norm_stats)
        t2 = apply_normalisation(t2, norm_stats)

    def predict(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        logits = model(a.unsqueeze(0).to(device), b.unsqueeze(0).to(device))
        return torch.sigmoid(logits[0])

    return tiled_probability_map(predict, (t1, t2), window=window, stride=stride).cpu()


def _binary_metrics(probs: list[torch.Tensor], masks: list[torch.Tensor], threshold: float) -> tuple[dict, torch.Tensor]:
    cm = torch.zeros(2, 2, dtype=torch.long)
    for p, m in zip(probs, masks):
        pred = (p[0] >= threshold).to(torch.long)
        cm += confusion_matrix(pred, m, 2, ignore_index=None)
    precision, recall, f1 = precision_recall_f1(cm, positive=1)
    return {
        "threshold": float(threshold),
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "iou": iou(cm, positive=1),
    }, cm


def sweep_threshold(
    probs: list[torch.Tensor],
    masks: list[torch.Tensor],
    thresholds: Sequence[float] | None = None,
) -> tuple[list[dict], dict]:
    """Sweep thresholds on precomputed per-scene probabilities; return (rows, best-by-F1)."""
    if thresholds is None:
        thresholds = [round(0.1 + 0.1 * i, 2) for i in range(9)]  # 0.1 .. 0.9
    rows = [_binary_metrics(probs, masks, th)[0] for th in thresholds]
    best = max(rows, key=lambda r: r["f1"])
    return rows, best


@torch.no_grad()
def evaluate_stage1(
    model: torch.nn.Module,
    dataset: Any,
    device: torch.device,
    window: int = 256,
    stride: int = 128,
    thresholds: Sequence[float] | None = None,
    norm_stats: dict | None = None,
) -> dict[str, Any]:
    """Full-scene evaluation on a set of OSCD cities: threshold sweep + report at 0.5.

    Returns flat ``f1``/``iou`` at threshold 0.5 (for the training engine's early stop),
    the best sweep row, the sweep table and the confusion matrix at the best threshold.
    """
    probs, masks = [], []
    for i in range(len(dataset)):
        t1, t2, mask = dataset[i]
        probs.append(stage1_scene_probs(model, t1, t2, device, window, stride, norm_stats=norm_stats))
        masks.append(mask)
    rows, best = sweep_threshold(probs, masks, thresholds)
    at_half, cm_half = _binary_metrics(probs, masks, 0.5)
    at_best, cm_best = _binary_metrics(probs, masks, best["threshold"])
    return {
        "f1": at_half["f1"],
        "iou": at_half["iou"],
        "precision": at_half["precision"],
        "recall": at_half["recall"],
        "best": best,
        "at_0.5": at_half,
        "sweep": rows,
        "confusion_best": cm_best.tolist(),
    }
