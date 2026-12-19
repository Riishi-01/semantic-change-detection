"""Evaluation metrics derived from a confusion matrix (torch).

Binary change metrics (precision/recall/F1/IoU) and multi-class per-class IoU / mIoU /
pixel accuracy. The ignore index is excluded before accumulating.
"""

from __future__ import annotations

import torch

from .contracts import IGNORE_INDEX


def confusion_matrix(
    pred: torch.Tensor,
    target: torch.Tensor,
    num_classes: int,
    ignore_index: int = IGNORE_INDEX,
) -> torch.Tensor:
    """Return ``[num_classes, num_classes]``; row = target, col = prediction."""
    pred = pred.reshape(-1).cpu()
    target = target.reshape(-1).cpu()
    if ignore_index is not None:
        valid = target != ignore_index
        pred = pred[valid]
        target = target[valid]
    idx = target.long() * num_classes + pred.long()
    return torch.bincount(idx, minlength=num_classes * num_classes).reshape(num_classes, num_classes)


def precision_recall_f1(cm: torch.Tensor, positive: int = 1) -> tuple[float, float, float]:
    tp = cm[positive, positive].float()
    fp = cm[:, positive].sum().float() - tp
    fn = cm[positive, :].sum().float() - tp
    precision = tp / (tp + fp + 1e-9)
    recall = tp / (tp + fn + 1e-9)
    f1 = 2 * precision * recall / (precision + recall + 1e-9)
    return float(precision), float(recall), float(f1)


def iou(cm: torch.Tensor, positive: int = 1) -> float:
    tp = cm[positive, positive].float()
    fp = cm[:, positive].sum().float() - tp
    fn = cm[positive, :].sum().float() - tp
    return float(tp / (tp + fp + fn + 1e-9))


def per_class_iou(cm: torch.Tensor) -> torch.Tensor:
    diag = cm.diagonal().float()
    union = cm.sum(dim=0) + cm.sum(dim=1) - diag
    return diag / (union + 1e-9)


def mean_iou(cm: torch.Tensor, present: torch.Tensor | None = None) -> float:
    pc = per_class_iou(cm)
    if present is not None:
        pc = pc[present]
    return float(pc.mean())


def pixel_accuracy(cm: torch.Tensor) -> float:
    return float(cm.diagonal().sum() / (cm.sum() + 1e-9))


def change_metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    """Binary change metrics; class 1 = change."""
    cm = confusion_matrix(pred, target, num_classes=2, ignore_index=IGNORE_INDEX)
    p, r, f1 = precision_recall_f1(cm, positive=1)
    return {"precision": p, "recall": r, "f1": f1, "iou": iou(cm, positive=1)}
