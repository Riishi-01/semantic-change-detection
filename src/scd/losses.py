"""Losses: combined BCE/Dice (Stage 1) and CE/Dice (Stage 2).

Losses take raw logits (no sigmoid/softmax in the model). Dice denominators are
computed in float32 to avoid fp16 underflow.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from .contracts import IGNORE_INDEX, NUM_CLASSES


def binary_soft_dice(logits: torch.Tensor, target: torch.Tensor, smooth: float = 1e-6) -> torch.Tensor:
    """Soft Dice over the positive class; ``IGNORE_INDEX`` pixels are skipped."""
    probs = logits.float().sigmoid()
    valid = target != IGNORE_INDEX
    t = (target * valid).float()
    p = probs * valid.float()
    inter = (p * t).sum()
    union = p.sum() + t.sum()
    return (2 * inter + smooth) / (union + smooth)


def multiclass_soft_dice(
    logits: torch.Tensor, target: torch.Tensor, num_classes: int, smooth: float = 1e-6
) -> torch.Tensor:
    """Macro soft Dice over classes present in the batch; ``IGNORE_INDEX`` skipped."""
    probs = logits.float().softmax(dim=1)  # [B, C, H, W]
    valid = target != IGNORE_INDEX
    t = target.clone()
    t[~valid] = 0
    onehot = F.one_hot(t, num_classes=num_classes).permute(0, 3, 1, 2).float()
    onehot = onehot * valid.unsqueeze(1).float()

    inter = (probs * onehot).sum(dim=(2, 3))  # [B, C]
    union = probs.sum(dim=(2, 3)) + onehot.sum(dim=(2, 3))  # [B, C]
    dice = (2 * inter + smooth) / (union + smooth)  # [B, C]

    present = onehot.sum(dim=(0, 2, 3)) > 0  # [C]
    if present.sum() == 0:
        return torch.zeros((), device=logits.device)
    return dice[:, present].mean()


def stage1_loss(pos_weight: float, dice_weight: float = 0.5):
    """``(1-w)*BCEWithLogits(pos_weight) + w*(1 - soft Dice)`` for binary change."""
    bce = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pos_weight))

    def _loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        if target.dim() == logits.dim() - 1:
            target = target.unsqueeze(1)
        ce = bce(logits.float(), target.float())
        dc = binary_soft_dice(logits, target)
        return (1 - dice_weight) * ce + dice_weight * (1 - dc)

    return _loss


def stage2_loss(
    class_weights: torch.Tensor | None = None,
    ignore_index: int = IGNORE_INDEX,
    dice_weight: float = 0.5,
    label_smoothing: float = 0.0,
    num_classes: int = NUM_CLASSES,
):
    """``(1-w)*CE(weighted, ignore) + w*(1 - macro soft Dice over present classes)``."""
    ce = torch.nn.CrossEntropyLoss(
        weight=class_weights, ignore_index=ignore_index, label_smoothing=label_smoothing
    )

    def _loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        ce_loss = ce(logits.float(), target.long())
        dc = multiclass_soft_dice(logits, target, num_classes)
        return (1 - dice_weight) * ce_loss + dice_weight * (1 - dc)

    return _loss
