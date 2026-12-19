"""Stage-1 OOF evaluation / ensembling / test-time augmentation helpers.

Each ensemble member carries its own checkpoint ``norm_stats`` because OSCD fold models
were normalised with fold-specific statistics. Member probabilities are averaged
(probability-space ensemble), and optional dihedral TTA averages the 8 symmetry
transforms after inverting each transformed probability map.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np
import torch

from .data.augmentation import apply_dihedral
from .data.preprocessing import apply_normalisation
from .evaluate import tiled_probability_map


@dataclass
class Stage1Member:
    """One frozen Stage-1 checkpoint with its preprocessing stats."""

    name: str
    model: torch.nn.Module
    norm_stats: dict[str, Any]


def invert_dihedral(x: torch.Tensor, k: int) -> torch.Tensor:
    """Inverse of :func:`scd.data.augmentation.apply_dihedral` for ``k`` in 0..7."""
    k = int(k) % 8
    r = k % 4
    y = torch.rot90(x, -r, dims=(-2, -1)) if r else x
    if k >= 4:
        y = torch.flip(y, dims=(-1,))
    return y


@torch.no_grad()
def stage1_member_probs(
    member: Stage1Member,
    t1: torch.Tensor,
    t2: torch.Tensor,
    device: torch.device,
    *,
    window: int = 256,
    stride: int = 128,
    tta: bool = False,
) -> torch.Tensor:
    """Tiled Stage-1 change probabilities ``[1, H, W]`` for one member."""
    member.model.eval()
    t1n = apply_normalisation(t1.float(), member.norm_stats)
    t2n = apply_normalisation(t2.float(), member.norm_stats)

    def predict(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        if not tta:
            logits = member.model(a.unsqueeze(0).to(device), b.unsqueeze(0).to(device))
            return torch.sigmoid(logits[0]).cpu()
        acc: torch.Tensor | None = None
        for k in range(8):
            aa = apply_dihedral(a, k).unsqueeze(0).to(device)
            bb = apply_dihedral(b, k).unsqueeze(0).to(device)
            p = torch.sigmoid(member.model(aa, bb)[0]).cpu()
            p = invert_dihedral(p, k)
            acc = p if acc is None else acc + p
        return acc / 8.0

    return tiled_probability_map(predict, (t1n, t2n), window=window, stride=stride)


@torch.no_grad()
def stage1_ensemble_probs(
    members: Sequence[Stage1Member],
    t1: torch.Tensor,
    t2: torch.Tensor,
    device: torch.device,
    *,
    window: int = 256,
    stride: int = 128,
    tta: bool = False,
) -> torch.Tensor:
    """Average Stage-1 probabilities over members (and optional dihedral TTA)."""
    if not members:
        raise ValueError("stage1_ensemble_probs requires at least one member")
    acc: torch.Tensor | None = None
    for member in members:
        p = stage1_member_probs(member, t1, t2, device, window=window, stride=stride, tta=tta)
        acc = p if acc is None else acc + p
    return acc / float(len(members))


def best_threshold_row(rows: list[dict[str, Any]], key: str = "f1") -> dict[str, Any]:
    """Return the threshold-sweep row maximizing ``key`` (ties → lower threshold)."""
    return sorted(rows, key=lambda r: (-float(r.get(key, -1.0)), float(r["threshold"])))[0]


def binary_metrics_from_probs(
    probs: Sequence[torch.Tensor | np.ndarray],
    masks: Sequence[torch.Tensor | np.ndarray],
    threshold: float,
) -> dict[str, Any]:
    """Precision/recall/F1/IoU + confusion matrix at one threshold."""
    from .evaluate import _binary_metrics

    ps = [torch.as_tensor(p, dtype=torch.float32) for p in probs]
    ms = [torch.as_tensor(m, dtype=torch.long) for m in masks]
    row, cm = _binary_metrics(ps, ms, float(threshold))
    row["confusion"] = cm.tolist()
    return row
