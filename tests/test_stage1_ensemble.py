"""Tests for Stage-1 ensemble / TTA helpers."""

import torch

from scd.data.augmentation import apply_dihedral
from scd.stage1_ensemble import (
    Stage1Member,
    best_threshold_row,
    binary_metrics_from_probs,
    invert_dihedral,
    stage1_ensemble_probs,
)


def _stats():
    return {"reflectance": {"offset": 0, "scale": 10000}, "clip_lo": [0] * 4, "clip_hi": [1] * 4,
            "mu": [0.5] * 4, "sigma": [0.1] * 4}


class _ConstStage1(torch.nn.Module):
    def __init__(self, logit: float):
        super().__init__()
        self.logit = logit

    def forward(self, t1, t2):
        return torch.full((t1.shape[0], 1, *t1.shape[-2:]), self.logit)


def test_invert_dihedral_roundtrip():
    x = torch.arange(4 * 6 * 7, dtype=torch.float32).reshape(1, 4, 6, 7)
    for k in range(8):
        assert torch.equal(invert_dihedral(apply_dihedral(x, k), k), x)


def test_stage1_ensemble_averages_probabilities_with_tta():
    t1 = torch.zeros(4, 256, 256)
    t2 = torch.zeros(4, 256, 256)
    members = [
        Stage1Member("a", _ConstStage1(0.0), _stats()),
        Stage1Member("b", _ConstStage1(2.0), _stats()),
    ]
    expected = 0.5 * (torch.sigmoid(torch.tensor(0.0)).item() + torch.sigmoid(torch.tensor(2.0)).item())
    for tta in (False, True):
        out = stage1_ensemble_probs(members, t1, t2, torch.device("cpu"), window=256, stride=128, tta=tta)
        assert out.shape == (1, 256, 256)
        assert torch.allclose(out, torch.full_like(out, expected), atol=1e-5)


def test_best_threshold_and_binary_metrics():
    rows = [
        {"threshold": 0.3, "f1": 0.5, "iou": 0.33},
        {"threshold": 0.5, "f1": 0.5, "iou": 0.33},
        {"threshold": 0.7, "f1": 0.4, "iou": 0.25},
    ]
    assert best_threshold_row(rows, "f1")["threshold"] == 0.3  # ties -> lower threshold
    probs = [torch.tensor([[[0.9, 0.1, 0.8, 0.2]]])]
    masks = [torch.tensor([[1, 0, 1, 0]])]
    res = binary_metrics_from_probs(probs, masks, 0.5)
    assert res["f1"] == 1.0 and res["iou"] == 1.0
    assert res["confusion"] == [[2, 0], [0, 2]]
