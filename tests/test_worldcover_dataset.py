"""Tests for the WorldCoverDataset loader and its train-only stats."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from scd.data.worldcover_dataset import WorldCoverDataset, compute_stats

REAL_ROOT = Path(__file__).resolve().parents[1] / "data" / "stage2_worldcover"


def _make_root(tmp_path: Path) -> Path:
    root = tmp_path / "ds"
    (root / "patches").mkdir(parents=True)
    patches = []
    # Two train patches with DN ~9000-11000 (reflectance ~0.9-1.1), mostly 10000.
    for i in range(2):
        img = np.full((4, 8, 8), 10000, dtype=np.uint16)
        img[0, 0, 0] = 9000 + i * 1000
        img[1, 0, 0] = 9000
        img[2, 0, 0] = 11000
        img[3, 0, 0] = 9500
        lab = np.zeros((8, 8), dtype=np.uint8)
        lab[0, 0] = 4
        lab[7, 7] = 255
        fname = f"train_{i}.npz"
        np.savez(root / "patches" / fname, image=img, label=lab)
        patches.append({"file": fname, "split": "train", "block": "b1"})
    # One val patch on a very different scale (20000 DN -> 2.0) to test train-only stats.
    img = np.full((4, 8, 8), 20000, dtype=np.uint16)
    np.savez(root / "patches" / "val_0.npz", image=img, label=np.ones((8, 8), dtype=np.uint8))
    patches.append({"file": "val_0.npz", "split": "val", "block": "b2"})

    manifest = {
        "bands": ["B2", "B3", "B4", "B8"],
        "reflectance": {"offset": 0, "scale": 10000},
        "num_classes": 11,
        "patches": patches,
    }
    (root / "manifest.json").write_text(json.dumps(manifest))
    return root


def test_split_filtering_and_tensor_contract(tmp_path):
    root = _make_root(tmp_path)
    ds = WorldCoverDataset(root, split="train")
    assert len(ds) == 2
    x, m = ds[0]
    assert x.shape == (4, 8, 8) and x.dtype == torch.float32
    assert m.shape == (8, 8) and m.dtype == torch.int64
    assert set(torch.unique(m).tolist()) <= set(range(11)) | {255}
    # 9000 DN / 10000 = 0.9 reflectance at [0, 0]
    assert torch.allclose(x[0, 0, 0], torch.tensor(0.9))


def test_norm_stats_standardise_output(tmp_path):
    root = _make_root(tmp_path)
    stats = compute_stats(root, "train")
    ds = WorldCoverDataset(root, split="train", norm_stats=stats)
    x, _ = ds[0]
    assert x.dtype == torch.float32
    assert torch.isfinite(x).all()


def test_stats_use_train_split_only(tmp_path):
    root = _make_root(tmp_path)
    stats = compute_stats(root, "train")
    # If the val patch (DN 20000 -> 2.0) leaked in, mu would be well above 1.2.
    assert stats["mu"][0] < 1.2
    assert stats["n_patches"] == 2


def test_augment_keeps_shapes_and_is_seeded(tmp_path):
    root = _make_root(tmp_path)
    g1 = torch.Generator().manual_seed(0)
    g2 = torch.Generator().manual_seed(0)
    ds1 = WorldCoverDataset(root, split="train", augment=True, generator=g1)
    ds2 = WorldCoverDataset(root, split="train", augment=True, generator=g2)
    x1, m1 = ds1[0]
    x2, m2 = ds2[0]
    assert x1.shape == x2.shape == (4, 8, 8)
    assert m1.dtype == torch.int64
    assert torch.equal(x1, x2) and torch.equal(m1, m2)


@pytest.mark.skipif(not (REAL_ROOT / "manifest.json").exists(), reason="real dataset not present")
def test_real_dataset_contract():
    manifest = json.loads((REAL_ROOT / "manifest.json").read_text())
    ds = WorldCoverDataset(REAL_ROOT, split="train")
    assert len(ds) == manifest["patch_counts"]["train"]
    x, m = ds[0]
    assert x.shape == (4, 256, 256) and x.dtype == torch.float32
    assert m.shape == (256, 256) and m.dtype == torch.int64
