"""Tests for the OSCD dataset loader (synthetic fixture + real data when present)."""

from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from scd.data.oscd_dataset import BAND_FILES, OscdCropDataset, OscdDataset, city_folds, oscd_norm_stats

REAL_ROOT = Path(__file__).resolve().parents[1] / "data" / "oscd"


def _make_root(tmp_path: Path) -> Path:
    root = tmp_path / "oscd"
    img = root / "Onera Satellite Change Detection dataset - Images"
    lab = root / "Onera Satellite Change Detection dataset - Train Labels"
    region = "cityx"
    for date in (1, 2):
        folder = img / region / f"imgs_{date}_rect"
        folder.mkdir(parents=True)
        for band_file in BAND_FILES.values():
            arr = np.full((32, 40), 1000 * date, dtype=np.uint16)  # date 1 -> 1000, date 2 -> 2000
            Image.fromarray(arr).save(folder / band_file)
    (lab / region / "cm").mkdir(parents=True)
    mask = np.zeros((32, 40), dtype=np.uint8)
    mask[:4, :4] = 255  # change
    Image.fromarray(mask).save(lab / region / "cm" / "cm.png")
    return root


def test_synthetic_shapes_dtypes_and_mask_mapping(tmp_path):
    root = _make_root(tmp_path)
    ds = OscdDataset(root, split="train")
    assert len(ds) == 1 and ds.regions == ["cityx"]
    t1, t2, mask = ds[0]
    assert t1.shape == (4, 32, 40) and t1.dtype == torch.float32
    assert t2.shape == (4, 32, 40)
    assert mask.shape == (32, 40) and mask.dtype == torch.int64
    assert set(torch.unique(mask).tolist()) == {0, 1}
    assert int(mask.sum()) == 16  # 4x4 changed pixels
    assert float(t1.mean()) == 1000.0 and float(t2.mean()) == 2000.0
    assert ds.change_fraction("cityx") == pytest.approx(16 / (32 * 40))


def test_invalid_split_raises(tmp_path):
    root = _make_root(tmp_path)
    with pytest.raises(ValueError):
        OscdDataset(root, split="val")


def _make_crop_root(tmp_path: Path) -> Path:
    root = tmp_path / "oscd_crop"
    img = root / "Onera Satellite Change Detection dataset - Images"
    lab = root / "Onera Satellite Change Detection dataset - Train Labels"
    region = "cityy"
    for date in (1, 2):
        folder = img / region / f"imgs_{date}_rect"
        folder.mkdir(parents=True)
        for band_file in BAND_FILES.values():
            Image.fromarray(np.full((40, 48), 1000 * date, dtype=np.uint16)).save(folder / band_file)
    (lab / region / "cm").mkdir(parents=True)
    mask = np.zeros((40, 48), dtype=np.uint8)
    mask[4:20, 4:20] = 255  # 16x16 change block
    Image.fromarray(mask).save(lab / region / "cm" / "cm.png")
    return root


def test_city_folds():
    regs = [f"c{i:02d}" for i in range(14)]
    folds = city_folds(regs, 3)
    assert sum(len(f) for f in folds) == 14
    assert sorted(r for f in folds for r in f) == sorted(regs)
    assert all(set(a).isdisjoint(set(b)) for i, a in enumerate(folds) for b in folds[i + 1:])


def test_crop_dataset_positive_sampling(tmp_path):
    root = _make_crop_root(tmp_path)
    base = OscdDataset(root, split="train")
    ds = OscdCropDataset(base, crops_per_epoch=5, crop_size=16,
                         change_fraction_threshold=0.005, positive_fraction=1.0, augment=False)
    for i in range(len(ds)):
        t1, t2, mask = ds[i]
        assert t1.shape == (4, 16, 16) and t2.shape == (4, 16, 16) and mask.shape == (16, 16)
        assert t1.dtype == torch.float32 and mask.dtype == torch.int64
        assert float(mask.float().mean()) > 0.005  # all crops are change-positive
    # random mode still returns valid crops; augmentation preserves shapes
    ds_rand = OscdCropDataset(base, crops_per_epoch=3, crop_size=16, positive_fraction=0.0, augment=True)
    t1, t2, mask = ds_rand[0]
    assert t1.shape == (4, 16, 16) and mask.dtype == torch.int64


@pytest.mark.skipif(not (REAL_ROOT / "Onera Satellite Change Detection dataset - Images").exists(),
                    reason="OSCD data not present")
def test_real_oscd_norm_stats():
    stats = oscd_norm_stats(REAL_ROOT, ["paris", "bercy"])
    assert len(stats["mu"]) == 4
    assert all(s > 0 for s in stats["sigma"])
    assert all(lo < hi for lo, hi in zip(stats["clip_lo"], stats["clip_hi"]))


@pytest.mark.skipif(not (REAL_ROOT / "Onera Satellite Change Detection dataset - Images").exists(),
                    reason="OSCD data not present")
def test_real_oscd_contract():
    for split, n in (("train", 14), ("test", 10)):
        ds = OscdDataset(REAL_ROOT, split=split)
        assert len(ds) == n
        t1, t2, mask = ds[0]
        assert t1.shape == t2.shape
        assert t1.shape[0] == 4 and t1.dtype == torch.float32
        assert mask.shape == t1.shape[1:] and mask.dtype == torch.int64
        assert set(torch.unique(mask).tolist()) <= {0, 1}
