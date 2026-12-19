"""Tests for the Dynamic World 300 external-evaluation helpers and patch dataset."""

from __future__ import annotations

import numpy as np
import rasterio
import torch

from scd.data.preprocessing import apply_normalisation
from scd.eval_external import (
    DEFAULT_SELECT_BANDS,
    DW300_IGNORE_CODES,
    RAW_BANDS,
    SCL_BAD_CLASSES,
    DW300PatchDataset,
    apply_ignore_masks,
    band_indices,
    dw300_class_mapping,
    dw300_label_lut,
    remap_dw300_labels,
    resolve_scene_crops,
    to_training_dn,
)


def test_band_selection_matches_contract():
    assert list(DEFAULT_SELECT_BANDS) == ["B02", "B03", "B04", "B08"]
    assert band_indices(RAW_BANDS, DEFAULT_SELECT_BANDS) == [0, 1, 2, 6]
    assert band_indices(RAW_BANDS, ["B08", "B02"]) == [6, 0]


def test_label_lut_mapping_and_ignore():
    raw = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 255], dtype=np.uint8)
    out = remap_dw300_labels(raw)
    assert out.tolist() == [255, 7, 0, 2, 8, 3, 1, 4, 5, 6, 255, 255]
    lut = dw300_label_lut()
    assert len(lut) == 256 and int(lut[0]) == 255
    mapping = dw300_class_mapping()
    assert mapping[2]["original"] == "trees" and mapping[2]["worldcover_name"] == "tree_cover"
    assert mapping[1]["worldcover_name"] == "water"
    assert mapping[7]["worldcover_name"] == "built_up"
    assert set(DW300_IGNORE_CODES) == {0, 10}


def test_scene_crops_cover_510_scene():
    crops = resolve_scene_crops(510, 510, tile_size=256, offsets=(0, 254))
    assert crops == [(0, 0), (0, 254), (254, 0), (254, 254)]


def test_ignore_masks():
    label = np.array([[7, 7], [7, 255]], dtype=np.int64)
    scl = np.array([[4, 4], [9, 4]], dtype=np.uint8)  # 9 = cloud high probability
    img = np.array([[[1000, 1000], [0, 1000]]] * 4, dtype=np.uint16)  # image nodata at (1,0)
    out = apply_ignore_masks(label, scl, img, SCL_BAD_CLASSES)
    assert out[1, 0] == 255  # bad SCL (and zero image)
    assert out[1, 1] == 255  # label 255 preserved
    assert out[0, 0] == 7 and out[0, 1] == 7


def test_to_training_dn():
    raw = np.array([0, 5000, 10000], dtype=np.uint16)
    assert to_training_dn(raw, 0.0001, 0.0).tolist() == [0, 5000, 10000]
    assert to_training_dn(raw, 0.0001, -0.1).tolist() == [0, 4000, 9000]
    assert to_training_dn(np.array([500], dtype=np.uint16), 0.0001, -0.1).tolist() == [0]  # clipped


def _write_scene(root, size=16):
    d = root / "processed" / "test"
    for sub in ("image", "label", "scl"):
        (d / sub).mkdir(parents=True, exist_ok=True)
    img = np.zeros((9, size, size), dtype=np.uint16)
    for b in range(9):
        img[b] = 1000 + b * 500
    with rasterio.open(d / "image" / "a.tif", "w", driver="GTiff", height=size, width=size,
                       count=9, dtype="uint16") as ds:
        ds.write(img)
    label = np.full((size, size), 2, dtype=np.uint8)  # trees -> index 0
    label[0, 0] = 7  # built -> index 4
    label[0, 1] = 0  # nodata -> 255
    label[0, 2] = 10  # cloud -> 255
    with rasterio.open(d / "label" / "a.tif", "w", driver="GTiff", height=size, width=size,
                       count=1, dtype="uint8") as ds:
        ds.write(label, 1)
    scl = np.full((size, size), 4, dtype=np.uint8)
    scl[0, 3] = 9  # SCL bad -> ignore
    with rasterio.open(d / "scl" / "a.tif", "w", driver="GTiff", height=size, width=size,
                       count=1, dtype="uint8") as ds:
        ds.write(scl, 1)


def test_dw300_patch_dataset(tmp_path):
    _write_scene(tmp_path, size=16)
    rows = [{"image": "test/image/a.tif", "target": "test/label/a.tif", "scl": "test/scl/a.tif"}]
    stats = {"reflectance": {"offset": 0, "scale": 10000}, "clip_lo": [0.0] * 4, "clip_hi": [1.0] * 4,
             "mu": [0.2] * 4, "sigma": [0.1] *4}
    ds = DW300PatchDataset(
        tmp_path, rows, stats, tile_size=8, crop_offsets=(0, 8), scene_size=16,
    )
    assert len(ds) == 4
    x, y = ds[0]
    assert x.shape == (4, 8, 8) and x.dtype == torch.float32
    assert y.shape == (8, 8) and y.dtype == torch.int64
    # Selected bands are raw indices 0,1,2,6 -> DN 1000,1500,2000,4000.
    raw_sel = torch.tensor([1000.0, 1500.0, 2000.0, 4000.0]).reshape(4, 1, 1).expand(4, 8, 8).clone()
    expected = apply_normalisation(raw_sel, stats)
    assert torch.allclose(x, expected, atol=1e-5)
    # Label remap: trees -> 0, built -> 4, nodata/cloud/SCL-bad -> 255.
    assert y[1, 1].item() == 0
    assert y[0, 0].item() == 4
    assert y[0, 1].item() == 255
    assert y[0, 2].item() == 255
    assert y[0, 3].item() == 255
    # Four patches tile the 16x16 scene without overlap in this test geometry.
    x_last, y_last = ds[3]
    assert y_last[0, 0].item() == 0
    assert x_last.shape == (4, 8, 8)
