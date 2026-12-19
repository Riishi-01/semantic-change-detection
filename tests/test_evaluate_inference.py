"""Tests for tiled evaluation, composition, and GeoTIFF output."""

import numpy as np
import rasterio
import torch
from rasterio.transform import from_origin

from scd.contracts import OutputCode
from scd.evaluate import sweep_threshold, tiled_probability_map
from scd.inference import compose, compose_pair_maps, write_class_raster


class _DummyStage1(torch.nn.Module):
    def forward(self, t1, t2):
        return torch.full((t1.shape[0], 1, *t1.shape[-2:]), 10.0)


class _DummyStage2(torch.nn.Module):
    def forward(self, x):
        out = torch.zeros(x.shape[0], 11, *x.shape[-2:])
        out[:, 0] = 10.0
        return out


def test_compose_pair_maps_smoke():
    t1 = torch.zeros(4, 256, 256)
    t2 = torch.zeros(4, 256, 256)
    stats = {"reflectance": {"offset": 0, "scale": 10000}, "clip_lo": [0] * 4, "clip_hi": [1] * 4,
             "mu": [0.5] * 4, "sigma": [0.1] * 4}
    out = compose_pair_maps(t1, t2, _DummyStage1(), _DummyStage2(), stats, stats, torch.device("cpu"))
    assert out["state"].shape == (256, 256)
    assert set(np.unique(out["state"]).tolist()) == {1}  # all changed -> class index 0 -> code 1


def test_compose_pair_maps_accepts_precomputed_stage1_prob():
    t1 = torch.zeros(4, 256, 256)
    t2 = torch.zeros(4, 256, 256)
    stats = {"reflectance": {"offset": 0, "scale": 10000}, "clip_lo": [0] * 4, "clip_hi": [1] * 4,
             "mu": [0.5] * 4, "sigma": [0.1] * 4}
    prob = torch.zeros(1, 256, 256)
    out = compose_pair_maps(t1, t2, None, _DummyStage2(), None, stats, torch.device("cpu"),
                            stage1_prob=prob)
    assert set(np.unique(out["state"]).tolist()) == {0}
    assert np.allclose(out["change_prob"], 0.0)
    prob2 = torch.ones(256, 256)
    out2 = compose_pair_maps(t1, t2, None, _DummyStage2(), None, stats, torch.device("cpu"),
                             stage1_prob=prob2)
    assert set(np.unique(out2["state"]).tolist()) == {1}


def test_sweep_threshold_finds_perfect_threshold():
    probs = [torch.tensor([[[0.1, 0.1, 0.9, 0.9]]])]  # [1, 1, 4]
    masks = [torch.tensor([[0, 0, 1, 1]])]
    rows, best = sweep_threshold(probs, masks, thresholds=[0.3, 0.5, 0.7])
    assert len(rows) == 3
    assert best["f1"] == 1.0 and best["iou"] == 1.0


def test_sweep_threshold_all_unchanged_baseline():
    probs = [torch.tensor([[[0.1, 0.1, 0.1, 0.1]]])]
    masks = [torch.tensor([[0, 0, 1, 1]])]
    rows, best = sweep_threshold(probs, masks, thresholds=[0.5])
    assert best["f1"] == 0.0 and best["recall"] == 0.0


def test_tiled_probability_map_single_image():
    img = torch.randn(4, 600, 600)

    def predict(x):  # [4, 256, 256] -> probs [2, 256, 256]
        return torch.ones(2, *x.shape[-2:])

    out = tiled_probability_map(predict, img, window=256, stride=128)
    assert out.shape == (2, 600, 600)
    assert torch.allclose(out, torch.ones_like(out), atol=1e-5)


def test_tiled_probability_map_pair():
    t1, t2 = torch.randn(4, 600, 600), torch.randn(4, 600, 600)

    def predict(a, b):
        return torch.ones(1, *a.shape[-2:]) * 0.5

    out = tiled_probability_map(predict, (t1, t2), window=256, stride=128)
    assert out.shape == (1, 600, 600)
    assert torch.allclose(out, torch.full_like(out, 0.5), atol=1e-5)


def test_compose_codes():
    mask = np.array([[0, 0, 1, 1], [1, 1, 0, 0]], dtype=bool)
    cls = np.zeros((2, 4), dtype=np.int64)
    cls[0, 2] = 4  # class index 4 (built-up) -> output code 5
    cls[0, 3] = 4
    cls[1, 0] = 4
    cls[1, 1] = 4
    conf = np.array([[0.9, 0.9, 0.9, 0.1], [0.9, 0.4, 0.9, 0.9]])
    out = compose(mask, cls, conf, cmin=0.5)
    assert out[0, 2] == 5
    assert out[0, 3] == int(OutputCode.AMBIGUOUS)
    assert out[1, 0] == 5
    assert out[1, 1] == int(OutputCode.AMBIGUOUS)
    assert out[0, 0] == int(OutputCode.UNCHANGED)
    assert out[1, 3] == 0


def test_compose_nodata_overrides():
    mask = np.array([[1, 1]])
    cls = np.array([[0, 0]])
    conf = np.array([[0.9, 0.9]])
    nodata = np.array([[False, True]])
    out = compose(mask, cls, conf, nodata=nodata)
    assert out.tolist() == [[1, 255]]


def test_write_class_raster_roundtrip(tmp_path):
    profile = {
        "driver": "GTiff", "height": 4, "width": 5, "count": 1, "dtype": "uint8",
        "crs": "EPSG:32632", "transform": from_origin(300000, 5500000, 10, 10),
    }
    arr = np.arange(20, dtype=np.uint8).reshape(4, 5)
    path = tmp_path / "out.tif"
    write_class_raster(path, arr, profile)
    with rasterio.open(path) as ds:
        assert ds.crs.to_string() == "EPSG:32632"
        assert ds.transform == profile["transform"]
        assert ds.width == 5 and ds.height == 4
        assert ds.nodata == 255
        assert ds.dtypes[0] == "uint8"
        assert (ds.read(1) == arr).all()
