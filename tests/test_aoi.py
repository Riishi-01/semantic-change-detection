"""Tests for AOI helpers (SCL masking, RGB preview) and state summary/review."""

import numpy as np
import pytest

from scd.data.aoi import SCL_BAD_CLASSES, rgb_preview, scl_bad_mask, tile_prefix
from scd.inference import state_summary, write_review_png


def test_tile_prefix():
    assert tile_prefix("32ULV") == "32/U/LV"
    assert tile_prefix("44QKE") == "44/Q/KE"
    with pytest.raises(ValueError):
        tile_prefix("32UL")


def test_scl_bad_mask():
    scl = np.arange(12, dtype=np.uint8)
    m = scl_bad_mask(scl)
    assert m.tolist() == [c in SCL_BAD_CLASSES for c in range(12)]


def test_rgb_preview():
    img = np.zeros((4, 8, 8), dtype=np.uint16)
    cols = np.arange(8)
    img[0] = 1000 + cols * 50
    img[1] = 2000 + cols * 50
    img[2] = 3000 + cols * 50
    img[3] = 4000 + cols * 50
    img[:, :2, :2] = 0  # nodata corner
    out = rgb_preview(img)
    assert out.shape == (8, 8, 3) and out.dtype == np.uint8
    assert out[:2, :2].sum() == 0
    assert out[4, 6, 0] > out[4, 3, 0]  # brighter towards the right


def test_state_summary():
    state = np.array([0, 0, 5, 5, 12, 255, 0, 0], dtype=np.uint8)
    s = state_summary(state, num_classes=11)
    assert s["nodata_frac"] == pytest.approx(1 / 8)
    assert s["unchanged_frac"] == pytest.approx(4 / 7)
    assert s["changed_frac"] == pytest.approx(3 / 7)
    assert s["ambiguous_frac_of_changed"] == pytest.approx(1 / 3)
    assert s["class_frac_of_changed"]["5"] == pytest.approx(2 / 3)


def test_write_review_png(tmp_path):
    t1 = np.full((4, 16, 16), 1000, dtype=np.uint16)
    t1[2] = 3000
    t2 = t1.copy()
    state = np.zeros((16, 16), dtype=np.uint8)
    state[4:8, 4:8] = 5
    state[0, 0] = 12
    state[15, 15] = 255
    p = tmp_path / "review.png"
    write_review_png(t1, t2, state, p, title="test")
    assert p.exists() and p.stat().st_size > 1000
