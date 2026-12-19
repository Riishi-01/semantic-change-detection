"""Tests for AOI helpers (SCL masking, RGB preview) and state summary/review."""

import numpy as np
import pytest

from scd.data.aoi import (
    SCL_BAD_CLASSES,
    rgb_preview,
    scl_bad_mask,
    tile_prefix,
    window_from_lonlat,
)
from scd.inference import (
    change_mask_raster,
    class_code_raster,
    detailed_state_summary,
    mask_probability,
    state_summary,
    write_changed_pixels_csv,
    write_float_raster,
    write_review_png,
)


def test_tile_prefix():
    assert tile_prefix("32ULV") == "32/U/LV"
    assert tile_prefix("44QKE") == "44/Q/KE"
    with pytest.raises(ValueError):
        tile_prefix("32UL")


def test_window_from_lonlat_matches_44qke_grid():
    from rasterio.transform import from_origin

    transform = from_origin(199980.0, 2000040.0, 10.0, 10.0)
    win = window_from_lonlat(transform, "EPSG:32644", 78.42986378525518, 17.280074714144497,
                             512, 10980, 10980)
    assert (win["row"], win["col"]) == (8512, 2422)
    assert win["in_bounds"] is True

    big = window_from_lonlat(transform, "EPSG:32644", 78.4032963, 17.4522927, 1024, 10980, 10980)
    assert big["row"] % 2 == 0 and big["col"] % 2 == 0
    assert (big["col"], big["row"]) == (1908, 6344)

    out = window_from_lonlat(transform, "EPSG:32644", 200.0, 80.0, 512, 10980, 10980)
    assert out["in_bounds"] is False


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


def test_detailed_state_summary_with_from_to_and_transitions():
    state = np.zeros((4, 4), dtype=np.uint8)
    state[0, 0] = 1       # cropland -> tree_cover
    state[0, 1] = 5       # cropland -> built_up
    state[0, 2] = 12      # ambiguous
    state[0, 3] = 255     # nodata
    to_class = np.zeros((4, 4), dtype=np.int64)
    to_class[state >= 1] = 0
    to_class[0, 1] = 4
    from_class = np.zeros((4, 4), dtype=np.int64)
    from_class[0, 0] = 3
    from_class[0, 1] = 3
    from_class[0, 2] = 3
    from_conf = np.full((4, 4), 0.8, dtype=np.float32)
    to_conf = np.full((4, 4), 0.9, dtype=np.float32)
    to_conf[0, 2] = 0.2
    change_prob = np.full((4, 4), 0.1, dtype=np.float32)
    change_prob[0, :3] = 0.95
    mask = change_prob >= 0.5

    s = detailed_state_summary(
        state, change_prob=change_prob, mask=mask, to_class=to_class,
        to_confidence=to_conf, from_class=from_class, from_confidence=from_conf,
    )
    assert s["counts"]["confident_changed"] == 2
    assert s["counts"]["ambiguous"] == 1
    assert s["counts"]["nodata"] == 1
    assert s["counts"]["valid"] == 15
    assert s["counts"]["stage1_change"] == 3
    assert s["changed_frac"] == pytest.approx(3 / 15)
    assert s["unchanged_frac"] == pytest.approx(12 / 15)
    assert s["ambiguous_frac_of_changed"] == pytest.approx(1 / 3)
    assert s["areas_ha"]["confident_changed"] == pytest.approx(0.02)
    assert s["class_stats"]["to"]["tree_cover"]["pixels"] == 1
    assert s["class_stats"]["to"]["built_up"]["pixels"] == 1
    assert s["class_stats"]["from"]["cropland"]["pixels"] == 2
    assert s["class_stats"]["to"]["tree_cover"]["frac_of_confident_changed"] == pytest.approx(0.5)

    tr = s["transitions"]
    names = tr["classes"]
    assert names.index("cropland") == 3 and names.index("tree_cover") == 0
    assert tr["counts"][3][0] == 1 and tr["counts"][3][4] == 1
    assert len(tr["top"]) == 2
    assert {t["to"] for t in tr["top"]} == {"tree_cover", "built_up"}
    assert all(t["from"] == "cropland" for t in tr["top"])

    # Land-cover distribution covers all valid pixels (argmax map), not just changed.
    assert sum(v["pixels"] for v in s["landcover_stats"]["to"].values()) == 15
    assert s["confidence"]["to_changed"]["mean"] == pytest.approx(0.9)
    assert s["confidence"]["change_prob_changed"]["mean"] == pytest.approx(0.95)


def test_model_output_helpers_and_changed_pixels_csv(tmp_path):
    nodata = np.array([[False, True], [False, False]])
    probs = np.ones((11, 2, 2), dtype=np.float32) * 0.5
    masked = mask_probability(probs, nodata)
    assert masked[1, 0, 1] == -1.0 and masked[0, 0, 0] == 0.5
    idx = np.zeros((2, 2), dtype=np.int64)
    idx[1, 1] = 4
    codes = class_code_raster(idx, nodata)
    assert codes.tolist() == [[1, 255], [1, 5]]
    assert change_mask_raster(np.array([[True, True], [False, True]]), nodata).tolist() == [[1, 255], [0, 1]]

    path = tmp_path / "probs.tif"
    profile = {"crs": "EPSG:32632", "transform": None, "width": 2, "height": 2}
    write_float_raster(path, masked, profile, band_names=["tree_cover"] * 11)
    import rasterio

    with rasterio.open(path) as ds:
        assert ds.count == 11 and ds.dtypes[0] == "float32" and ds.nodata == -1.0
        assert ds.descriptions[0] == "tree_cover"

    state = np.array([[0, 1], [5, 255]], dtype=np.uint8)
    from_idx = np.array([[0, 3], [3, 0]], dtype=np.int64)
    csv_path = write_changed_pixels_csv(
        tmp_path / "changed.csv.gz", state, from_class=from_idx,
        to_confidence=np.full((2, 2), 0.9), change_prob=np.full((2, 2), 0.8),
    )
    import csv
    import gzip

    with gzip.open(csv_path, "rt") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 2
    assert rows[0]["from_class"] == "cropland" and rows[0]["to_class"] == "tree_cover"
    assert rows[1]["to_class"] == "built_up" and rows[1]["state"] == "5"
