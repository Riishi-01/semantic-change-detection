"""Tests for the WorldCover code -> index mapping contract."""

import numpy as np

from scd.data.worldcover_labels import CODE_TO_INDEX, to_index


def test_mapping_all_codes():
    codes = np.array([0, 10, 20, 30, 40, 50, 60, 70, 80, 90, 95, 100, 42], dtype=np.uint8)
    idx = to_index(codes)
    assert idx.tolist() == [255, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 255]


def test_code_to_index_is_sorted():
    assert sorted(CODE_TO_INDEX) == list(CODE_TO_INDEX)
    assert set(CODE_TO_INDEX.values()) == set(range(11))
