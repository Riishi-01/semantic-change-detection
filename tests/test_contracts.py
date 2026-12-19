"""Tests for the fixed contracts."""

import pytest

from scd.contracts import (
    BANDS,
    DOWNSAMPLE,
    IGNORE_INDEX,
    N_BANDS,
    NUM_CLASSES,
    OutputCode,
    is_valid_size,
    require_valid_size,
)


def test_bands_order():
    assert BANDS == ("B2", "B3", "B4", "B8")
    assert N_BANDS == 4


def test_output_codes():
    assert OutputCode.UNCHANGED == 0
    assert OutputCode.AMBIGUOUS == 12  # moved from 9 to avoid the wetland-class collision
    assert OutputCode.NODATA == 255
    assert IGNORE_INDEX == 255
    assert NUM_CLASSES == 11


def test_downsamples():
    assert DOWNSAMPLE == 16


def test_valid_sizes():
    for size in (256, 512, 320, 384, 608, 640):
        assert is_valid_size(size)


def test_invalid_sizes():
    for size in (225, 300, 600, 10980):
        assert not is_valid_size(size)


def test_require_valid_size_raises():
    with pytest.raises(ValueError):
        require_valid_size(300, 300)
    require_valid_size(256, 256)  # no raise
