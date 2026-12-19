"""Tests for config loading and validation."""

import pytest

from scd.config import Config
from scd.contracts import BANDS


def test_from_yaml_roundtrip(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("module: stage2\nnum_classes: 11\nbands: [B2, B3, B4, B8]\ntile_size: 256\n")
    cfg = Config.from_yaml(p)
    assert cfg.module == "stage2"
    assert cfg.num_classes == 11
    assert cfg.bands == BANDS


def test_bad_band_order_raises(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("bands: [B4, B3, B2, B8]\n")
    with pytest.raises(ValueError):
        Config.from_yaml(p)


def test_bad_tile_size_raises(tmp_path):
    p = tmp_path / "c.yaml"
    p.write_text("bands: [B2, B3, B4, B8]\ntile_size: 300\n")
    with pytest.raises(ValueError):
        Config.from_yaml(p)


def test_derived_widths():
    assert Config(module="stage1").derived_widths() == (32, 64, 128, 256)
    assert Config(module="stage1").derived_bottleneck() == 512
    assert Config(module="stage2").derived_widths() == (64, 128, 256, 512)
    assert Config(module="stage2").derived_bottleneck() == 1024
