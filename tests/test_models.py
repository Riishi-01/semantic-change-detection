"""Tests for models: shapes, param counts, directionality, and the 2**n rule."""

import pytest
import torch

from scd.config import Config
from scd.models.factory import build_model


def _count(model) -> int:
    return sum(p.numel() for p in model.parameters())


def test_stage2_shape_and_params():
    model = build_model(Config(module="stage2", num_classes=11)).eval()
    assert 25e6 < _count(model) < 40e6
    with torch.no_grad():
        out = model(torch.randn(1, 4, 256, 256))
    assert out.shape == (1, 11, 256, 256)


def test_stage1_shape_and_params():
    model = build_model(Config(module="stage1")).eval()
    assert 5e6 < _count(model) < 15e6
    with torch.no_grad():
        out = model(torch.randn(1, 4, 256, 256), torch.randn(1, 4, 256, 256))
    assert out.shape == (1, 1, 256, 256)


def test_stage1_directional():
    # Concat fusion keeps direction: swapped dates give a different result.
    model = build_model(Config(module="stage1")).eval()
    t1 = torch.randn(1, 4, 64, 64)
    t2 = torch.randn(1, 4, 64, 64)
    with torch.no_grad():
        ab = model(t1, t2)
        ba = model(t2, t1)
    assert not torch.allclose(ab, ba)


def test_2n_violation_raises():
    model = build_model(Config(module="stage2", num_classes=11)).eval()
    with pytest.raises(RuntimeError):
        with torch.no_grad():
            model(torch.randn(1, 4, 300, 300))
