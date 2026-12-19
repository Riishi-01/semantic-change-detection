"""Tests for tiling: padding, window grid coverage, Hann blending."""

import torch

from scd.data.tiling import crop_back, hann2d, pad_to_multiple, weighted_blend, window_starts


def test_pad_to_multiple_roundtrip():
    x = torch.randn(1, 4, 600, 600)
    padded, (oh, ow) = pad_to_multiple(x, multiple=16)
    assert padded.shape[-2] == 608
    assert padded.shape[-1] == 608
    assert crop_back(padded, (oh, ow)).shape == (1, 4, 600, 600)


def test_window_starts_covers_uniform():
    starts = window_starts(640, 256, 128)
    assert starts[0] == 0
    assert starts[-1] == 640 - 256
    assert all(0 <= s <= 640 - 256 for s in starts)
    assert all(b - a <= 128 for a, b in zip(starts, starts[1:]))


def test_window_starts_shifts_last_in_bounds():
    starts = window_starts(608, 256, 128)
    assert starts[0] == 0
    assert starts[-1] == 608 - 256  # 352, shifted in-bounds


def test_hann2d_shape_and_floor():
    w = hann2d(256)
    assert w.shape == (256, 256)
    assert w.min() > 0  # floor avoids zero-weight borders


def test_weighted_blend_recovers_constant():
    # A constant image blended from overlapping windows must be recovered exactly.
    c, h, w = 1, 640, 640
    starts = window_starts(h, 256, 128)
    window_tensors = [torch.ones(c, 256, 256) * 3.0 for _ in starts for _ in starts]
    out = weighted_blend(window_tensors, starts, starts, h, w, 256)
    assert out.shape == (c, h, w)
    assert torch.allclose(out, torch.full_like(out, 3.0), atol=1e-5)
