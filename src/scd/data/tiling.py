"""Sliding-window tiling and Hann-weighted blending (docs/plan/00 §5)."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..contracts import DOWNSAMPLE


def pad_to_multiple(
    x: torch.Tensor, multiple: int = DOWNSAMPLE, mode: str = "reflect"
) -> tuple[torch.Tensor, tuple[int, int]]:
    """Reflect-pad the last two dims to the next multiple of ``multiple``.

    Returns ``(padded, (orig_h, orig_w))``. Reflect padding must be smaller than the
    input size, which holds because we pad by less than ``multiple``.
    """
    h, w = x.shape[-2], x.shape[-1]
    pad_h = (multiple - h % multiple) % multiple
    pad_w = (multiple - w % multiple) % multiple
    if pad_h or pad_w:
        x = F.pad(x, (0, pad_w, 0, pad_h), mode=mode)
    return x, (h, w)


def crop_back(x: torch.Tensor, orig: tuple[int, int]) -> torch.Tensor:
    h, w = orig
    return x[..., :h, :w]


def window_starts(size: int, window: int = 256, stride: int = 128) -> list[int]:
    """Start positions covering ``[0, size)`` with ``window`` at ~``stride`` spacing.

    The last window is shifted in-bounds when a uniform stride would overshoot, so the
    result always satisfies ``starts[0] == 0`` and ``starts[-1] == size - window``.
    """
    if window > size:
        return [0]
    starts = list(range(0, size - window + 1, stride))
    if starts[-1] != size - window:
        starts.append(size - window)
    return starts


def hann2d(window: int = 256) -> torch.Tensor:
    """2D Hann window with a small floor so border weights are never exactly zero."""
    h1 = torch.hann_window(window) + 1e-3
    return h1[:, None] * h1[None, :]  # [window, window]


def weighted_blend(
    window_tensors: list[torch.Tensor],
    starts_h: list[int],
    starts_w: list[int],
    padded_h: int,
    padded_w: int,
    window: int = 256,
) -> torch.Tensor:
    """Hann-weighted blend of overlapping window predictions over the padded extent.

    ``window_tensors`` are ``[C, window, window]`` predictions in row-major order of the
    ``(starts_h, starts_w)`` grid. Returns ``[C, padded_h, padded_w]``. Normalising by
    the accumulated weight prevents zero-division at borders (Hann floor).
    """
    if not window_tensors:
        raise ValueError("window_tensors is empty")
    first = window_tensors[0]
    w2d = hann2d(window).to(device=first.device, dtype=first.dtype)
    acc = torch.zeros(first.shape[0], padded_h, padded_w, dtype=first.dtype, device=first.device)
    weights = torch.zeros(padded_h, padded_w, dtype=first.dtype, device=first.device)
    idx = 0
    for sh in starts_h:
        for sw in starts_w:
            pred = window_tensors[idx]
            idx += 1
            acc[:, sh : sh + window, sw : sw + window] += pred * w2d
            weights[sh : sh + window, sw : sw + window] += w2d
    return acc / weights.clamp_min(1e-6)
