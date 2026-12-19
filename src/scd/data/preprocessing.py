"""Deterministic per-sample preprocessing (no randomness).

Separate from augmentation (random) and tiling (spatial). All functions are pure and
operate on float tensors of shape ``[..., C, H, W]`` (channel is the third-from-last
dimension).
"""

from __future__ import annotations

import torch

from ..contracts import REFLECTANCE_OFFSET, REFLECTANCE_SCALE


def to_reflectance(
    dn: torch.Tensor,
    offset: int = REFLECTANCE_OFFSET,
    scale: int = REFLECTANCE_SCALE,
) -> torch.Tensor:
    """Convert L2A DN to surface reflectance.

    Processing baseline >= 04.00 uses ``(DN - 1000) / 10000``; older/MACCS products use
    ``offset=0`` (``DN / 10000``). The offset is detected per dataset in Phase 0.
    """
    return (dn.float() - offset) / scale


def mask_nodata(dn: torch.Tensor, nodata: int = 0) -> torch.Tensor:
    """Boolean mask of nodata pixels (``DN == 0`` by default, matched before conversion)."""
    return dn == nodata


def _channel_view(stat: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Reshape a ``[C]`` statistic to broadcast against ``[..., C, H, W]``."""
    shape = [1] * x.dim()
    shape[-3] = stat.shape[0]
    return stat.reshape(shape)


def normalisation_stats(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-band mean and population std over the whole tensor (train split only)."""
    if x.dim() == 3:
        x = x.unsqueeze(0)
    per_band = x.permute(1, 0, 2, 3).reshape(x.shape[1], -1)  # [C, N*H*W]
    mu = per_band.mean(dim=1)
    var = ((per_band - mu.unsqueeze(1)) ** 2).mean(dim=1)
    return mu, var.sqrt()


def percentile_bounds(
    x: torch.Tensor, lo: float = 0.1, hi: float = 99.9
) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-band ``lo``/``hi`` percentile bounds over all pixels (train split only)."""
    if x.dim() == 3:
        x = x.unsqueeze(0)
    per_band = x.permute(1, 0, 2, 3).reshape(x.shape[1], -1)  # [C, N*H*W]
    lo_v = torch.quantile(per_band, lo / 100.0, dim=1)
    hi_v = torch.quantile(per_band, hi / 100.0, dim=1)
    return lo_v, hi_v


def normalise(x: torch.Tensor, mu: torch.Tensor, sigma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Per-band ``(x - mu) / sigma`` using fixed stats."""
    return (x - _channel_view(mu, x)) / (_channel_view(sigma, x) + eps)


def percentile_clip(x: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """Clip to fixed per-band bounds."""
    return x.clamp(min=_channel_view(lo, x), max=_channel_view(hi, x))


def apply_normalisation(x: torch.Tensor, stats: dict) -> torch.Tensor:
    """Raw DN [C,H,W] -> reflectance -> clip -> z-score using a stats dict.

    ``stats`` carries ``reflectance: {offset, scale}``, ``clip_lo``, ``clip_hi``,
    ``mu`` and ``sigma`` (per band). Shared by both modules.
    """
    refl = stats.get("reflectance", {})
    y = to_reflectance(x, offset=float(refl.get("offset", 0)), scale=float(refl.get("scale", 10000)))
    lo = torch.as_tensor(stats["clip_lo"], dtype=y.dtype)
    hi = torch.as_tensor(stats["clip_hi"], dtype=y.dtype)
    mu = torch.as_tensor(stats["mu"], dtype=y.dtype)
    sigma = torch.as_tensor(stats["sigma"], dtype=y.dtype)
    return normalise(percentile_clip(y, lo, hi), mu, sigma)
