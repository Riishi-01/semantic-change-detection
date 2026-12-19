"""Siamese U-Net for change detection (Stage 1, docs/plan/01 §6)."""

from __future__ import annotations

import torch
from torch import nn

from .unet import Decoder, Encoder


class SiameseUNet(nn.Module):
    """Shared encoder over (T1, T2) with concat-fused decoder; 1 change logit.

    The encoder weights are shared (the same ``Encoder`` is applied to both dates);
    concat fusion ``[fA; fB]`` keeps directionality (before -> after).
    """

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 1,
        widths: tuple[int, ...] = (32, 64, 128, 256),
        bottleneck: int = 512,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.encoder = Encoder(in_channels, widths, bottleneck, dropout)
        fused_skip_widths = tuple(2 * w for w in reversed(widths))
        self.decoder = Decoder(2 * bottleneck, fused_skip_widths, tuple(reversed(widths)))
        self.head = nn.Conv2d(widths[0], num_classes, 1)

    def forward(self, t1: torch.Tensor, t2: torch.Tensor) -> torch.Tensor:
        skips1, b1 = self.encoder(t1)
        skips2, b2 = self.encoder(t2)
        fused_skips = [torch.cat([a, b], dim=1) for a, b in zip(skips1, skips2)]
        fused_b = torch.cat([b1, b2], dim=1)
        out = self.decoder(fused_b, fused_skips[::-1])
        return self.head(out)
