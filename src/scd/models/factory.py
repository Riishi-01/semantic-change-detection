"""Model factory: build the right module from a :class:`~scd.config.Config`."""

from __future__ import annotations

import torch.nn as nn

from ..config import Config
from .siamese_unet import SiameseUNet
from .unet import UNet


def build_model(config: Config) -> nn.Module:
    """Return a fresh model for ``config.module`` using its derived widths."""
    widths = config.derived_widths()
    bottleneck = config.derived_bottleneck()
    in_channels = len(config.bands)

    if config.module == "stage1":
        return SiameseUNet(
            in_channels=in_channels,
            num_classes=1,
            widths=widths,
            bottleneck=bottleneck,
            dropout=config.dropout,
        )
    if config.module == "stage2":
        return UNet(
            in_channels=in_channels,
            num_classes=config.num_classes,
            widths=widths,
            bottleneck=bottleneck,
            dropout=config.dropout,
        )
    raise ValueError(f"unknown module {config.module!r}")
