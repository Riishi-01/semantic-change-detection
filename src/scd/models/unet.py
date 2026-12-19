"""U-Net building blocks and a plain U-Net (Stage 2, docs/plan/02 §7)."""

from __future__ import annotations

import torch
from torch import nn


class ConvBlock(nn.Sequential):
    """Two ``(Conv3x3 + BN + ReLU)`` layers."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(
            nn.Conv2d(in_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )


class Down(nn.Sequential):
    """MaxPool (halves spatial size) followed by a ConvBlock."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__(nn.MaxPool2d(2), ConvBlock(in_channels, out_channels))


class Up(nn.Module):
    """Bilinear upsample + concat skip + ConvBlock."""

    def __init__(self, in_channels: int, skip_channels: int, out_channels: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False)
        self.conv = ConvBlock(in_channels + skip_channels, out_channels)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        return self.conv(torch.cat([x, skip], dim=1))


class Encoder(nn.Module):
    """Produces skip features ``[f0..fN]`` (shallow -> deep) and a bottleneck feature."""

    def __init__(
        self,
        in_channels: int,
        widths: tuple[int, ...],
        bottleneck: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.inc = ConvBlock(in_channels, widths[0])
        self.downs = nn.ModuleList(
            Down(widths[i], widths[i + 1]) for i in range(len(widths) - 1)
        )
        self.bottleneck = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity(),
            ConvBlock(widths[-1], bottleneck),
        )

    def forward(self, x: torch.Tensor) -> tuple[list[torch.Tensor], torch.Tensor]:
        skips: list[torch.Tensor] = []
        f = self.inc(x)
        skips.append(f)
        for down in self.downs:
            f = down(f)
            skips.append(f)
        return skips, self.bottleneck(f)


class Decoder(nn.Module):
    """Upsampling path. ``skip_widths`` are the skip channel counts, deepest first."""

    def __init__(
        self,
        bottleneck: int,
        skip_widths: tuple[int, ...],
        out_widths: tuple[int, ...],
    ) -> None:
        super().__init__()
        self.ups = nn.ModuleList()
        prev = bottleneck
        for skip_c, out_c in zip(skip_widths, out_widths):
            self.ups.append(Up(prev, skip_c, out_c))
            prev = out_c

    def forward(self, x: torch.Tensor, skips: list[torch.Tensor]) -> torch.Tensor:
        # ``skips`` must be ordered deepest first.
        for up, skip in zip(self.ups, skips):
            x = up(x, skip)
        return x


class UNet(nn.Module):
    """Plain U-Net for single-image segmentation (Stage 2)."""

    def __init__(
        self,
        in_channels: int = 4,
        num_classes: int = 8,
        widths: tuple[int, ...] = (64, 128, 256, 512),
        bottleneck: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.encoder = Encoder(in_channels, widths, bottleneck, dropout)
        self.decoder = Decoder(bottleneck, tuple(reversed(widths)), tuple(reversed(widths)))
        self.head = nn.Conv2d(widths[0], num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        skips, b = self.encoder(x)
        out = self.decoder(b, skips[::-1])
        return self.head(out)
