"""Configuration: YAML files validated into a dataclass.

One ``Config`` type serves both stages and inference; stage-specific fields are simply
optional with stage-appropriate defaults. Validation fails fast and names the offending
key.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .contracts import BANDS, IGNORE_INDEX, N_BANDS, NUM_CLASSES, require_valid_size


@dataclass
class Config:
    """All knobs for a stage or the inference pipeline. See docs/plan/ for semantics."""

    module: str = "stage2"  # "stage1" | "stage2" | "inference"

    # --- data ---
    data_root: str = "data"
    bands: tuple[str, ...] = BANDS
    tile_size: int = 256
    ignore_index: int = IGNORE_INDEX
    num_classes: int = NUM_CLASSES

    # --- model ---
    base_width: int = 64
    encoder_widths: tuple[int, ...] = ()
    bottleneck: int = 0  # 0 -> derived from widths
    dropout: float = 0.1

    # --- training ---
    seeds: tuple[int, ...] = (0, 1, 2)
    epochs: int = 60
    batch_size: int = 16
    lr: float = 3e-4
    weight_decay: float = 1e-4
    betas: tuple[float, float] = (0.9, 0.999)
    warmup_epochs: int = 1
    grad_clip_norm: float = 1.0
    amp: bool = True
    amp_dtype: str = "float16"
    early_stop_patience: int = 15

    # --- loss ---
    loss_weights: tuple[float, float] = (0.5, 0.5)
    pos_weight_cap: float = 10.0  # stage1
    class_weight_min: float = 0.1  # stage2
    class_weight_max: float = 10.0  # stage2
    label_smoothing: float = 0.0  # stage2

    # --- sampling / augmentation (stage1) ---
    crops_per_epoch: int = 1024
    change_fraction_threshold: float = 0.005
    positive_fraction: float = 0.5
    radiometric_jitter: float = 0.0  # per-date per-band multiplicative gain/bias jitter (z-score space)
    noise_std: float = 0.0           # additive Gaussian noise std in z-score space

    # --- threshold / inference ---
    tau1: float = 0.5
    cmin: float = 0.5
    window_size: int = 256
    stride: int = 128

    @classmethod
    def from_yaml(cls, path: str | Path) -> "Config":
        raw = yaml.safe_load(Path(path).read_text())
        if not isinstance(raw, dict):
            raise ValueError(f"config {path} must be a mapping")
        # Coerce list values to tuples for tuple-typed fields.
        coerced = {k: (tuple(v) if isinstance(v, list) else v) for k, v in raw.items()}
        cfg = cls(**coerced)
        cfg.validate()
        return cfg

    def validate(self) -> None:
        if len(self.bands) != N_BANDS:
            raise ValueError(f"bands must be exactly {N_BANDS}; got {self.bands}")
        if self.bands != BANDS:
            raise ValueError(f"bands must be {BANDS} in order; got {self.bands}")
        require_valid_size(self.tile_size, self.tile_size)
        if self.window_size <= 0 or self.stride <= 0:
            raise ValueError("window_size and stride must be positive")
        if not 0.0 <= self.label_smoothing < 1.0:
            raise ValueError(f"label_smoothing must be in [0, 1); got {self.label_smoothing}")
        if self.num_classes < 1:
            raise ValueError("num_classes must be >= 1")

    def derived_widths(self) -> tuple[int, ...]:
        """Encoder widths for this module."""
        if self.encoder_widths:
            return tuple(self.encoder_widths)
        if self.module == "stage1":
            return (32, 64, 128, 256)
        return (64, 128, 256, 512)

    def derived_bottleneck(self) -> int:
        if self.bottleneck:
            return self.bottleneck
        return self.derived_widths()[-1] * 2
