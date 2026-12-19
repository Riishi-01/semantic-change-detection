"""Shared constants and fixed contracts for the v1 pipeline.

These are the code-level encoding of ``docs/plan/00_shared_contracts.md``. Only
constants and tiny pure helpers live here; nothing imports image math or models.
"""

from __future__ import annotations

from enum import IntEnum

# Band contract: exact order, both modules (10 m Sentinel-2 L2A).
BANDS: tuple[str, ...] = ("B2", "B3", "B4", "B8")
N_BANDS: int = len(BANDS)

# Sentinel-2 band names as used by TorchGeo's OSCD loader (leading zeros).
TORCHGEO_BANDS: tuple[str, ...] = ("B02", "B03", "B04", "B08")

# Label / output contract.
IGNORE_INDEX: int = 255
NUM_CLASSES: int = 11  # Stage 2 semantic classes (output codes 1..11)


class OutputCode(IntEnum):
    """State codes of the composed raster (classes 1..NUM_CLASSES are dynamic)."""

    UNCHANGED = 0
    # 12 (not 9): WorldCover wetland maps to output code 9, which would collide.
    AMBIGUOUS = 12
    NODATA = 255


# Tiling / architecture contract.
TILE_SIZE: int = 256
N_POOLING_STAGES: int = 4
DOWNSAMPLE: int = 2**N_POOLING_STAGES  # 16

# Reflectance conversion (L2A processing baseline >= 04.00). Older/MACCS products
# use offset=0. The offset is detected per dataset in Phase 0.
REFLECTANCE_OFFSET: int = 1000
REFLECTANCE_SCALE: int = 10000


def is_valid_size(size: int, downsample: int = DOWNSAMPLE) -> bool:
    """True iff ``size`` is a multiple of the U-Net downsample factor (2**n)."""
    return size % downsample == 0


def require_valid_size(h: int, w: int) -> None:
    """Raise if (h, w) violates the 2**n rule (docs/plan/00 §4)."""
    if not (is_valid_size(h) and is_valid_size(w)):
        raise ValueError(
            f"spatial size ({h}, {w}) must be a multiple of {DOWNSAMPLE} "
            f"({N_POOLING_STAGES} pooling stages); reflect-pad to the next multiple."
        )
