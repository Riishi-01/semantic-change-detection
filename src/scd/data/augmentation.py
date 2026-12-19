"""Random augmentation: the dihedral group only (identity, rotations, flips).

Applied identically to T1, T2 and mask. ``rot90``/``flip`` preserve integer label
values, which is equivalent to nearest-neighbour resampling for categorical masks.
"""

from __future__ import annotations

import torch


def apply_dihedral(x: torch.Tensor, k: int) -> torch.Tensor:
    """Apply one of the 8 dihedral transforms (``k`` in 0..7) to ``[..., H, W]``.

    ``k = 0..3`` are 0/90/180/270-degree rotations; ``k = 4..7`` add a horizontal flip.
    """
    k = int(k) % 8
    if k >= 4:
        x = torch.flip(x, dims=(-1,))
        k -= 4
    return torch.rot90(x, k, dims=(-2, -1))


def random_dihedral(
    t1: torch.Tensor,
    t2: torch.Tensor,
    mask: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply the same random dihedral transform to T1, T2 and mask."""
    k = torch.randint(0, 8, (1,), generator=generator).item()
    return apply_dihedral(t1, k), apply_dihedral(t2, k), apply_dihedral(mask, k)


def random_dihedral_single(
    image: torch.Tensor,
    mask: torch.Tensor,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Apply the same random dihedral transform to a single image and its mask."""
    k = torch.randint(0, 8, (1,), generator=generator).item()
    return apply_dihedral(image, k), apply_dihedral(mask, k)
