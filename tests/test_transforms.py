"""Tests for preprocessing and dihedral augmentation."""

import torch

from scd.data.augmentation import apply_dihedral, random_dihedral
from scd.data.preprocessing import (
    mask_nodata,
    normalise,
    normalisation_stats,
    percentile_bounds,
    percentile_clip,
    to_reflectance,
)


def test_to_reflectance_pb04():
    dn = torch.tensor([1000.0, 2000.0, 11000.0])
    out = to_reflectance(dn)
    assert torch.allclose(out, torch.tensor([0.0, 0.1, 1.0]))


def test_to_reflectance_no_offset():
    dn = torch.tensor([0.0, 1000.0])
    assert torch.allclose(to_reflectance(dn, offset=0), torch.tensor([0.0, 0.1]))


def test_mask_nodata():
    dn = torch.tensor([0, 1000, 0, 500])
    assert mask_nodata(dn).tolist() == [True, False, True, False]


def test_normalise_zero_mean_unit_variance():
    x = torch.tensor([[[[0.0, 2.0], [4.0, 6.0]]]])  # [1, 1, 2, 2]
    mu, sigma = normalisation_stats(x)
    assert torch.allclose(mu, torch.tensor([3.0]))
    z = normalise(x, mu, sigma)
    assert torch.allclose(z.mean(), torch.tensor(0.0), atol=1e-5)
    assert torch.allclose(((z - z.mean()) ** 2).mean(), torch.tensor(1.0), atol=1e-5)


def test_percentile_bounds_and_clip():
    x = torch.arange(100, dtype=torch.float).reshape(1, 1, 10, 10)
    lo, hi = percentile_bounds(x, lo=0.0, hi=100.0)
    assert torch.allclose(lo, torch.tensor([0.0]))
    assert torch.allclose(hi, torch.tensor([99.0]))
    clipped = percentile_clip(x, lo, hi)
    assert clipped.min() >= 0 and clipped.max() <= 99


def test_dihedral_identity():
    t1 = torch.randn(3, 32, 32)
    assert torch.equal(apply_dihedral(t1, 0), t1)


def test_dihedral_preserves_shape_for_all_k():
    t1 = torch.randn(3, 32, 32)
    for k in range(8):
        assert apply_dihedral(t1, k).shape == t1.shape


def test_random_dihedral_consistent_and_seeded():
    t1 = torch.randn(1, 8, 8)
    t2 = torch.randn(1, 8, 8)
    mask = torch.randint(0, 2, (8, 8))

    gen1 = torch.Generator().manual_seed(7)
    gen2 = torch.Generator().manual_seed(7)
    a, b, m = random_dihedral(t1, t2, mask, generator=gen1)
    a2, b2, m2 = random_dihedral(t1, t2, mask, generator=gen2)

    assert m.dtype == mask.dtype  # integer labels preserved
    assert torch.equal(a, a2) and torch.equal(b, b2) and torch.equal(m, m2)
