"""Stage-1 dataset: OSCD change pairs (Daudt et al., 2018).

Layout (after ``scripts/fetch_oscd.py``):

    data/oscd/Onera Satellite Change Detection dataset - Images/<region>/imgs_{1,2}_rect/B*.tif
    data/oscd/Onera Satellite Change Detection dataset - {Train,Test} Labels/<region>/cm/cm.png

Each item is ``(t1, t2, mask)``:
  - ``t1``/``t2``: float32 ``[4, H, W]`` raw DN for ``[B2, B3, B4, B8]``
  - ``mask``: int64 ``[H, W]`` in ``{0, 1}`` (raw PNG is 0/255; 255 = change -> 1).
    OSCD has no ignore class.
Sizes vary by region (~600-1000 px), so tiling/padding is applied downstream.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

from ..contracts import BANDS
from .augmentation import random_dihedral
from .preprocessing import apply_normalisation

# Contract band name -> OSCD file name.
BAND_FILES: dict[str, str] = {"B2": "B02.tif", "B3": "B03.tif", "B4": "B04.tif", "B8": "B08.tif"}


class OscdDataset(Dataset):
    """OSCD pairs for one split (``train`` = 14 cities, ``test`` = 10 cities)."""

    def __init__(self, root: str | Path = "data/oscd", split: str = "train",
                 bands: tuple[str, ...] = BANDS, regions: Sequence[str] | None = None) -> None:
        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test'; got {split!r}")
        self.root = Path(root)
        self.split = split
        self.bands = tuple(bands)
        self.images_root = self.root / "Onera Satellite Change Detection dataset - Images"
        self.labels_root = self.root / f"Onera Satellite Change Detection dataset - {split.capitalize()} Labels"
        if not self.labels_root.is_dir():
            raise FileNotFoundError(f"OSCD split {split!r} not found at {self.labels_root}; run scripts/fetch_oscd.py")
        all_regions = sorted(p.name for p in self.labels_root.iterdir() if p.is_dir())
        if regions is not None:
            keep = set(regions)
            all_regions = [r for r in all_regions if r in keep]
        self.regions: list[str] = all_regions

    def __len__(self) -> int:
        return len(self.regions)

    def _load_image(self, region: str, date: int, dtype: np.dtype = np.float32) -> np.ndarray:
        folder = self.images_root / region / f"imgs_{date}_rect"
        chans = [np.array(Image.open(folder / BAND_FILES[b])) for b in self.bands]
        return np.stack(chans, axis=0).astype(dtype)  # [4, H, W] DN

    def load_mask(self, region: str) -> np.ndarray:
        png = self.labels_root / region / "cm" / "cm.png"
        raw = np.array(Image.open(png).convert("L"))
        return (raw > 0).astype(np.int64)  # 0/255 -> 0/1

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        region = self.regions[idx]
        t1 = self._load_image(region, 1)
        t2 = self._load_image(region, 2)
        mask = self.load_mask(region)
        if t1.shape != t2.shape or t1.shape[1:] != mask.shape:
            raise ValueError(f"shape mismatch for {region}: {t1.shape} {t2.shape} {mask.shape}")
        return torch.from_numpy(t1), torch.from_numpy(t2), torch.from_numpy(mask)

    def change_fraction(self, region: str) -> float:
        return float(self.load_mask(region).mean())


def city_folds(regions: Sequence[str], n_folds: int = 3) -> list[list[str]]:
    """Leave-cities-out folds: fold f validates on ``sorted(regions)[f::n_folds]``."""
    regions = sorted(regions)
    return [regions[i::n_folds] for i in range(n_folds)]


def oscd_norm_stats(
    root: str | Path,
    regions: Sequence[str],
    bands: tuple[str, ...] = BANDS,
    offset: float = 0.0,
    scale: float = 10000.0,
) -> dict:
    """Per-band clip bounds (0.1/99.9) + mu/sigma on clipped reflectance, over ``regions``.

    OSCD 2015-2019 L2A -> offset 0 (DN/10000). Use only the training cities of the fold.
    """
    ds = OscdDataset(root, "train", bands=bands, regions=regions)
    n_bands = len(bands)
    hist = np.zeros((n_bands, 65536), dtype=np.int64)
    for region in ds.regions:
        for date in (1, 2):
            arr = ds._load_image(region, date, dtype=np.uint16)
            valid = (arr > 0).all(axis=0)
            for b in range(n_bands):
                vals = arr[b][valid].ravel().astype(np.int64)
                hist[b] += np.bincount(vals, minlength=65536)
    dn = np.arange(65536, dtype=np.float64)
    clip_lo, clip_hi, mu, sigma = [], [], [], []
    for b in range(n_bands):
        cum = np.cumsum(hist[b])
        total = cum[-1]
        i_lo = int(np.searchsorted(cum, 0.001 * total))
        i_hi = int(np.searchsorted(cum, 0.999 * total))
        clip_lo.append(float((i_lo - offset) / scale))
        clip_hi.append(float((i_hi - offset) / scale))
        counts = hist[b, i_lo : i_hi + 1].astype(np.float64)
        values = (dn[i_lo : i_hi + 1] - offset) / scale
        weight = counts.sum()
        mean = float((counts * values).sum() / weight)
        var = float((counts * (values - mean) ** 2).sum() / weight)
        mu.append(mean)
        sigma.append(float(np.sqrt(max(var, 0.0))))
    return {
        "bands": list(bands),
        "reflectance": {"offset": offset, "scale": scale},
        "clip_lo": clip_lo,
        "clip_hi": clip_hi,
        "mu": mu,
        "sigma": sigma,
        "regions": list(ds.regions),
    }


class OscdCropDataset(Dataset):
    """Random 256x256 pair-crops from a set of OSCD cities (epoch = ``crops_per_epoch``).

    About ``positive_fraction`` of crops are change-positive (changed-pixel fraction >
    ``change_fraction_threshold``); the rest are uniformly random. Dihedral
    augmentation is applied identically to T1, T2 and the mask. Scenes are cached in
    memory as uint16 after first load.
    """

    def __init__(
        self,
        base: OscdDataset,
        crops_per_epoch: int = 1024,
        crop_size: int = 256,
        change_fraction_threshold: float = 0.005,
        positive_fraction: float = 0.5,
        augment: bool = True,
        norm_stats: dict | None = None,
        radiometric_jitter: float = 0.0,
        noise_std: float = 0.0,
    ) -> None:
        if not base.regions:
            raise ValueError("OscdCropDataset needs at least one region")
        self.base = base
        self.crops_per_epoch = int(crops_per_epoch)
        self.crop_size = int(crop_size)
        self.change_threshold = float(change_fraction_threshold)
        self.positive_fraction = float(positive_fraction)
        self.augment = augment
        self.norm_stats = norm_stats
        self.radiometric_jitter = float(radiometric_jitter)
        self.noise_std = float(noise_std)

        self._masks: dict[str, np.ndarray] = {}
        self._change_pixels: dict[str, np.ndarray] = {}
        self._cache: dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
        for region in base.regions:
            mask = base.load_mask(region)
            if min(mask.shape) < self.crop_size:
                raise ValueError(f"region {region} {mask.shape} smaller than crop {self.crop_size}")
            self._masks[region] = mask
            self._change_pixels[region] = np.argwhere(mask > 0)

    def __len__(self) -> int:
        return self.crops_per_epoch

    def _scene(self, region: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if region not in self._cache:
            t1 = self.base._load_image(region, 1, dtype=np.uint16)
            t2 = self.base._load_image(region, 2, dtype=np.uint16)
            self._cache[region] = (t1, t2, self._masks[region])
        return self._cache[region]

    def _sample_crop(self, region: str, positive: bool) -> tuple[int, int]:
        mask = self._masks[region]
        h, w = mask.shape
        cs = self.crop_size
        top = left = 0
        if positive and len(self._change_pixels[region]):
            ys = self._change_pixels[region]
            for _ in range(20):
                y, x = ys[int(torch.randint(0, len(ys), (1,)).item())]
                y, x = int(y), int(x)
                top = int(torch.randint(max(0, y - cs + 1), min(y, h - cs) + 1, (1,)).item())
                left = int(torch.randint(max(0, x - cs + 1), min(x, w - cs) + 1, (1,)).item())
                if mask[top : top + cs, left : left + cs].mean() > self.change_threshold:
                    return top, left
            return top, left
        top = int(torch.randint(0, h - cs + 1, (1,)).item())
        left = int(torch.randint(0, w - cs + 1, (1,)).item())
        return top, left

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        region = self.base.regions[int(torch.randint(0, len(self.base.regions), (1,)).item())]
        positive = float(torch.rand(1).item()) < self.positive_fraction
        top, left = self._sample_crop(region, positive)
        t1, t2, mask = self._scene(region)
        cs = self.crop_size
        t1c = torch.from_numpy(t1[:, top : top + cs, left : left + cs].astype(np.float32))
        t2c = torch.from_numpy(t2[:, top : top + cs, left : left + cs].astype(np.float32))
        if self.norm_stats is not None:
            t1c = apply_normalisation(t1c, self.norm_stats)
            t2c = apply_normalisation(t2c, self.norm_stats)
        if self.augment and (self.radiometric_jitter > 0 or self.noise_std > 0):
            t1c = self._radiometric(t1c)
            t2c = self._radiometric(t2c)
        mc = torch.from_numpy(mask[top : top + cs, left : left + cs]).to(torch.int64)
        if self.augment:
            t1c, t2c, mc = random_dihedral(t1c, t2c, mc)
        return t1c, t2c, mc

    def _radiometric(self, x: torch.Tensor) -> torch.Tensor:
        """Per-date, per-band brightness/contrast jitter + Gaussian noise (z-score space)."""
        if self.radiometric_jitter > 0:
            j = self.radiometric_jitter
            gain = 1.0 + (torch.rand(x.shape[0], 1, 1, dtype=x.dtype) * 2.0 - 1.0) * j
            bias = (torch.rand(x.shape[0], 1, 1, dtype=x.dtype) * 2.0 - 1.0) * (0.5 * j)
            x = x * gain + bias
        if self.noise_std > 0:
            x = x + torch.randn(x.shape, dtype=x.dtype) * self.noise_std
        return x
