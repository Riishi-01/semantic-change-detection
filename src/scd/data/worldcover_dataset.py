"""Stage-2 dataset: WorldCover 2020 + Sentinel-2 L2A patches.

Reads ``manifest.json`` + ``patches/*.npz`` produced by ``scripts/ingest_worldcover.py``
and returns ``(image, mask)`` with the per-module preprocessing:

    DN -> reflectance -> percentile clip (train bounds) -> z-score (train mu/sigma)

``image`` is float32 ``[4, H, W]``, ``mask`` is int64 ``[H, W]`` (0..10, 255 ignore).
Normalisation stats are computed on the train split only (``compute_stats``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from .augmentation import random_dihedral_single
from .preprocessing import normalise, percentile_clip, to_reflectance

_SENTINEL_PIXELS = 65536  # uint16 range for the DN histogram


class WorldCoverDataset(Dataset):
    """WorldCover+S2 patches for one split (``train`` | ``val`` | ``test``)."""

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        norm_stats: dict[str, Any] | None = None,
        augment: bool = False,
        generator: torch.Generator | None = None,
    ) -> None:
        self.root = Path(root)
        self.split = split
        self.augment = augment
        self.generator = generator

        manifest = json.loads((self.root / "manifest.json").read_text())
        self.patches = [p for p in manifest["patches"] if p["split"] == split]
        if not self.patches:
            raise ValueError(f"no patches for split {split!r} in {self.root / 'manifest.json'}")
        self.patches_dir = self.root / "patches"

        refl = manifest.get("reflectance", {})
        self.offset = float(refl.get("offset", 0))
        self.scale = float(refl.get("scale", 10000))

        self._stats: dict[str, torch.Tensor] | None = None
        if norm_stats is not None:
            self._stats = {
                "lo": torch.as_tensor(norm_stats["clip_lo"], dtype=torch.float32),
                "hi": torch.as_tensor(norm_stats["clip_hi"], dtype=torch.float32),
                "mu": torch.as_tensor(norm_stats["mu"], dtype=torch.float32),
                "sigma": torch.as_tensor(norm_stats["sigma"], dtype=torch.float32),
            }

    @classmethod
    def from_stats_file(
        cls,
        root: str | Path,
        split: str = "train",
        stats_path: str | Path | None = None,
        augment: bool = False,
        generator: torch.Generator | None = None,
    ) -> "WorldCoverDataset":
        stats = json.loads(Path(stats_path).read_text()) if stats_path is not None else None
        return cls(root, split=split, norm_stats=stats, augment=augment, generator=generator)

    def __len__(self) -> int:
        return len(self.patches)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        patch = self.patches[idx]
        data = np.load(self.patches_dir / patch["file"])
        image = torch.from_numpy(data["image"]).to(torch.float32)  # [4, H, W] DN
        mask = torch.from_numpy(data["label"]).to(torch.long)      # [H, W] 0..10, 255 ignore

        x = to_reflectance(image, offset=self.offset, scale=self.scale)
        if self._stats is not None:
            x = percentile_clip(x, self._stats["lo"], self._stats["hi"])
            x = normalise(x, self._stats["mu"], self._stats["sigma"])
        if self.augment:
            x, mask = random_dihedral_single(x, mask, generator=self.generator)
        return x, mask


def compute_stats(root: str | Path, split: str = "train") -> dict[str, Any]:
    """Per-band clip bounds + mu/sigma from ``split`` only.

    Percentiles (0.1/99.9) come from a DN histogram, so the pass stays memory-light.
    mu/sigma are computed on the clipped reflectance (what the model actually sees).
    """
    root = Path(root)
    manifest = json.loads((root / "manifest.json").read_text())
    patches = [p for p in manifest["patches"] if p["split"] == split]
    if not patches:
        raise ValueError(f"no patches for split {split!r}")

    refl = manifest.get("reflectance", {})
    offset = float(refl.get("offset", 0))
    scale = float(refl.get("scale", 10000))
    n_bands = len(manifest["bands"])

    hist = np.zeros((n_bands, _SENTINEL_PIXELS), dtype=np.int64)
    for p in patches:
        img = np.load(root / "patches" / p["file"])["image"]  # [C, H, W] uint16
        valid = (img > 0).all(axis=0)
        for b in range(n_bands):
            vals = img[b][valid].ravel().astype(np.int64)
            hist[b] += np.bincount(vals, minlength=_SENTINEL_PIXELS)

    dn = np.arange(_SENTINEL_PIXELS, dtype=np.float64)
    clip_lo: list[float] = []
    clip_hi: list[float] = []
    mu: list[float] = []
    sigma: list[float] = []
    for b in range(n_bands):
        cum = np.cumsum(hist[b])
        total = cum[-1]
        i_lo = int(np.searchsorted(cum, 0.001 * total))
        i_hi = int(np.searchsorted(cum, 0.999 * total))
        clip_lo.append((i_lo - offset) / scale)
        clip_hi.append((i_hi - offset) / scale)

        counts = hist[b, i_lo : i_hi + 1].astype(np.float64)
        values = (dn[i_lo : i_hi + 1] - offset) / scale
        weight = counts.sum()
        mean = float((counts * values).sum() / weight)
        var = float((counts * (values - mean) ** 2).sum() / weight)
        mu.append(mean)
        sigma.append(float(np.sqrt(max(var, 0.0))))

    return {
        "split": split,
        "source": "worldcover2020_s2l2a",
        "bands": list(manifest["bands"]),
        "reflectance": {"offset": offset, "scale": scale},
        "clip_lo": clip_lo,
        "clip_hi": clip_hi,
        "mu": mu,
        "sigma": sigma,
        "n_patches": len(patches),
        "n_pixels_per_band": int(hist[0].sum()),
    }


def save_stats(stats: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2))
    return path
