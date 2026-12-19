"""Helpers for independent external evaluation: Dynamic World 300 expert labels.

The dataset (``fatmur/dynamicworld-300``, CC-BY-4.0) provides 510x510, 10 m UTM scenes
of same-day Sentinel-2 L2A reflectance (9-band COG) plus expert land-cover annotations
and Sen2Cor SCL. The 4 native 10 m bands ``B02, B03, B04, B08`` are selected in contract
order; labels are remapped from the 9 Dynamic World expert classes onto the WorldCover
indices used by our Stage-2 model. ``mangroves`` and ``moss_lichen`` have no Dynamic
World counterpart and are absent from this evaluation.

Label codes in the Dynamic World expert rasters:
    0 nodata, 1 water, 2 trees, 3 grass, 4 flooded_vegetation, 5 crops,
    6 shrub_and_scrub, 7 built, 8 bare, 9 snow_and_ice, 10 cloud
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import rasterio
import torch
from torch.utils.data import Dataset

from .data.aoi import SCL_BAD_CLASSES
from .data.worldcover_labels import INDEX_TO_NAME

RAW_BANDS: tuple[str, ...] = ("B02", "B03", "B04", "B05", "B06", "B07", "B08", "B11", "B12")
DEFAULT_SELECT_BANDS: tuple[str, ...] = ("B02", "B03", "B04", "B08")
DEFAULT_SCENE_SIZE = 510
DEFAULT_TILE_SIZE = 256
DEFAULT_CROP_OFFSETS = (0, 254)

DW300_ORIGINAL_CLASSES: dict[int, str] = {
    1: "water",
    2: "trees",
    3: "grass",
    4: "flooded_vegetation",
    5: "crops",
    6: "shrub_and_scrub",
    7: "built",
    8: "bare",
    9: "snow_and_ice",
}

# Dynamic World expert code -> WorldCover contiguous index (0..10).
DW300_CLASS_TO_WORLDCOVER_INDEX: dict[int, int] = {
    1: 7,  # water -> water
    2: 0,  # trees -> tree_cover
    3: 2,  # grass -> grassland
    4: 8,  # flooded_vegetation -> herbaceous_wetland
    5: 3,  # crops -> cropland
    6: 1,  # shrub_and_scrub -> shrubland
    7: 4,  # built -> built_up
    8: 5,  # bare -> bare_sparse
    9: 6,  # snow_and_ice -> snow_ice
}
DW300_IGNORE_CODES: tuple[int, ...] = (0, 10)  # nodata, cloud


def dw300_class_mapping() -> dict[int, dict[str, Any]]:
    """Readable class mapping for reports: expert code -> original + WorldCover index/name."""
    return {
        code: {
            "original": name,
            "worldcover_index": DW300_CLASS_TO_WORLDCOVER_INDEX[code],
            "worldcover_code": DW300_CLASS_TO_WORLDCOVER_INDEX[code] + 1,
            "worldcover_name": INDEX_TO_NAME[DW300_CLASS_TO_WORLDCOVER_INDEX[code]],
        }
        for code, name in DW300_ORIGINAL_CLASSES.items()
    }


def band_indices(raw_bands: Sequence[str], select_bands: Sequence[str] = DEFAULT_SELECT_BANDS) -> list[int]:
    """0-based indices of ``select_bands`` in ``raw_bands`` (exact order preserved)."""
    raw = list(raw_bands)
    missing = [b for b in select_bands if b not in raw]
    if missing:
        raise ValueError(f"bands {missing} not present in raw bands {raw}")
    return [raw.index(b) for b in select_bands]


def dw300_label_lut() -> np.ndarray:
    """256-entry uint8 LUT: Dynamic World expert code -> WorldCover index (else 255)."""
    lut = np.full(256, 255, dtype=np.uint8)
    for code, idx in DW300_CLASS_TO_WORLDCOVER_INDEX.items():
        lut[code] = idx
    return lut


def remap_dw300_labels(raw_label: np.ndarray) -> np.ndarray:
    """Remap raw Dynamic World expert label raster to WorldCover indices (255 ignore)."""
    raw = np.asarray(raw_label)
    if raw.dtype.kind not in ("u", "i"):
        raise ValueError(f"label must be integer, got {raw.dtype}")
    if raw.size and (raw.min() < 0 or raw.max() > 255):
        raise ValueError("label values outside 0..255")
    return dw300_label_lut()[raw.astype(np.uint8)]


def to_training_dn(raw: np.ndarray, scale: float = 0.0001, offset: float = 0.0) -> np.ndarray:
    """Convert file DN with header ``scale``/``offset`` to training-style DN (DN/10000).

    Reflectance = raw * scale + offset; our training loaders consume DN where
    ``DN / 10000 == reflectance`` (offset 0), so return ``round(refl * 10000)``.
    For the 2017-2019 DW300 files (scale=1e-4, offset=0) this is the identity.
    """
    refl = raw.astype(np.float32) * float(scale) + float(offset)
    dn = np.rint(refl * 10000.0)
    return np.clip(dn, 0, 65535).astype(np.uint16)


def resolve_scene_crops(
    height: int,
    width: int,
    tile_size: int = DEFAULT_TILE_SIZE,
    offsets: Iterable[int] = DEFAULT_CROP_OFFSETS,
) -> list[tuple[int, int]]:
    """Return ``(top, left)`` crop origins covering a scene at the configured offsets."""
    offs = sorted({int(o) for o in offsets})
    if not offs:
        raise ValueError("crop offsets must not be empty")
    for o in offs:
        if o < 0 or o + tile_size > height or o + tile_size > width:
            raise ValueError(
                f"crop offset {o} with tile {tile_size} does not fit scene {height}x{width}"
            )
    return [(top, left) for top in offs for left in offs]


def apply_ignore_masks(
    label_idx: np.ndarray,
    scl: np.ndarray | None,
    image_dn: np.ndarray | None = None,
    scl_bad_classes: Iterable[int] = SCL_BAD_CLASSES,
) -> np.ndarray:
    """Copy remapped labels and set SCL-bad / all-zero-image pixels to 255 (ignore)."""
    out = np.array(label_idx, dtype=np.int64, copy=True)
    if scl is not None:
        s = np.asarray(scl)
        if s.shape != out.shape:
            raise ValueError(f"SCL shape {s.shape} != label shape {out.shape}")
        bad = np.isin(s, list(scl_bad_classes))
        out[bad] = 255
    if image_dn is not None:
        img = np.asarray(image_dn)
        if img.shape[1:] != out.shape:
            raise ValueError(f"image shape {img.shape} incompatible with label {out.shape}")
        invalid = (img == 0).all(axis=0)
        out[invalid] = 255
    return out


class DW300PatchDataset(Dataset):
    """256x256 patches from Dynamic World 300 scenes, normalized with checkpoint stats.

    Each scene is loaded lazily and cached while its crops are consumed. Images are
    converted to reflectance/percentile-clipped/z-scored exactly like
    ``WorldCoverDataset`` using the frozen Stage-2 checkpoint manifest ``norm_stats``.
    """

    def __init__(
        self,
        root: str | Path,
        rows: Sequence[dict[str, Any]],
        norm_stats: dict[str, Any],
        *,
        raw_bands: Sequence[str] = RAW_BANDS,
        select_bands: Sequence[str] = DEFAULT_SELECT_BANDS,
        tile_size: int = DEFAULT_TILE_SIZE,
        crop_offsets: Sequence[int] = DEFAULT_CROP_OFFSETS,
        scene_size: int = DEFAULT_SCENE_SIZE,
        scl_bad_classes: Iterable[int] = SCL_BAD_CLASSES,
    ) -> None:
        self.root = Path(root)
        self.processed = self.root / "processed"
        self.rows = list(rows)
        if not self.rows:
            raise ValueError("DW300PatchDataset needs at least one test row")
        self.norm_stats = norm_stats
        self.raw_bands = tuple(raw_bands)
        self.select_bands = tuple(select_bands)
        self.band_idx = band_indices(self.raw_bands, self.select_bands)
        self.tile_size = int(tile_size)
        self.scene_size = int(scene_size)
        self.scl_bad_classes = tuple(scl_bad_classes)
        self.crops = resolve_scene_crops(self.scene_size, self.scene_size, self.tile_size, crop_offsets)
        self.index: list[tuple[int, int, int]] = [
            (ri, top, left) for ri in range(len(self.rows)) for top, left in self.crops
        ]
        self._cache_key: int | None = None
        self._cache: tuple[np.ndarray, np.ndarray] | None = None

    def __len__(self) -> int:
        return len(self.index)

    def _load_scene(self, row_idx: int) -> tuple[np.ndarray, np.ndarray]:
        if self._cache_key == row_idx and self._cache is not None:
            return self._cache
        row = self.rows[row_idx]
        with rasterio.open(self.processed / row["image"]) as ds:
            raw = ds.read()
            if raw.shape[0] != len(self.raw_bands):
                raise ValueError(
                    f"{row['image']}: expected {len(self.raw_bands)} bands, got {raw.shape[0]}"
                )
            if raw.shape[1:] != (self.scene_size, self.scene_size):
                raise ValueError(
                    f"{row['image']}: expected {self.scene_size}x{self.scene_size}, got {raw.shape[1:]}"
                )
            sel = raw[self.band_idx]
            scales = [float(ds.scales[i]) for i in self.band_idx]
            offsets = [float(ds.offsets[i]) for i in self.band_idx]
        # Metadata-free files already hold training-style DN; otherwise convert using
        # the per-band scale/offset to training DN (DN where DN/10000 == reflectance).
        if all(s == 1.0 and o == 0.0 for s, o in zip(scales, offsets)):
            image_dn = sel.astype(np.uint16, copy=True)
        else:
            uniq_s = {round(s, 10) for s in scales}
            uniq_o = {round(o, 10) for o in offsets}
            if len(uniq_s) == 1 and len(uniq_o) == 1:
                image_dn = to_training_dn(sel, scale=scales[0], offset=offsets[0])
            else:
                refl = sel.astype(np.float32)
                for i, (s, o) in enumerate(zip(scales, offsets)):
                    refl[i] = refl[i] * s + o
                image_dn = np.clip(np.rint(refl * 10000.0), 0, 65535).astype(np.uint16)

        with rasterio.open(self.processed / row["target"]) as lds:
            raw_label = lds.read(1)
        if raw_label.shape != (self.scene_size, self.scene_size):
            raise ValueError(f"{row['target']}: expected {self.scene_size}², got {raw_label.shape}")
        label = remap_dw300_labels(raw_label)
        scl = None
        scl_rel = row.get("scl")
        if scl_rel:
            with rasterio.open(self.processed / scl_rel) as sds:
                scl = sds.read(1)
            if scl.shape != (self.scene_size, self.scene_size):
                raise ValueError(f"{scl_rel}: expected {self.scene_size}², got {scl.shape}")
        label = apply_ignore_masks(label, scl, image_dn, self.scl_bad_classes)
        self._cache_key = row_idx
        self._cache = (image_dn, label)
        return image_dn, label

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        from .data.preprocessing import apply_normalisation

        row_idx, top, left = self.index[idx]
        image_dn, label = self._load_scene(row_idx)
        t = self.tile_size
        img = image_dn[:, top : top + t, left : left + t]
        lab = label[top : top + t, left : left + t]
        x = apply_normalisation(torch.from_numpy(img.astype(np.float32)), self.norm_stats)
        y = torch.from_numpy(lab.astype(np.int64))
        return x, y
