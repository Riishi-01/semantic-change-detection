"""AOI helpers for the real-world validation pass: SCL masking and RGB previews."""

from __future__ import annotations

import numpy as np
from rasterio.warp import transform as transform_xy

# Sentinel-2 SCL classes that are unusable for validation: no-data, saturated/defective,
# cloud shadow, medium/high-probability cloud, thin cirrus, snow/ice.
SCL_BAD_CLASSES: tuple[int, ...] = (0, 1, 3, 8, 9, 10, 11)


def tile_prefix(tile: str) -> str:
    """'32ULV' -> '32/U/LV' (the sentinel-cogs path layout)."""
    if len(tile) != 5:
        raise ValueError(f"expected a 5-character MGRS tile such as '32ULV'; got {tile!r}")
    return f"{tile[:2]}/{tile[2]}/{tile[3:]}"


def scl_bad_mask(scl: np.ndarray) -> np.ndarray:
    """Boolean mask of SCL pixels that are cloud / shadow / nodata / saturated / snow."""
    return np.isin(scl, SCL_BAD_CLASSES)


def window_from_lonlat(transform, crs, lon: float, lat: float, size: int,
                       width: int, height: int) -> dict:
    """Resolve an even top-left ``(row, col)`` window of ``size`` px centred on lon/lat."""
    x, y = transform_xy("EPSG:4326", crs, [lon], [lat])
    col = int(round((x[0] - transform.c) / transform.a)) - size // 2
    row = int(round((y[0] - transform.f) / transform.e)) - size // 2
    col -= col % 2
    row -= row % 2
    in_bounds = 0 <= col and 0 <= row and col + size <= width and row + size <= height
    return {"row": row, "col": col, "size": size, "in_bounds": bool(in_bounds),
            "lon": lon, "lat": lat}


def rgb_preview(image: np.ndarray, low_pct: float = 2.0, high_pct: float = 98.0) -> np.ndarray:
    """DN ``[4, H, W]`` (B2, B3, B4, B8) -> uint8 RGB preview ``[H, W, 3]`` (percentile stretch)."""
    arr = image.astype(np.float32)
    bands = np.stack([arr[2], arr[1], arr[0]], axis=-1)  # R, G, B
    valid = (image > 0).all(axis=0)
    out = np.zeros(bands.shape, dtype=np.uint8)
    if not valid.any():
        return out
    for i in range(3):
        vals = bands[..., i][valid]
        lo, hi = np.percentile(vals, [low_pct, high_pct])
        scale = max(float(hi - lo), 1e-6)
        ch = np.clip((bands[..., i] - lo) / scale, 0.0, 1.0)
        ch[~valid] = 0.0
        out[..., i] = (ch * 255).astype(np.uint8)
    return out
