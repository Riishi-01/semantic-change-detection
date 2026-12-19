"""WorldCover 2020 v100 legend: codes {10..100} -> contiguous index {0..10}.

Everything else (0 = no-data/ocean, unknown) maps to IGNORE_INDEX (255).
"""

from __future__ import annotations

import numpy as np

from ..contracts import IGNORE_INDEX

CODE_TO_INDEX: dict[int, int] = {
    10: 0,   # Tree cover
    20: 1,   # Shrubland
    30: 2,   # Grassland
    40: 3,   # Cropland
    50: 4,   # Built-up
    60: 5,   # Bare / sparse vegetation
    70: 6,   # Snow and ice
    80: 7,   # Permanent water bodies
    90: 8,   # Herbaceous wetland
    95: 9,   # Mangroves
    100: 10,  # Moss and lichen
}

INDEX_TO_NAME: dict[int, str] = {
    0: "tree_cover",
    1: "shrubland",
    2: "grassland",
    3: "cropland",
    4: "built_up",
    5: "bare_sparse",
    6: "snow_ice",
    7: "water",
    8: "herbaceous_wetland",
    9: "mangroves",
    10: "moss_lichen",
}


def code_to_index_lut() -> np.ndarray:
    """A 256-entry uint8 LUT mapping raw WorldCover codes to 0..10 (else 255)."""
    lut = np.full(256, IGNORE_INDEX, dtype=np.uint8)
    for code, idx in CODE_TO_INDEX.items():
        lut[code] = idx
    return lut


def to_index(label: np.ndarray) -> np.ndarray:
    """Map a raw WorldCover code raster to contiguous indices (255 for everything else)."""
    return code_to_index_lut()[label]
