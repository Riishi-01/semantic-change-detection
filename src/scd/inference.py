"""Stage-3 integration: compose Stage-1 change mask with Stage-2 semantic map.

State encoding (docs/plan/00 §6):
    0 = unchanged, 1..11 = changed -> class, 12 = ambiguous, 255 = nodata
where the class code is the WorldCover index + 1 (index 0..10 -> code 1..11).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .contracts import NUM_CLASSES, OutputCode

# Display colours for the 11 output class codes (code = WorldCover index + 1).
CLASS_COLOURS: dict[int, tuple[int, int, int]] = {
    1: (0, 100, 0),      # tree_cover
    2: (160, 120, 60),   # shrubland
    3: (170, 220, 80),   # grassland
    4: (240, 200, 60),   # cropland
    5: (220, 40, 40),    # built_up
    6: (200, 170, 140),  # bare_sparse
    7: (170, 220, 255),  # snow_ice
    8: (0, 90, 255),     # water
    9: (0, 180, 200),    # herbaceous_wetland
    10: (140, 80, 200),  # mangroves
    11: (110, 160, 110), # moss_lichen
}


def compose(
    mask: np.ndarray | torch.Tensor,
    class_map: np.ndarray | torch.Tensor,
    confidence: np.ndarray | torch.Tensor,
    cmin: float = 0.5,
    nodata: np.ndarray | torch.Tensor | None = None,
) -> np.ndarray:
    """Pixelwise composition -> uint8 state raster.

    ``mask``: True where Stage 1 predicts change.
    ``class_map``: Stage-2 argmax indices in 0..10.
    ``confidence``: Stage-2 max softmax probability.
    ``nodata``: optional boolean mask of nodata/cloud pixels (overrides everything).
    """
    mask = np.asarray(mask.detach().cpu() if isinstance(mask, torch.Tensor) else mask, dtype=bool)
    cls = np.asarray(class_map.detach().cpu() if isinstance(class_map, torch.Tensor) else class_map)
    conf = np.asarray(confidence.detach().cpu() if isinstance(confidence, torch.Tensor) else confidence)

    out = np.zeros(mask.shape, dtype=np.uint8)
    changed = mask & (conf >= cmin)
    out[changed] = (cls[changed].astype(np.int32) + 1).astype(np.uint8)
    out[mask & (conf < cmin)] = int(OutputCode.AMBIGUOUS)
    if nodata is not None:
        nd = np.asarray(nodata.detach().cpu() if isinstance(nodata, torch.Tensor) else nodata, dtype=bool)
        out[nd] = int(OutputCode.NODATA)
    return out


@torch.no_grad()
def compose_pair_maps(
    t1: torch.Tensor,
    t2: torch.Tensor,
    model1: torch.nn.Module,
    model2: torch.nn.Module,
    stats1: dict,
    stats2: dict,
    device: torch.device,
    tau1: float = 0.5,
    cmin: float = 0.5,
    window: int = 256,
    stride: int = 128,
    nodata: np.ndarray | torch.Tensor | None = None,
) -> dict:
    """Full Stage-3 composition on one raw-DN pair ``[4,H,W]``.

    Stage 1: normalise (stats1) -> tiled sigmoid map P1 -> mask = P1 >= tau1.
    Stage 2: normalise (stats2) -> tiled softmax on the full T2 -> class + confidence.
    Returns ``{"state", "mask", "class_map", "confidence"}``.
    """
    from .data.preprocessing import apply_normalisation
    from .evaluate import stage1_scene_probs, tiled_probability_map

    model1.eval()
    model2.eval()
    p1 = stage1_scene_probs(model1, t1, t2, device, window, stride, norm_stats=stats1)
    mask = p1[0] >= tau1

    t2s = apply_normalisation(t2, stats2)

    def predict(x: torch.Tensor) -> torch.Tensor:
        logits = model2(x.unsqueeze(0).to(device))
        return torch.softmax(logits[0], dim=0)

    probs2 = tiled_probability_map(predict, t2s, window=window, stride=stride).cpu()
    confidence, class_map = probs2.max(dim=0)
    state = compose(mask.cpu().numpy(), class_map.numpy(), confidence.numpy(), cmin=cmin, nodata=nodata)
    return {
        "state": state,
        "mask": mask.cpu().numpy(),
        "class_map": class_map.numpy(),
        "confidence": confidence.numpy(),
    }


def state_summary(state: np.ndarray, num_classes: int = NUM_CLASSES) -> dict:
    """Fraction statistics of a composed state raster (valid pixels exclude nodata)."""
    state = np.asarray(state)
    total = int(state.size)
    codes, counts = np.unique(state, return_counts=True)
    c = {int(k): int(v) for k, v in zip(codes, counts)}
    nodata = c.get(int(OutputCode.NODATA), 0)
    unchanged = c.get(0, 0)
    ambiguous = c.get(int(OutputCode.AMBIGUOUS), 0)
    class_counts = {int(k): c.get(k, 0) for k in range(1, num_classes + 1)}
    changed = sum(class_counts.values())
    valid = total - nodata
    predicted_change = changed + ambiguous
    return {
        "n_pixels": total,
        "nodata_frac": nodata / total,
        "unchanged_frac": unchanged / max(valid, 1),
        "changed_frac": predicted_change / max(valid, 1),
        "ambiguous_frac_of_changed": ambiguous / max(predicted_change, 1),
        "class_frac_of_changed": {str(k): v / max(predicted_change, 1) for k, v in class_counts.items()},
        "state_counts": {str(k): v for k, v in sorted(c.items())},
    }


def write_review_png(t1: np.ndarray, t2: np.ndarray, state: np.ndarray, path: str | Path,
                     title: str = "") -> Path:
    """Write a review figure: T1 RGB | T2 RGB | composed state map with legend."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    from .data.aoi import rgb_preview
    from .data.worldcover_labels import INDEX_TO_NAME

    t1 = np.asarray(t1)
    t2 = np.asarray(t2)
    state = np.asarray(state)
    rgb_state = np.zeros((*state.shape, 3), dtype=np.uint8)
    rgb_state[:] = (230, 230, 230)  # 0 unchanged
    for code, col in CLASS_COLOURS.items():
        rgb_state[state == code] = col
    rgb_state[state == int(OutputCode.AMBIGUOUS)] = (255, 0, 255)
    rgb_state[state == int(OutputCode.NODATA)] = (0, 0, 0)

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    axes[0].imshow(rgb_preview(t1))
    axes[0].set_title("T1 (earlier)")
    axes[1].imshow(rgb_preview(t2))
    axes[1].set_title("T2 (later)")
    axes[2].imshow(rgb_state)
    axes[2].set_title("state")
    for ax in axes:
        ax.axis("off")
    handles = [
        Patch(facecolor=(230 / 255, 230 / 255, 230 / 255), label="0 unchanged"),
        Patch(facecolor=(1, 0, 1), label="12 ambiguous"),
        Patch(facecolor=(0, 0, 0), label="255 nodata"),
    ]
    handles += [Patch(facecolor=tuple(v / 255 for v in col), label=f"{code} {INDEX_TO_NAME[code - 1]}")
                for code, col in CLASS_COLOURS.items()]
    axes[2].legend(handles=handles, loc="upper left", bbox_to_anchor=(1.02, 1.0), fontsize=7, frameon=False)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def write_class_raster(path: str | Path, array: np.ndarray, profile: dict) -> Path:
    """Write the uint8 state raster copying the source GeoTIFF profile (CRS/transform/shape)."""
    import rasterio

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prof = dict(profile)
    prof.update(driver="GTiff", count=1, dtype="uint8", nodata=int(OutputCode.NODATA))
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(array.astype(np.uint8), 1)
    return path
