"""Stage-3 integration: compose Stage-1 change mask with Stage-2 semantic map.

State encoding (docs/plan/00 §6):
    0 = unchanged, 1..11 = changed -> class, 12 = ambiguous, 255 = nodata
where the class code is the WorldCover index + 1 (index 0..10 -> code 1..11).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .contracts import OutputCode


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
