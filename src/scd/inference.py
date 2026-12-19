"""Stage-3 integration: compose Stage-1 change mask with Stage-2 semantic map.

State encoding (docs/plan/00 §6):
    0 = unchanged, 1..11 = changed -> class, 12 = ambiguous, 255 = nodata
where the class code is the WorldCover index + 1 (index 0..10 -> code 1..11).
"""

from __future__ import annotations

import csv
import gzip
from pathlib import Path
from typing import Any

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
    model1: torch.nn.Module | None,
    model2: torch.nn.Module,
    stats1: dict | None,
    stats2: dict,
    device: torch.device,
    tau1: float = 0.5,
    cmin: float = 0.5,
    window: int = 256,
    stride: int = 128,
    nodata: np.ndarray | torch.Tensor | None = None,
    with_from: bool = True,
    stage1_prob: np.ndarray | torch.Tensor | None = None,
) -> dict:
    """Full Stage-3 composition on one raw-DN pair ``[4,H,W]``.

    Stage 1: normalise (stats1) -> tiled sigmoid map P1 -> mask = P1 >= tau1.
    Stage 2: normalise (stats2) -> tiled softmax on T2 -> ``to`` class + confidence.
    When ``with_from`` is true, Stage 2 is also applied to T1 -> predicted ``from``
    class + confidence (so changed pixels can be summarised as from -> to).

    ``stage1_prob`` optionally supplies a precomputed change-probability map ``[H,W]`` or
    ``[1,H,W]`` (e.g. from a Stage-1 checkpoint ensemble + TTA); when given, ``model1``
    and ``stats1`` are not used.

    Returns the legacy keys ``state``, ``mask``, ``class_map``, ``confidence`` (class
    indices are 0..10; add 1 for output state codes), plus ``change_prob``,
    ``to_probs`` and, if requested, ``from_probs``, ``from_class``,
    ``from_confidence``.
    """
    from .data.preprocessing import apply_normalisation
    from .evaluate import stage1_scene_probs, tiled_probability_map

    model2.eval()
    if stage1_prob is None:
        if model1 is None:
            raise ValueError("compose_pair_maps needs model1 or stage1_prob")
        model1.eval()
        p1 = stage1_scene_probs(model1, t1, t2, device, window, stride, norm_stats=stats1)
        probs_t = p1[0].detach().cpu()
    else:
        probs_t = torch.as_tensor(stage1_prob, dtype=torch.float32).detach().cpu()
        if probs_t.ndim == 3:
            probs_t = probs_t[0]
        if tuple(probs_t.shape) != tuple(t1.shape[-2:]):
            raise ValueError(f"stage1_prob shape {tuple(probs_t.shape)} != image shape {tuple(t1.shape[-2:])}")
    change_prob = probs_t.numpy().astype(np.float32)
    mask = probs_t >= float(tau1)

    def stage2_probs(image: torch.Tensor) -> torch.Tensor:
        image_s = apply_normalisation(image, stats2)

        def predict(x: torch.Tensor) -> torch.Tensor:
            logits = model2(x.unsqueeze(0).to(device))
            return torch.softmax(logits[0], dim=0)

        return tiled_probability_map(predict, image_s, window=window, stride=stride).cpu()

    probs2 = stage2_probs(t2)
    confidence, class_map = probs2.max(dim=0)
    state = compose(mask.cpu().numpy(), class_map.numpy(), confidence.numpy(), cmin=cmin, nodata=nodata)
    out = {
        "state": state,
        "mask": mask.cpu().numpy(),
        "class_map": class_map.numpy(),
        "confidence": confidence.numpy(),
        "change_prob": change_prob,
        "to_probs": probs2.numpy().astype(np.float32),
    }
    if with_from:
        probs1 = stage2_probs(t1)
        from_confidence, from_class = probs1.max(dim=0)
        out.update({
            "from_probs": probs1.numpy().astype(np.float32),
            "from_class": from_class.numpy(),
            "from_confidence": from_confidence.numpy().astype(np.float32),
        })
    return out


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


def write_float_raster(
    path: str | Path,
    array: np.ndarray,
    profile: dict,
    *,
    nodata: float = -1.0,
    band_names: list[str] | None = None,
) -> Path:
    """Write float32 probabilities/confidence preserving CRS/transform (DEFLATE-compressed).

    ``array`` is ``[H, W]`` or ``[C, H, W]``. For multi-band output, band ``k`` (1-based)
    corresponds to class code ``k`` (``band_names[k-1]``).
    """
    import rasterio

    arr = np.asarray(array, dtype=np.float32)
    if arr.ndim == 2:
        arr = arr[None]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    prof = dict(profile)
    prof.update(driver="GTiff", count=int(arr.shape[0]), dtype="float32",
                nodata=float(nodata), compress="deflate")
    with rasterio.open(path, "w", **prof) as dst:
        dst.write(arr)
        if band_names:
            for i, name in enumerate(band_names):
                dst.set_band_description(i + 1, name)
    return path


def mask_probability(array: np.ndarray, nodata: np.ndarray, fill: float = -1.0) -> np.ndarray:
    """Copy a probability/confidence array and set nodata pixels to ``fill``."""
    out = np.array(array, dtype=np.float32, copy=True)
    nd = np.asarray(nodata, dtype=bool)
    if out.ndim == 2:
        out[nd] = fill
    else:
        out[:, nd] = fill
    return out


def class_code_raster(class_indices: np.ndarray, nodata: np.ndarray | None = None) -> np.ndarray:
    """Map Stage-2 argmax indices (0..10) to output class codes 1..11; nodata -> 255."""
    codes = (np.asarray(class_indices, dtype=np.int32) + 1).astype(np.uint8)
    if nodata is not None:
        codes[np.asarray(nodata, dtype=bool)] = int(OutputCode.NODATA)
    return codes


def change_mask_raster(mask: np.ndarray, nodata: np.ndarray | None = None) -> np.ndarray:
    """Map a boolean Stage-1 change mask to uint8 0/1; nodata -> 255."""
    out = np.asarray(mask, dtype=bool).astype(np.uint8)
    if nodata is not None:
        out[np.asarray(nodata, dtype=bool)] = int(OutputCode.NODATA)
    return out


def _value_stats(array: np.ndarray | None, select: np.ndarray) -> dict[str, Any]:
    if array is None:
        return {"n": 0, "mean": None, "median": None, "p10": None, "p90": None, "min": None, "max": None}
    vals = np.asarray(array, dtype=np.float64)[select].ravel()
    if vals.size == 0:
        return {"n": 0, "mean": None, "median": None, "p10": None, "p90": None, "min": None, "max": None}
    return {
        "n": int(vals.size),
        "mean": float(vals.mean()),
        "median": float(np.median(vals)),
        "p10": float(np.percentile(vals, 10)),
        "p90": float(np.percentile(vals, 90)),
        "min": float(vals.min()),
        "max": float(vals.max()),
    }


def _class_percentile_stats(indices: np.ndarray, select: np.ndarray, names: dict[int, str],
                            pixel_area_ha: float) -> dict[str, Any]:
    """Pixel/area distribution of an argmax class map over ``select`` pixels."""
    n_sel = int(select.sum())
    counts = np.zeros(len(names), dtype=np.int64)
    if n_sel:
        np.add.at(counts, np.asarray(indices, dtype=np.int64)[select], 1)
    return {
        names[i]: {
            "code": i + 1,
            "pixels": int(counts[i]),
            "area_ha": round(float(counts[i]) * pixel_area_ha, 4),
            "frac_of_valid": float(counts[i]) / max(n_sel, 1),
        }
        for i in range(len(names))
    }


def detailed_state_summary(
    state: np.ndarray,
    *,
    change_prob: np.ndarray | None = None,
    mask: np.ndarray | None = None,
    to_class: np.ndarray | None = None,
    to_confidence: np.ndarray | None = None,
    from_class: np.ndarray | None = None,
    from_confidence: np.ndarray | None = None,
    nodata: np.ndarray | None = None,
    num_classes: int = NUM_CLASSES,
    pixel_size_m: float = 10.0,
) -> dict[str, Any]:
    """Structured per-AOI summary for AI agents: counts, areas, from->to, confidence.

    Keeps all legacy ``state_summary`` keys and adds class stats, predicted land-cover
    distributions, an 11x11 transition matrix for confident changed pixels
    (``from`` = Stage-2 argmax on T1, ``to`` = Stage-2 argmax on T2; both predicted,
    not ground truth), confidence/probability quantiles, and areas in hectares.
    """
    from .data.worldcover_labels import INDEX_TO_NAME

    state = np.asarray(state)
    nd = (state == int(OutputCode.NODATA)) if nodata is None else np.asarray(nodata, dtype=bool)
    valid = ~nd
    base = state_summary(state, num_classes=num_classes)
    n_total = int(state.size)
    n_valid = int(valid.sum())
    counts_state = {int(k): int(v) for k, v in base["state_counts"].items()}
    nodata_n = counts_state.get(int(OutputCode.NODATA), 0)
    unchanged_n = counts_state.get(0, 0)
    ambiguous_n = counts_state.get(int(OutputCode.AMBIGUOUS), 0)
    class_counts = {code: counts_state.get(code, 0) for code in range(1, num_classes + 1)}
    changed_n = sum(class_counts.values())
    predicted_change_n = changed_n + ambiguous_n
    pixel_area_ha = float(pixel_size_m * pixel_size_m / 10000.0)
    names = {i: INDEX_TO_NAME[i] for i in range(num_classes)}

    changed_mask = valid & (state >= 1) & (state <= num_classes)
    unchanged_mask = valid & (state == 0)
    ambiguous_mask = valid & (state == int(OutputCode.AMBIGUOUS))

    to_stats: dict[str, Any] = {}
    for i in range(num_classes):
        code = i + 1
        n = int(class_counts[code])
        to_stats[names[i]] = {
            "code": code,
            "pixels": n,
            "area_ha": round(n * pixel_area_ha, 4),
            "frac_of_changed": n / max(predicted_change_n, 1),
            "frac_of_confident_changed": n / max(changed_n, 1),
            "frac_of_valid": n / max(n_valid, 1),
        }

    from_stats: dict[str, Any] | None = None
    transitions: dict[str, Any] | None = None
    if from_class is not None:
        fc = np.asarray(from_class, dtype=np.int64)
        fc_counts = np.zeros(num_classes, dtype=np.int64)
        if changed_mask.any():
            np.add.at(fc_counts, fc[changed_mask], 1)
        from_stats = {
            names[i]: {
                "code": i + 1,
                "pixels": int(fc_counts[i]),
                "area_ha": round(float(fc_counts[i]) * pixel_area_ha, 4),
                "frac_of_changed": float(fc_counts[i]) / max(predicted_change_n, 1),
                "frac_of_confident_changed": float(fc_counts[i]) / max(changed_n, 1),
                "frac_of_valid": float(fc_counts[i]) / max(n_valid, 1),
            }
            for i in range(num_classes)
        }
        if to_class is not None:
            tc = np.asarray(to_class, dtype=np.int64)
            mat = np.zeros((num_classes, num_classes), dtype=np.int64)
            if changed_mask.any():
                np.add.at(mat, (fc[changed_mask], tc[changed_mask]), 1)
            top: list[dict[str, Any]] = []
            pairs = [(int(mat[i, j]), i, j) for i in range(num_classes) for j in range(num_classes) if mat[i, j] > 0]
            pairs.sort(key=lambda t: (-t[0], t[1], t[2]))
            for count, i, j in pairs:
                top.append({
                    "from_code": i + 1, "from": names[i],
                    "to_code": j + 1, "to": names[j],
                    "pixels": count,
                    "area_ha": round(count * pixel_area_ha, 4),
                    "share_of_confident_changed": count / max(changed_n, 1),
                    "same_class": bool(i == j),
                })
            transitions = {
                "classes": [names[i] for i in range(num_classes)],
                "counts": mat.tolist(),
                "areas_ha": np.round(mat.astype(np.float64) * pixel_area_ha, 4).tolist(),
                "top": top,
            }

    landcover: dict[str, Any] = {}
    if to_class is not None:
        landcover["to"] = _class_percentile_stats(to_class, valid, names, pixel_area_ha)
    if from_class is not None:
        landcover["from"] = _class_percentile_stats(from_class, valid, names, pixel_area_ha)

    confidence: dict[str, Any] = {}
    if to_confidence is not None:
        confidence.update({
            "to_changed": _value_stats(to_confidence, changed_mask),
            "to_unchanged": _value_stats(to_confidence, unchanged_mask),
            "to_ambiguous": _value_stats(to_confidence, ambiguous_mask),
            "to_all_valid": _value_stats(to_confidence, valid),
        })
    if from_confidence is not None:
        confidence["from_all_valid"] = _value_stats(from_confidence, valid)
    stage1_info: dict[str, Any] = {}
    if change_prob is not None:
        confidence.update({
            "change_prob_unchanged": _value_stats(change_prob, unchanged_mask),
            "change_prob_changed": _value_stats(change_prob, changed_mask),
            "change_prob_ambiguous": _value_stats(change_prob, ambiguous_mask),
        })
    if mask is not None:
        m = np.asarray(mask, dtype=bool) & valid
        stage1_n = int(m.sum())
        stage1_info = {
            "predicted_change_pixels": stage1_n,
            "predicted_change_frac_of_valid": stage1_n / max(n_valid, 1),
            "predicted_change_area_ha": round(stage1_n * pixel_area_ha, 4),
        }

    base.update({
        "n_pixels": n_total,
        "n_valid": n_valid,
        "pixel_size_m": float(pixel_size_m),
        "pixel_area_ha": pixel_area_ha,
        "from_label": "stage2 argmax on T1 (predicted, not ground truth)",
        "to_label": "stage2 argmax on T2 (predicted, not ground truth)",
        "counts": {
            "total": n_total,
            "valid": n_valid,
            "nodata": nodata_n,
            "unchanged": unchanged_n,
            "confident_changed": changed_n,
            "ambiguous": ambiguous_n,
            "predicted_change": predicted_change_n,
            "stage1_change": stage1_info.get("predicted_change_pixels"),
        },
        "areas_ha": {
            "valid": round(n_valid * pixel_area_ha, 4),
            "nodata": round(nodata_n * pixel_area_ha, 4),
            "unchanged": round(unchanged_n * pixel_area_ha, 4),
            "confident_changed": round(changed_n * pixel_area_ha, 4),
            "ambiguous": round(ambiguous_n * pixel_area_ha, 4),
            "predicted_change": round(predicted_change_n * pixel_area_ha, 4),
        },
        "confident_change_frac_of_valid": changed_n / max(n_valid, 1),
        "ambiguous_frac_of_valid": ambiguous_n / max(n_valid, 1),
        "class_stats": {"to": to_stats, **({"from": from_stats} if from_stats is not None else {})},
        "landcover_stats": landcover,
        "transitions": transitions,
        "confidence": confidence,
        "stage1": stage1_info,
    })
    return base


def write_changed_pixels_csv(
    path: str | Path,
    state: np.ndarray,
    *,
    from_class: np.ndarray | None = None,
    to_class: np.ndarray | None = None,
    to_confidence: np.ndarray | None = None,
    change_prob: np.ndarray | None = None,
    num_classes: int = NUM_CLASSES,
    pixel_size_m: float = 10.0,
) -> Path:
    """Write confident changed pixels (state 1..11) as a gzipped CSV for audit/agents."""
    from .data.worldcover_labels import INDEX_TO_NAME

    state = np.asarray(state)
    changed = (state >= 1) & (state <= num_classes)
    rr, cc = np.nonzero(changed)
    pixel_area_ha = float(pixel_size_m * pixel_size_m / 10000.0)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow([
            "row", "col", "state", "from_code", "from_class", "to_code", "to_class",
            "to_confidence", "change_prob", "area_ha",
        ])
        for r, c in zip(rr.tolist(), cc.tolist()):
            to_code = int(state[r, c])
            to_name = INDEX_TO_NAME[to_code - 1]
            if from_class is not None:
                from_idx = int(from_class[r, c])
                from_code = from_idx + 1
                from_name = INDEX_TO_NAME.get(from_idx, f"class_{from_idx}")
            else:
                from_code, from_name = "", ""
            conf = "" if to_confidence is None else round(float(to_confidence[r, c]), 5)
            prob = "" if change_prob is None else round(float(change_prob[r, c]), 5)
            writer.writerow([
                r, c, to_code, from_code, from_name, to_code, to_name,
                conf, prob, round(pixel_area_ha, 4),
            ])
    return path
