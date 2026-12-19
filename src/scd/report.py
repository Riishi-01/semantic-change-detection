"""Post-training report for a Stage-1 or Stage-2 checkpoint: metrics, tables, plots.

Writes ``report.json``, ``report.md`` and PNG plots into the checkpoint's run directory.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from .config import Config
from .data.oscd_dataset import OscdDataset
from .data.worldcover_dataset import WorldCoverDataset
from .data.worldcover_labels import INDEX_TO_NAME
from .evaluate import evaluate_stage1, evaluate_stage2
from .models.factory import build_model
from .training.checkpoint import load_checkpoint

DEFAULT_CONFIG = {
    "stage1": "configs/stage1_oscd.yaml",
    "stage2": "configs/stage2_worldcover.yaml",
}


def _default_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _bar_plot(labels: list[str], values: list[float], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.bar(labels, values)
    ax.set_title(title)
    ax.set_ylabel("IoU")
    ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _confusion_plot(cm: list[list[int]], labels: list[str], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(np.asarray(cm), cmap="Blues")
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=90, fontsize=7)
    ax.set_yticks(range(len(labels)))
    ax.set_yticklabels(labels, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _sweep_plot(rows: list[dict[str, Any]], path: Path, title: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    th = [r["threshold"] for r in rows]
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(th, [r["f1"] for r in rows], marker="o", label="F1")
    ax.plot(th, [r["iou"] for r in rows], marker="o", label="IoU")
    ax.set_xlabel("threshold")
    ax.set_ylabel("score")
    ax.set_title(title)
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def _markdown(report: dict[str, Any]) -> str:
    lines = [f"# Report — {report['module']} (seed {report['seed']}, epoch {report['epoch']})", ""]
    for split, res in report["splits"].items():
        lines.append(f"## {split}")
        if report["module"] == "stage2":
            lines.append("")
            lines.append(f"- mIoU (present classes): {res['mIoU']:.4f}")
            lines.append(f"- mIoU (support >= 0.5%): {res['mIoU_support_0.5pct']:.4f}")
            lines.append(f"- pixel accuracy: {res['pixel_acc']:.4f}")
            lines.append("")
            lines.append("| class | IoU | support |")
            lines.append("|---|---|---|")
            for i in range(len(INDEX_TO_NAME)):
                name = INDEX_TO_NAME[i]
                support = res["support"].get(str(i), res["support"].get(i, 0.0))
                lines.append(f"| {name} | {res['per_class_iou_named'][name]:.4f} | {support * 100:.2f}% |")
        else:
            lines.append("")
            lines.append(f"- best threshold: {res['best']['threshold']:.2f} — F1 {res['best']['f1']:.4f}, IoU {res['best']['iou']:.4f}, precision {res['best']['precision']:.4f}, recall {res['best']['recall']:.4f}")
            lines.append(f"- at 0.5: F1 {res['at_0.5']['f1']:.4f}, IoU {res['at_0.5']['iou']:.4f}")
            lines.append(f"- confusion at best threshold (rows=true, cols=pred): {res['confusion_best']}")
        lines.append("")
    return "\n".join(lines)


def make_report(
    checkpoint: str | Path,
    config_path: str | Path | None = None,
    splits: tuple[str, ...] | list[str] | None = None,
    out_dir: str | Path | None = None,
    device: torch.device | None = None,
) -> dict[str, Any]:
    """Evaluate a checkpoint on the requested splits and write report + plots."""
    checkpoint = Path(checkpoint)
    device = device or _default_device()
    ckpt = load_checkpoint(checkpoint, map_location="cpu")
    manifest = ckpt["manifest"]
    module = manifest["module"]
    cfg = Config.from_yaml(config_path if config_path is not None else DEFAULT_CONFIG[module])
    stats = manifest.get("norm_stats")
    root = Path(cfg.data_root)

    if splits is None:
        splits = ("val", "test") if module == "stage2" else ("test",)

    model = build_model(cfg)
    model.load_state_dict(ckpt["model"])
    model.to(device).eval()

    out_dir = Path(out_dir) if out_dir is not None else checkpoint.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {
        "checkpoint": str(checkpoint), "module": module,
        "seed": manifest.get("seed"), "epoch": ckpt.get("epoch"), "splits": {},
    }

    for split in splits:
        if module == "stage2":
            ds = WorldCoverDataset(root, split, norm_stats=stats)
            loader = DataLoader(ds, batch_size=cfg.batch_size, shuffle=False, num_workers=0)
            res = evaluate_stage2(model, loader, device, cfg.num_classes, cfg.ignore_index, INDEX_TO_NAME)
            names = [INDEX_TO_NAME[i] for i in range(cfg.num_classes)]
            _bar_plot(names, [res["per_class_iou_named"][n] for n in names],
                      out_dir / f"per_class_iou_{split}.png", f"per-class IoU ({split})")
            _confusion_plot(res["confusion_matrix"], names,
                            out_dir / f"confusion_{split}.png", f"confusion matrix ({split})")
        else:
            ds = OscdDataset(root, split)
            res = evaluate_stage1(model, ds, device, window=cfg.window_size, stride=cfg.stride, norm_stats=stats)
            _sweep_plot(res["sweep"], out_dir / f"sweep_{split}.png", f"threshold sweep ({split})")
            _confusion_plot(res["confusion_best"], ["unchanged", "change"],
                            out_dir / f"confusion_{split}.png", f"confusion matrix at best threshold ({split})")
        report["splits"][split] = res

    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    (out_dir / "report.md").write_text(_markdown(report))
    return report
