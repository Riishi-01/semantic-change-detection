"""Persistent training monitoring: per-epoch history and curves saved in the run dir."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

_SKIP_KEYS = {"epoch", "train_loss", "lr", "epoch_sec", "n_patches"}


def append_history(path: str | Path, entry: dict[str, Any]) -> None:
    """Append one epoch record as a JSON line."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(entry) + "\n")


def plot_curves(history: list[dict[str, Any]], path: str | Path, title: str = "") -> None:
    """Write a two-panel PNG: train loss (left) and validation metrics (right) per epoch."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    epochs = [h["epoch"] for h in history]
    loss = [h.get("train_loss") for h in history]
    keys = [k for k, v in history[-1].items()
            if k not in _SKIP_KEYS and isinstance(v, (int, float))]

    fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(10, 4))
    ax0.plot(epochs, loss, marker="o", markersize=3)
    ax0.set_xlabel("epoch")
    ax0.set_ylabel("train loss")
    ax0.set_title("train loss")
    ax0.grid(alpha=0.3)
    for k in keys:
        ax1.plot(epochs, [h.get(k) for h in history], marker="o", markersize=3, label=k)
    ax1.set_xlabel("epoch")
    ax1.set_title("validation metrics")
    ax1.grid(alpha=0.3)
    if keys:
        ax1.legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
