"""Self-describing checkpoints + manifest (docs/plan/00 §7)."""

from __future__ import annotations

import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch


def git_sha() -> str | None:
    """Short git commit, or None if not in a git repository."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return None


def build_manifest(
    *,
    module: str,
    seed: int,
    config: dict[str, Any],
    band_order: list[str],
    norm_stats: dict[str, Any] | None,
    label_map: dict[str, Any] | None,
    **extra: Any,
) -> dict[str, Any]:
    """Assemble the checkpoint manifest (what a checkpoint is and how to preprocess)."""
    from .. import __version__

    return {
        "module": module,
        "seed": seed,
        "created": datetime.now(timezone.utc).isoformat(),
        "scd_version": __version__,
        "git_sha": git_sha(),
        "band_order": list(band_order),
        "norm_stats": norm_stats,
        "label_map": label_map,
        "config": config,
        **extra,
    }


def save_checkpoint(
    path: str | Path,
    *,
    epoch: int,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer | None,
    manifest: dict[str, Any],
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "epoch": epoch,
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "manifest": manifest,
        },
        path,
    )
    return path


def load_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module | None = None,
    optimizer: torch.optim.Optimizer | None = None,
    map_location: str | torch.device = "cpu",
) -> dict[str, Any]:
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if model is not None:
        model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    return ckpt


def save_manifest(path: str | Path, manifest: dict[str, Any]) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2))
    return path


def write_done_marker(
    run_dir: str | Path,
    *,
    module: str,
    seed: int,
    epochs_planned: int,
    best_epoch: int,
    best_metric: float,
    metric_key: str,
    epochs_run: int,
    stopped_early: bool,
    fold: int | None = None,
    git_sha: str | None = None,
) -> Path:
    """Write ``done.json`` after a completed training run (used by the orchestrator)."""
    payload = {
        "module": module,
        "seed": seed,
        "fold": fold,
        "epochs_planned": epochs_planned,
        "epochs_run": epochs_run,
        "best_epoch": best_epoch,
        "best_metric": best_metric,
        "metric_key": metric_key,
        "stopped_early": stopped_early,
        "git_sha": git_sha if git_sha is not None else git_sha_short(),
        "finished": datetime.now(timezone.utc).isoformat(),
    }
    path = Path(run_dir) / "done.json"
    path.write_text(json.dumps(payload, indent=2))
    return path


def git_sha_short() -> str | None:
    return git_sha()
