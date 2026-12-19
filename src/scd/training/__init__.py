"""Training utilities: generic engine and self-describing checkpoints."""

from .checkpoint import build_manifest, load_checkpoint, save_checkpoint, save_manifest
from .engine import TrainResult, make_warmup_cosine, train
from .monitor import append_history, plot_curves

__all__ = [
    "TrainResult",
    "append_history",
    "build_manifest",
    "load_checkpoint",
    "make_warmup_cosine",
    "plot_curves",
    "save_checkpoint",
    "save_manifest",
    "train",
]
