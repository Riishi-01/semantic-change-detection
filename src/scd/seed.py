"""Deterministic seeding helpers."""

from __future__ import annotations

import os
import random

import numpy as np
import torch


def seed_everything(seed: int, deterministic: bool = False) -> None:
    """Seed Python, NumPy and PyTorch RNGs.

    ``deterministic`` enables best-effort determinism; it can raise or silently no-op
    on some backends, so it is off by default. Bitwise determinism is not guaranteed on
    Apple MPS.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        try:
            torch.use_deterministic_algorithms(True)
        except RuntimeError:  # pragma: no cover - backend dependent
            pass


def make_worker_init_fn(seed: int):
    """Return a DataLoader ``worker_init_fn`` giving each worker its own seed."""

    def _init(worker_id: int) -> None:
        torch.manual_seed(seed + worker_id)
        np.random.seed(seed + worker_id)
        random.seed(seed + worker_id)

    return _init
