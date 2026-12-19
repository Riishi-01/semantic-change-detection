"""Tests for the extended DW300 evaluation metric helpers (loaded from the script)."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np
import pytest

_SPEC = importlib.util.spec_from_file_location(
    "evaluate_dynamicworld300_extended", Path("scripts/evaluate_dynamicworld300_extended.py")
)
_m = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_m)


def _sample_cm():
    cm = np.zeros((11, 11), dtype=np.int64)
    cm[0, 0] = 80
    cm[0, 2] = 10
    cm[2, 2] = 60
    cm[2, 0] = 20
    cm[1, 2] = 5
    cm[4, 4] = 30
    cm[4, 5] = 70
    cm[5, 5] = 20
    return cm


def test_metrics_from_cm_matches_manual():
    cm = _sample_cm()
    m = _m.metrics_from_cm(cm)
    # tree IoU = 80/(80 + (10+20) + (80+20) - 80) computed by helper; just check consistency.
    assert m["pixel_acc"] == (80 + 60 + 30 + 20) / cm.sum()
    assert m["mIoU_all"] < m["mIoU"]  # absent classes drag mIoU_all down
    assert len(m["per_class_iou"]) == 11


def test_mapping_sensitivity_subset_reduces_absent_class_drag():
    cm = _sample_cm()
    ms = _m.mapping_sensitivity(cm)
    # Excluding classes with zero IoU (shrubland) raises mIoU over the remaining classes.
    assert ms["exclude_shrubland_snow"]["mIoU"] > ms["nine_class_remap"]["mIoU"]
    assert ms["exclude_shrubland_snow"]["pixel_acc"] > ms["nine_class_remap"]["pixel_acc"]


def test_cluster_bootstrap_ci_contains_mean():
    cm = _sample_cm()
    ci = _m.cluster_bootstrap([cm, cm, cm], n_boot=30, seed=0)
    mm = ci["metrics"]["mIoU"]
    assert mm["ci_low"] <= mm["mean"] <= mm["ci_high"]
    assert ci["n_scenes"] == 3


def test_coverage_selective():
    correct = np.array([1, 0, 1, 1, 0], dtype=bool)
    conf = np.array([0.9, 0.9, 0.4, 0.2, 0.1], dtype=np.float32)
    rows = _m.coverage_selective(correct, conf, [0.5, 0.7])
    assert rows[0]["coverage"] == 0.4
    assert rows[0]["selective_accuracy"] == 0.5
    assert rows[1]["coverage"] == 0.4
