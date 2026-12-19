"""Tests for metrics (confusion matrix, binary change, per-class IoU)."""

import torch

from scd.metrics import (
    change_metrics,
    confusion_matrix,
    iou,
    mean_iou,
    per_class_iou,
    pixel_accuracy,
    precision_recall_f1,
)


def test_confusion_matrix():
    target = torch.tensor([0, 1, 1, 0])
    pred = torch.tensor([0, 1, 0, 0])
    cm = confusion_matrix(pred, target, num_classes=2)
    assert cm.tolist() == [[2, 0], [1, 1]]


def test_confusion_matrix_ignores_index():
    target = torch.tensor([0, 1, 255, 0])
    pred = torch.tensor([0, 1, 1, 0])  # the 255 pixel would be a false positive if counted
    cm = confusion_matrix(pred, target, num_classes=2, ignore_index=255)
    assert cm.sum() == 3  # ignore pixel excluded


def test_binary_perfect():
    cm = torch.tensor([[10, 0], [0, 5]])
    p, r, f1 = precision_recall_f1(cm, 1)
    assert p == 1.0 and r == 1.0 and f1 == 1.0


def test_all_unchanged_baseline():
    # Predict no change anywhere -> recall and F1 for the change class are 0.
    target = torch.tensor([[0, 0, 1, 1]])
    pred = torch.tensor([[0, 0, 0, 0]])
    m = change_metrics(pred, target)
    assert m["f1"] == 0.0
    assert m["recall"] == 0.0
    assert m["precision"] == 0.0


def test_iou_known_value():
    cm = torch.tensor([[10, 2], [3, 5]])
    # IoU = TP / (TP + FP + FN) = 5 / (5 + 2 + 3) = 0.5
    assert abs(iou(cm, 1) - 0.5) < 1e-6


def test_per_class_iou_and_accuracy():
    cm = torch.tensor([[8, 1], [1, 8]])
    pc = per_class_iou(cm)
    assert torch.allclose(pc, torch.tensor([8 / 10, 8 / 10]))
    assert abs(mean_iou(cm) - 0.8) < 1e-6
    assert abs(pixel_accuracy(cm) - 16 / 18) < 1e-6
