"""Tests for persistent training monitoring (history + curves)."""

import json

from scd.training.monitor import append_history, plot_curves


def test_append_history_and_plot(tmp_path):
    history = []
    for epoch, (loss, miou) in enumerate([(1.0, 0.30), (0.80, 0.40), (0.60, 0.45)], start=1):
        entry = {"epoch": epoch, "train_loss": loss, "lr": 1e-3, "mIoU": miou, "pixel_acc": 0.8}
        append_history(tmp_path / "history.jsonl", entry)
        history.append(entry)

    lines = (tmp_path / "history.jsonl").read_text().strip().splitlines()
    assert len(lines) == 3
    assert json.loads(lines[-1])["mIoU"] == 0.45

    path = tmp_path / "curves.png"
    plot_curves(history, path, title="stage2")
    assert path.exists() and path.stat().st_size > 1000
