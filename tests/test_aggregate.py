"""Tests for run aggregation, curves, and best-checkpoint selection."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from scd.aggregate import aggregate, collect_runs, freeze_best_runs, select_best_runs


def _make_run(root: Path, rel: str, module: str, seed: int, fold: int | None,
              metric_values: list[float], test_metric: float) -> Path:
    rd = root / rel
    rd.mkdir(parents=True, exist_ok=True)
    key = "mIoU" if module == "stage2" else "iou"
    hist = []
    for epoch, val in enumerate(metric_values, start=1):
        if module == "stage2":
            entry = {"epoch": epoch, "train_loss": 1.0 / epoch, "lr": 3e-4, "epoch_sec": 1.5,
                     "mIoU": val, "mIoU_support_0.5pct": val + 0.2, "pixel_acc": 0.9,
                     "n_patches": 10, "per_class_iou": {"0": val}, "support": {"0": 0.5}}
        else:
            entry = {"epoch": epoch, "train_loss": 1.0 / epoch, "lr": 3e-4, "epoch_sec": 1.0,
                     "iou": val, "f1": val + 0.05, "precision": 0.8, "recall": 0.7,
                     "best_iou": val + 0.02, "best_f1": val + 0.07, "best_threshold": 0.5}
        hist.append(entry)
        with open(rd / "history.jsonl", "a") as fh:
            fh.write(json.dumps(entry) + "\n")
    best_epoch = max(range(len(metric_values)), key=lambda i: metric_values[i]) + 1
    manifest = {"module": module, "seed": seed, "fold": fold, "epoch": best_epoch,
                "metric": {key: max(metric_values)}, "norm_stats": {}, "label_map": {}}
    (rd / "manifest.json").write_text(json.dumps(manifest))
    (rd / "ckpt_best.pt").write_bytes(b"ckpt-" + rel.encode())
    (rd / "done.json").write_text(json.dumps({
        "module": module, "seed": seed, "fold": fold, "best_epoch": best_epoch,
        "best_metric": max(metric_values), "epochs_run": len(metric_values),
        "stopped_early": False,
    }))
    if module == "stage2":
        report = {"module": module, "splits": {
            "val": {"mIoU": max(metric_values), "mIoU_support_0.5pct": max(metric_values) + 0.2,
                    "pixel_acc": 0.9, "per_class_iou_named": {"tree_cover": 0.9}},
            "test": {"mIoU": test_metric, "mIoU_support_0.5pct": test_metric + 0.2,
                     "pixel_acc": 0.89, "per_class_iou_named": {"tree_cover": 0.88}},
        }}
    else:
        report = {"module": module, "splits": {"test": {
            "best": {"f1": test_metric, "iou": test_metric - 0.05, "threshold": 0.5,
                     "precision": 0.8, "recall": 0.7},
            "at_0.5": {"f1": test_metric - 0.01, "iou": test_metric - 0.06, "threshold": 0.5},
        }}}
    (rd / "report.json").write_text(json.dumps(report))
    return rd


def test_aggregate_and_selection(tmp_path):
    runs = tmp_path / "runs"
    _make_run(runs, "stage2/s0", "stage2", 0, None, [0.40, 0.45, 0.44], 0.42)
    _make_run(runs, "stage2/s1", "stage2", 1, None, [0.38, 0.43, 0.50], 0.46)
    _make_run(runs, "stage1/f0_s0", "stage1", 0, 0, [0.30, 0.35], 0.33)
    _make_run(runs, "stage1/f1_s0", "stage1", 0, 1, [0.31, 0.40], 0.38)

    recs = collect_runs(runs)
    assert [r["run"] for r in recs] == ["stage1/f0_s0", "stage1/f1_s0", "stage2/s0", "stage2/s1"]

    res = aggregate(runs, runs / "aggregate", make_plots=True)
    assert res["n_runs"] == 4
    for p in (res["epoch_metrics"], res["run_summary"], res["summary_json"], res["summary_md"]):
        assert Path(p).exists()
    assert len(res["plots"]) == 2  # stage1 + stage2 curves

    with open(res["epoch_metrics"]) as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 3 + 3 + 2 + 2
    assert rows[0]["run"] == "stage1/f0_s0" and rows[0]["iou"] != ""
    # Stage-specific metrics stay blank for the other stage.
    assert next(r for r in rows if r["run"] == "stage2/s0")["iou"] == ""

    summary = json.loads(Path(res["summary_json"]).read_text())
    s2 = summary["aggregate"]["stage2"]
    assert s2["n_runs"] == 2
    assert abs(s2["metrics"]["test_mIoU"]["mean"] - 0.44) < 1e-9
    assert s2["metrics"]["test_mIoU"]["std"] > 0
    assert s2["per_class_iou"]["test"]["tree_cover"]["mean"] == 0.88
    assert summary["aggregate"]["stage1"]["n_runs"] == 2
    assert "by_fold" in summary["aggregate"]["stage1"]
    md = Path(res["summary_md"]).read_text()
    assert "Stage 2" in md and "Mean ± std" in md and "stage1/f1_s0" in md

    # Selection by validation metric only (s1 has higher val mIoU than s0 despite reports).
    chosen = select_best_runs(runs)
    assert chosen["stage2"]["run"] == "stage2/s1"
    assert chosen["stage2"]["metric_value"] == 0.50
    assert chosen["stage1"]["run"] == "stage1/f1_s0"

    frozen = freeze_best_runs(runs)
    best = runs / "stage2" / "best"
    assert (best / "ckpt_best.pt").read_bytes() == b"ckpt-stage2/s1"
    assert json.loads((best / "selection.json").read_text())["source_run"] == "stage2/s1"
    assert frozen["stage1"]["source_run"] == "stage1/f1_s0"
    # aggregating again ignores best/ copies (no history.jsonl there)
    assert len(collect_runs(runs)) == 4
