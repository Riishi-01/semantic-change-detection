"""Aggregate completed training runs: per-epoch metrics, summaries, plots, selection.

Reads each run's ``history.jsonl`` + ``manifest.json`` (+ ``done.json`` / ``report.json``
when present) and writes, under the output directory:

    epoch_metrics.csv       one flat row per run per epoch (for graphs / notebooks)
    run_summary.csv         one row per run with best val + test metrics
    summary.json            structured run + mean/std aggregates (+ per-class IoU)
    summary.md              human-readable tables
    stage1_training_curves.png / stage2_training_curves.png   mean ± std across runs

``select_best_runs`` / ``freeze_best_runs`` pick the frozen inference checkpoints by
validation score only (Stage 2: val mIoU; Stage 1: val IoU).
"""

from __future__ import annotations

import csv
import json
import math
import shutil
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

BASE_COLUMNS = ["run", "module", "seed", "fold", "epoch", "train_loss", "lr", "epoch_sec"]
PREFERRED_METRICS = {
    "stage2": ["mIoU", "mIoU_support_0.5pct", "pixel_acc", "mIoU_all", "n_patches"],
    "stage1": ["iou", "f1", "precision", "recall", "best_iou", "best_f1",
               "best_precision", "best_recall", "best_threshold"],
}
PRIMARY_VAL_METRICS = {
    "stage2": ["mIoU", "mIoU_support_0.5pct", "pixel_acc"],
    "stage1": ["iou", "f1", "best_iou", "best_f1"],
}
SUMMARY_COLUMNS = [
    "run", "module", "seed", "fold", "best_epoch", "epochs_run", "early_stopped",
    "best_val_mIoU", "best_val_mIoU_support_0.5pct", "best_val_pixel_acc",
    "test_mIoU", "test_mIoU_support_0.5pct", "test_pixel_acc",
    "best_val_iou", "best_val_f1", "best_val_best_iou", "best_val_best_f1",
    "test_best_f1", "test_best_iou", "test_best_threshold",
    "test_f1_at_0.5", "test_iou_at_0.5",
]


def _read_history(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def collect_runs(runs_dir: str | Path) -> list[dict[str, Any]]:
    """Load every run under ``runs_dir`` that has ``history.jsonl`` + ``manifest.json``."""
    runs_dir = Path(runs_dir)
    records: list[dict[str, Any]] = []
    for hist_path in sorted(runs_dir.rglob("history.jsonl")):
        rd = hist_path.parent
        rel = rd.relative_to(runs_dir)
        if any(part.startswith("_") or part == "aggregate" or part == "best" for part in rel.parts):
            continue
        man_path = rd / "manifest.json"
        if not man_path.exists():
            continue
        manifest = json.loads(man_path.read_text())
        done_path = rd / "done.json"
        report_path = rd / "report.json"
        records.append({
            "run": rel.as_posix(),
            "module": manifest.get("module"),
            "seed": manifest.get("seed"),
            "fold": manifest.get("fold"),
            "run_dir": rd,
            "manifest": manifest,
            "history": _read_history(hist_path),
            "done": json.loads(done_path.read_text()) if done_path.exists() else {},
            "report": json.loads(report_path.read_text()) if report_path.exists() else None,
        })
    records.sort(key=lambda r: (str(r["module"]), -1 if r["fold"] is None else int(r["fold"]),
                                -1 if r["seed"] is None else int(r["seed"]), r["run"]))
    return records


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def metric_columns(runs: list[dict[str, Any]]) -> list[str]:
    present: set[str] = set()
    for rec in runs:
        for entry in rec["history"]:
            present.update(k for k, v in entry.items() if k not in BASE_COLUMNS and _is_number(v))
    ordered: list[str] = []
    for module in ("stage2", "stage1"):
        for key in PREFERRED_METRICS[module]:
            if key in present and key not in ordered:
                ordered.append(key)
    ordered.extend(sorted(present - set(ordered)))
    return ordered


def write_epoch_metrics(runs: list[dict[str, Any]], path: str | Path) -> Path:
    """Flatten all per-epoch scalar metrics to one CSV."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    metrics = metric_columns(runs)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=BASE_COLUMNS + metrics)
        writer.writeheader()
        for rec in runs:
            for entry in rec["history"]:
                row: dict[str, Any] = {
                    "run": rec["run"], "module": rec["module"],
                    "seed": rec["seed"], "fold": "" if rec["fold"] is None else rec["fold"],
                }
                for key in BASE_COLUMNS[4:] + metrics:
                    val = entry.get(key)
                    if key in ("train_loss", "lr", "epoch_sec"):
                        row[key] = "" if val is None else val
                    else:
                        row[key] = val if _is_number(val) else ""
                writer.writerow(row)
    return path


def _best_history_entry(rec: dict[str, Any]) -> dict[str, Any]:
    best_epoch = rec["done"].get("best_epoch") or rec["manifest"].get("epoch")
    for entry in rec["history"]:
        if entry.get("epoch") == best_epoch:
            return entry
    return rec["history"][-1] if rec["history"] else {}


def run_summary_row(rec: dict[str, Any]) -> dict[str, Any]:
    """One flat summary row (best validation + test metrics where a report exists)."""
    done = rec["done"]
    manifest = rec["manifest"]
    hbest = _best_history_entry(rec)
    report = rec["report"] or {}
    splits = report.get("splits", {})
    row: dict[str, Any] = {
        "run": rec["run"], "module": rec["module"], "seed": rec["seed"],
        "fold": rec["fold"], "best_epoch": done.get("best_epoch", manifest.get("epoch")),
        "epochs_run": done.get("epochs_run", len(rec["history"])),
        "early_stopped": done.get("stopped_early"),
    }
    if rec["module"] == "stage2":
        val = splits.get("val", {})
        test = splits.get("test", {})
        row.update({
            "best_val_mIoU": val.get("mIoU", manifest.get("metric", {}).get("mIoU")),
            "best_val_mIoU_support_0.5pct": val.get("mIoU_support_0.5pct", hbest.get("mIoU_support_0.5pct")),
            "best_val_pixel_acc": val.get("pixel_acc", hbest.get("pixel_acc")),
            "test_mIoU": test.get("mIoU"),
            "test_mIoU_support_0.5pct": test.get("mIoU_support_0.5pct"),
            "test_pixel_acc": test.get("pixel_acc"),
        })
    else:
        test = splits.get("test", {})
        best = test.get("best", {})
        at_half = test.get("at_0.5", {})
        row.update({
            "best_val_iou": hbest.get("iou", manifest.get("metric", {}).get("iou")),
            "best_val_f1": hbest.get("f1"),
            "best_val_best_iou": hbest.get("best_iou"),
            "best_val_best_f1": hbest.get("best_f1"),
            "test_best_f1": best.get("f1"),
            "test_best_iou": best.get("iou"),
            "test_best_threshold": best.get("threshold"),
            "test_f1_at_0.5": at_half.get("f1"),
            "test_iou_at_0.5": at_half.get("iou"),
        })
    return {col: row.get(col) for col in SUMMARY_COLUMNS}


def _mean_std(values: list[float]) -> dict[str, Any]:
    vals = [float(v) for v in values if v is not None and _is_number(v)]
    if not vals:
        return {"mean": None, "std": None, "n": 0}
    std = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
    return {"mean": float(np.mean(vals)), "std": std, "n": len(vals)}


def _metric_stats(rows: list[dict[str, Any]], keys: list[str]) -> dict[str, dict[str, Any]]:
    return {k: _mean_std([r.get(k) for r in rows]) for k in keys if any(r.get(k) is not None for r in rows)}


def _stage2_class_stats(runs: list[dict[str, Any]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for split in ("val", "test"):
        by_class: dict[str, list[float]] = defaultdict(list)
        for rec in runs:
            report = rec.get("report") or {}
            res = report.get("splits", {}).get(split)
            if not res:
                continue
            named = res.get("per_class_iou_named", {})
            for name, value in named.items():
                by_class[name].append(float(value))
        if by_class:
            out[split] = {name: _mean_std(vals) for name, vals in by_class.items()}
    return out


def summarize_runs(runs: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return per-run rows and structured aggregate stats."""
    rows = [run_summary_row(rec) for rec in runs]
    aggregate: dict[str, Any] = {}

    s2 = [r for r in rows if r["module"] == "stage2"]
    if s2:
        s2_valid_keys = [
            "best_val_mIoU", "best_val_mIoU_support_0.5pct", "best_val_pixel_acc",
            "test_mIoU", "test_mIoU_support_0.5pct", "test_pixel_acc",
        ]
        s2_runs = [rec for rec in runs if rec["module"] == "stage2"]
        aggregate["stage2"] = {
            "n_runs": len(s2),
            "metrics": _metric_stats(s2, s2_valid_keys),
            "per_class_iou": _stage2_class_stats(s2_runs),
        }

    s1 = [r for r in rows if r["module"] == "stage1"]
    if s1:
        s1_keys = [
            "best_val_iou", "best_val_f1", "best_val_best_iou", "best_val_best_f1",
            "test_best_f1", "test_best_iou", "test_best_threshold",
            "test_f1_at_0.5", "test_iou_at_0.5",
        ]
        by_fold: dict[str, Any] = {}
        for fold in sorted({str(r["fold"]) for r in s1}, key=lambda x: (x == "None", x)):
            fold_rows = [r for r in s1 if str(r["fold"]) == fold]
            by_fold[fold] = {"n_runs": len(fold_rows), "metrics": _metric_stats(fold_rows, s1_keys)}
        aggregate["stage1"] = {
            "n_runs": len(s1),
            "metrics": _metric_stats(s1, s1_keys),
            "by_fold": by_fold,
        }
    return rows, aggregate


def _fmt(val: Any, digits: int = 4) -> str:
    if val is None or (isinstance(val, float) and not math.isfinite(val)):
        return "—"
    if isinstance(val, bool):
        return str(val)
    if isinstance(val, (int, np.integer)):
        return str(val)
    return f"{float(val):.{digits}f}"


def _mean_fmt(stat: dict[str, Any] | None, digits: int = 4) -> str:
    if not stat or stat.get("mean") is None:
        return "—"
    return f"{stat['mean']:.{digits}f} ± {stat['std']:.{digits}f}"


def _summary_markdown(rows: list[dict[str, Any]], aggregate: dict[str, Any]) -> str:
    lines = ["# Training runs — aggregate summary", ""]
    s2 = [r for r in rows if r["module"] == "stage2"]
    if s2:
        lines += ["## Stage 2 — WorldCover 11-class U-Net", "",
                  "| run | seed | best epoch | epochs run | early stop | val mIoU | val mIoU (support) | test mIoU | test mIoU (support) | test pixel acc |",
                  "|---|---|---|---|---|---|---|---|---|---|"]
        for r in s2:
            lines.append(
                f"| {r['run']} | {r['seed']} | {_fmt(r['best_epoch'])} | {_fmt(r['epochs_run'])} | "
                f"{_fmt(r['early_stopped'])} | {_fmt(r['best_val_mIoU'])} | {_fmt(r['best_val_mIoU_support_0.5pct'])} | "
                f"{_fmt(r['test_mIoU'])} | {_fmt(r['test_mIoU_support_0.5pct'])} | {_fmt(r['test_pixel_acc'])} |"
            )
        agg = aggregate["stage2"]
        lines += ["", f"**Mean ± std across {agg['n_runs']} seeds**", "",
                  "| metric | mean ± std |", "|---|---|"]
        for key, label in [
            ("best_val_mIoU", "val mIoU"), ("best_val_mIoU_support_0.5pct", "val mIoU (support ≥0.5%)"),
            ("best_val_pixel_acc", "val pixel acc"), ("test_mIoU", "test mIoU"),
            ("test_mIoU_support_0.5pct", "test mIoU (support ≥0.5%)"), ("test_pixel_acc", "test pixel acc"),
        ]:
            if key in agg["metrics"]:
                lines.append(f"| {label} | {_mean_fmt(agg['metrics'][key])} |")
        pc = agg.get("per_class_iou", {})
        if pc:
            lines += ["", "### Per-class IoU (mean ± std across seeds)", ""]
            for split in ("val", "test"):
                if split not in pc:
                    continue
                lines += [f"**{split}**", "", "| class | IoU |", "|---|---|"]
                for name, stat in pc[split].items():
                    lines.append(f"| {name} | {_mean_fmt(stat)} |")
                lines.append("")

    s1 = [r for r in rows if r["module"] == "stage1"]
    if s1:
        lines += ["## Stage 1 — OSCD Siamese change U-Net", "",
                  "| run | fold | seed | best epoch | epochs run | early stop | val IoU | val best IoU | test best F1 | test best IoU | best thr | test F1@0.5 |",
                  "|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in s1:
            lines.append(
                f"| {r['run']} | {_fmt(r['fold'])} | {r['seed']} | {_fmt(r['best_epoch'])} | {_fmt(r['epochs_run'])} | "
                f"{_fmt(r['early_stopped'])} | {_fmt(r['best_val_iou'])} | {_fmt(r['best_val_best_iou'])} | "
                f"{_fmt(r['test_best_f1'])} | {_fmt(r['test_best_iou'])} | {_fmt(r['test_best_threshold'], 2)} | "
                f"{_fmt(r['test_f1_at_0.5'])} |"
            )
        agg = aggregate["stage1"]
        lines += ["", f"**Mean ± std across {agg['n_runs']} runs**", "",
                  "| metric | mean ± std |", "|---|---|"]
        for key, label in [
            ("best_val_iou", "val IoU@0.5"), ("best_val_f1", "val F1@0.5"),
            ("best_val_best_iou", "val best IoU"), ("best_val_best_f1", "val best F1"),
            ("test_best_f1", "test best F1"), ("test_best_iou", "test best IoU"),
            ("test_best_threshold", "test best threshold"), ("test_f1_at_0.5", "test F1@0.5"),
            ("test_iou_at_0.5", "test IoU@0.5"),
        ]:
            if key in agg["metrics"]:
                lines.append(f"| {label} | {_mean_fmt(agg['metrics'][key], 2 if key == 'test_best_threshold' else 4)} |")
        if agg.get("by_fold"):
            lines += ["", "### Per-fold test best F1 / IoU", "", "| fold | runs | test best F1 | test best IoU |", "|---|---|---|---|"]
            for fold, info in agg["by_fold"].items():
                m = info["metrics"]
                lines.append(f"| {fold} | {info['n_runs']} | {_mean_fmt(m.get('test_best_f1'))} | {_mean_fmt(m.get('test_best_iou'))} |")
        lines.append("")
    return "\n".join(lines) + "\n"


def write_run_summary(rows: list[dict[str, Any]], path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if row.get(k) is None else row[k]) for k in SUMMARY_COLUMNS})
    return path


def _aggregate_history(runs: list[dict[str, Any]], metric_keys: list[str]) -> dict[str, Any]:
    """Per-epoch mean/std over runs for each scalar key in ``metric_keys``."""
    epochs = sorted({int(h["epoch"]) for rec in runs for h in rec["history"] if "epoch" in h})
    out: dict[str, Any] = {"epochs": epochs}
    for key in ["train_loss", *metric_keys]:
        means, stds = [], []
        for ep in epochs:
            vals = []
            for rec in runs:
                for h in rec["history"]:
                    if int(h.get("epoch", -1)) == ep and _is_number(h.get(key)):
                        vals.append(float(h[key]))
                        break
            if vals:
                means.append(float(np.mean(vals)))
                stds.append(float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0)
            else:
                means.append(float("nan"))
                stds.append(float("nan"))
        out[key] = {"mean": means, "std": stds}
    return out


def plot_aggregate_curves(runs: list[dict[str, Any]], out_dir: str | Path) -> list[Path]:
    """Write one aggregate training-curves PNG per stage (mean ± std bands)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for module in ("stage2", "stage1"):
        subset = [rec for rec in runs if rec["module"] == module and rec["history"]]
        if not subset:
            continue
        available = set()
        for rec in subset:
            for h in rec["history"]:
                available.update(k for k, v in h.items() if _is_number(v))
        keys = [k for k in PRIMARY_VAL_METRICS[module] if k in available]
        agg = _aggregate_history(subset, keys)
        epochs = agg["epochs"]

        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 4.5))
        for ax, key, title in [(ax0, "train_loss", "train loss"), ]:
            mean = np.asarray(agg[key]["mean"], dtype=float)
            std = np.asarray(agg[key]["std"], dtype=float)
            ax.plot(epochs, mean, marker="o", markersize=3, label=key)
            ax.fill_between(epochs, mean - std, mean + std, alpha=0.2)
            ax.set_xlabel("epoch")
            ax.set_title(title)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        for key in keys:
            mean = np.asarray(agg[key]["mean"], dtype=float)
            std = np.asarray(agg[key]["std"], dtype=float)
            ax1.plot(epochs, mean, marker="o", markersize=3, label=key)
            ax1.fill_between(epochs, mean - std, mean + std, alpha=0.15)
        ax1.set_xlabel("epoch")
        ax1.set_title("validation metrics (mean ± std across runs)")
        ax1.grid(alpha=0.3)
        if keys:
            ax1.legend(fontsize=8)
        fig.suptitle(f"{module} — {len(subset)} runs")
        fig.tight_layout()
        path = out_dir / f"{module}_training_curves.png"
        fig.savefig(path, dpi=130)
        plt.close(fig)
        paths.append(path)
    return paths


def aggregate(runs_dir: str | Path, out_dir: str | Path | None = None,
              *, make_plots: bool = True) -> dict[str, Any]:
    """Run the full aggregation and return the summary dict."""
    runs_dir = Path(runs_dir)
    out_dir = Path(out_dir) if out_dir is not None else runs_dir / "aggregate"
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = collect_runs(runs_dir)
    if not runs:
        raise RuntimeError(f"no runs with history.jsonl + manifest.json under {runs_dir}")

    epoch_csv = write_epoch_metrics(runs, out_dir / "epoch_metrics.csv")
    rows, aggregates = summarize_runs(runs)
    summary_csv = write_run_summary(rows, out_dir / "run_summary.csv")
    summary = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "runs_dir": str(runs_dir),
        "runs": [{k: v for k, v in row.items()} for row in rows],
        "aggregate": aggregates,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2, default=str))
    (out_dir / "summary.md").write_text(_summary_markdown(rows, aggregates))
    plot_paths = plot_aggregate_curves(runs, out_dir) if make_plots else []
    return {
        "n_runs": len(runs),
        "epoch_metrics": str(epoch_csv),
        "run_summary": str(summary_csv),
        "summary_json": str(out_dir / "summary.json"),
        "summary_md": str(out_dir / "summary.md"),
        "plots": [str(p) for p in plot_paths],
        "aggregate": aggregates,
    }


def select_best_runs(runs_dir: str | Path, *, require_done: bool = True) -> dict[str, dict[str, Any]]:
    """Pick the best completed run per stage by validation metric only."""
    runs_dir = Path(runs_dir)
    best: dict[str, dict[str, Any]] = {}
    for module, metric_key in (("stage2", "mIoU"), ("stage1", "iou")):
        candidates: list[dict[str, Any]] = []
        for rec in collect_runs(runs_dir):
            if rec["module"] != module:
                continue
            rd: Path = rec["run_dir"]
            if require_done and not (rd / "done.json").exists():
                continue
            if not (rd / "ckpt_best.pt").exists():
                continue
            value = rec["manifest"].get("metric", {}).get(metric_key)
            if value is None and rec["history"]:
                vals = [float(h[metric_key]) for h in rec["history"] if _is_number(h.get(metric_key))]
                value = max(vals) if vals else None
            if value is None:
                continue
            candidates.append({"record": rec, "metric_value": float(value), "metric_key": metric_key})
        if not candidates:
            continue
        # Highest validation metric; deterministic tie-break by run name.
        chosen = sorted(candidates, key=lambda c: (-c["metric_value"], c["record"]["run"]))[0]
        rec = chosen["record"]
        best[module] = {
            "module": module,
            "run": rec["run"],
            "run_dir": str(rec["run_dir"]),
            "seed": rec["seed"],
            "fold": rec["fold"],
            "best_epoch": rec["done"].get("best_epoch", rec["manifest"].get("epoch")),
            "metric_key": metric_key,
            "metric_value": chosen["metric_value"],
        }
    return best


def freeze_best_runs(runs_dir: str | Path, *, require_done: bool = True) -> dict[str, Any]:
    """Copy the selected checkpoints/manifests to ``<runs_dir>/<stage>/best/``."""
    runs_dir = Path(runs_dir)
    chosen = select_best_runs(runs_dir, require_done=require_done)
    frozen: dict[str, Any] = {}
    for module in ("stage1", "stage2"):
        if module not in chosen:
            raise RuntimeError(f"no completed {module} run with a checkpoint under {runs_dir}")
        info = chosen[module]
        src = Path(info["run_dir"])
        dst = runs_dir / module / "best"
        dst.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src / "ckpt_best.pt", dst / "ckpt_best.pt")
        shutil.copy2(src / "manifest.json", dst / "manifest.json")
        selection = {
            "module": module,
            "source_run": info["run"],
            "source_run_dir": info["run_dir"],
            "seed": info["seed"],
            "fold": info["fold"],
            "best_epoch": info["best_epoch"],
            "metric_key": info["metric_key"],
            "metric_value": info["metric_value"],
            "selection_rule": "highest validation metric among completed runs (test split not used)",
            "copied_at": datetime.now(timezone.utc).isoformat(),
            "checkpoint_sha256": _sha256(dst / "ckpt_best.pt"),
        }
        (dst / "selection.json").write_text(json.dumps(selection, indent=2))
        frozen[module] = selection
    return frozen


def _sha256(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()
