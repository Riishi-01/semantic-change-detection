#!/usr/bin/env python
"""Bundle all deliverables into one archive: trained models, runs, evals, AOI outputs.

Includes:
  - every run directory with ``manifest.json`` (ckpt_best.pt, manifest, done, logs,
    history, per-run report/plots, best/ selection copies);
  - ``runs/aggregate`` (epoch_metrics.csv, run_summary.csv, summary.json/md, curves);
  - AOI outputs (state.tif, review.png, summary.json, model-output rasters,
    changed_pixels.csv.gz, outputs_manifest.json, previews, plus top-level report);
  - ``runs_summary.csv`` and a SHA-256 sidecar next to the archive.

Raw AOI input rasters ``T1.tif`` / ``T2.tif`` are excluded (they are inputs, not outputs).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import tarfile
from pathlib import Path

ARTIFACT_NAMES = ("ckpt_best.pt", "manifest.json", "done.json", "train.log", "history.jsonl",
                  "report.json", "report.md", "selection.json")
AOI_SKIP = {"T1.tif", "T2.tif"}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _arc_base(path: Path) -> str:
    p = path.resolve()
    try:
        return p.relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return p.name


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--aoi-root", default="data/real_world_aoi")
    ap.add_argument("--out", default="outputs_bundle.tar.gz")
    args = ap.parse_args()

    runs_dir = Path(args.runs_dir)
    all_manifest_dirs = sorted({p.parent for p in runs_dir.rglob("manifest.json")})
    # Raw retraining-experiment checkpoints stay on the instance; their summaries/reports
    # are added below as small documentation files.
    run_dirs = [rd for rd in all_manifest_dirs
                if rd.relative_to(runs_dir).parts[0] not in ("experiments", "_pipeline")]
    if not run_dirs:
        raise SystemExit(f"no runs with manifest.json under {runs_dir}")

    rows = []
    for rd in run_dirs:
        man = json.loads((rd / "manifest.json").read_text())
        done_path = rd / "done.json"
        done = json.loads(done_path.read_text()) if done_path.exists() else {}
        metric = man.get("metric", {})
        rows.append({
            "run": rd.relative_to(runs_dir).as_posix(),
            "module": man.get("module"),
            "seed": man.get("seed"),
            "fold": "" if man.get("fold") is None else man.get("fold"),
            "best_epoch": man.get("epoch"),
            "epochs_run": done.get("epochs_run", ""),
            "early_stopped": done.get("stopped_early", ""),
            "metric": "; ".join(f"{k}={v:.4f}" for k, v in metric.items() if isinstance(v, (int, float))),
        })

    out = Path(args.out)
    summary = out.with_name("runs_summary.csv")
    with open(summary, "w", newline="") as fh:
        writer = csv.DictWriter(
            fh, fieldnames=["run", "module", "seed", "fold", "best_epoch", "epochs_run",
                            "early_stopped", "metric"],
        )
        writer.writeheader()
        writer.writerows(rows)

    runs_base = _arc_base(runs_dir)
    aoi_root = Path(args.aoi_root)
    aoi_base = _arc_base(aoi_root)
    added: set[str] = set()
    n_aoi = 0
    n_files = 0

    def _add_file(tar: tarfile.TarFile, path: Path, arcname: str) -> None:
        nonlocal n_files
        if arcname in added or not path.is_file():
            return
        added.add(arcname)
        tar.add(path, arcname=arcname)
        n_files += 1

    with tarfile.open(out, "w:gz", compresslevel=1) as tar:
        tar.add(summary, arcname=summary.name)
        # Every run directory (regular runs + best/ selection copies).
        for rd in run_dirs:
            for f in sorted(rd.rglob("*")):
                if f.is_file() and not f.name.startswith("."):
                    rel = f.relative_to(runs_dir).as_posix()
                    _add_file(tar, f, f"{runs_base}/{rel}")
        # Aggregate tables/plots.
        agg_dir = runs_dir / "aggregate"
        if agg_dir.is_dir():
            for f in sorted(agg_dir.rglob("*")):
                if f.is_file() and not f.name.startswith("."):
                    rel = f.relative_to(runs_dir).as_posix()
                    _add_file(tar, f, f"{runs_base}/{rel}")
        # Stage-1 OOF ensemble/TTA evaluation reports and curves.
        ens_dir = runs_dir / "stage1" / "ensemble_eval"
        if ens_dir.is_dir():
            for f in sorted(ens_dir.rglob("*")):
                if f.is_file() and not f.name.startswith("."):
                    rel = f.relative_to(runs_dir).as_posix()
                    _add_file(tar, f, f"{runs_base}/{rel}")
        # Stage-1 retraining experiment summaries + per-arm OOF reports (no raw checkpoints).
        exp_dir = runs_dir / "experiments"
        if exp_dir.is_dir():
            for name in ("summary.json", "summary.md"):
                p = exp_dir / name
                if p.is_file():
                    _add_file(tar, p, f"{runs_base}/experiments/{name}")
            for sub in sorted(p for p in exp_dir.iterdir() if p.is_dir() and not p.name.startswith("_")):
                for subname in (
                    "oof_eval/report.json", "oof_eval/report.md", "oof_eval/selection.json",
                    "oof_eval/per_city_oof.csv",
                    "ensemble_eval/report.json", "ensemble_eval/report.md", "ensemble_eval/selection.json",
                    "ensemble_eval/per_city_oof.csv", "ensemble_eval/per_city_test.csv",
                    "ensemble_eval/sweep_oof.png", "ensemble_eval/sweep_test.png",
                ):
                    p = sub / subname
                    if p.is_file():
                        _add_file(tar, p, f"{runs_base}/experiments/{sub.name}/{subname}")
        # External ground-truth evaluation reports (Dynamic World 300, OSCD test).
        eval_dir = runs_dir / "eval"
        if eval_dir.is_dir():
            for f in sorted(eval_dir.rglob("*")):
                if f.is_file() and not f.name.startswith("."):
                    rel = f.relative_to(runs_dir).as_posix()
                    _add_file(tar, f, f"{runs_base}/{rel}")
        # AOI outputs.
        if aoi_root.is_dir():
            for top in ("summary.csv", "report.md"):
                p = aoi_root / top
                if p.is_file():
                    _add_file(tar, p, f"{aoi_base}/{top}")
            for d in sorted(p for p in aoi_root.iterdir() if p.is_dir()):
                if not (d / "summary.json").exists() and not (d / "state.tif").exists():
                    continue
                n_aoi += 1
                for f in sorted(d.rglob("*")):
                    if f.is_file() and f.name not in AOI_SKIP and not f.name.startswith("."):
                        rel = f.relative_to(aoi_root).as_posix()
                        _add_file(tar, f, f"{aoi_base}/{rel}")

    digest = _sha256(out)
    checksum = out.with_name(out.name + ".sha256")
    checksum.write_text(f"{digest}  {out.name}\n")
    print(f"[bundle] {out} ({out.stat().st_size / 1e6:.1f} MB) | {len(run_dirs)} runs, "
          f"{n_aoi} AOIs, {n_files} files")
    print(f"[bundle] summary -> {summary}")
    print(f"[bundle] sha256  -> {checksum} ({digest})")


if __name__ == "__main__":
    main()
