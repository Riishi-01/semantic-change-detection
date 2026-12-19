#!/usr/bin/env python
"""Run small, OOF-selected Stage-1 retraining arms (seed 0 x 3 folds each).

Arms (single-variable changes vs the locked Stage-1 baseline):
  A_regularisation : lr 1e-4, weight_decay 1e-2, dropout 0.25
  B_augmentation   : radiometric jitter 0.15, Gaussian noise std 0.05 (plus dihedral)
  C_loss_recall    : Dice-heavy loss 0.3 BCE / 0.7 Dice, pos_weight cap 20

Each arm trains 3 fold models (concurrency 3 on one GPU), then evaluates them OOF-only
(each fold model on its held-out cities) with threshold sweep chosen on OOF. The test
split is not touched by this script. Writes ``<out-root>/summary.json`` + ``summary.md``.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

ARMS: dict[str, dict] = {
    "A_regularisation": {
        "label": "lower LR + stronger weight decay/dropout",
        "flags": ["--lr", "1e-4", "--weight-decay", "1e-2", "--dropout", "0.25"],
    },
    "B_augmentation": {
        "label": "radiometric jitter + Gaussian noise + dihedral",
        "flags": ["--radiometric-jitter", "0.15", "--noise-std", "0.05"],
    },
    "C_loss_recall": {
        "label": "Dice-heavy loss + pos_weight cap 20",
        "flags": ["--dice-weight", "0.7", "--pos-weight-cap", "20"],
    },
}


def _setup_logger(path: Path) -> logging.Logger:
    path.parent.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("stage1_exp")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | exp | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    log.addHandler(fh)
    log.addHandler(sh)
    log.propagate = False
    return log


def _run(cmd: list[str], log_file: Path, env: dict[str, str]) -> tuple[int, float]:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with open(log_file, "w", encoding="utf-8") as out:
        out.write("$ " + " ".join(cmd) + "\n")
        out.flush()
        p = subprocess.run([sys.executable, *cmd], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=env)
    return p.returncode, time.perf_counter() - t0


def _load_json(path: Path) -> dict:
    return json.loads(path.read_text()) if path.exists() else {}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/stage1_oscd.yaml")
    ap.add_argument("--out-root", default="runs/experiments")
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--arms", nargs="+", choices=list(ARMS), default=list(ARMS))
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--concurrency", type=int, default=3)
    args = ap.parse_args()

    out_root = (ROOT / args.out_root) if not Path(args.out_root).is_absolute() else Path(args.out_root)
    pipe = out_root / "_pipeline"
    jobs_dir = pipe / "jobs"
    log = _setup_logger(pipe / "experiments.log")
    log.info("stage1 experiments start | arms=%s folds=%s seed=%d epochs=%d patience=%d",
             args.arms, args.folds, args.seed, args.epochs, args.patience)
    env = os.environ.copy()
    env.setdefault("MPLBACKEND", "Agg")
    env.setdefault("OMP_NUM_THREADS", str(args.num_workers))

    baseline_report_path = ROOT / "runs" / "stage1" / "ensemble_eval" / "report.json"
    baseline_report = _load_json(baseline_report_path)
    baseline_seed0 = baseline_report.get("oof", {}).get("oof_seed0_notta", {})
    summary: dict[str, dict] = {}

    for arm in args.arms:
        arm_root = out_root / arm
        stage1_root = arm_root / "stage1"
        jobs: list[dict] = []
        for f in args.folds:
            rd = stage1_root / f"f{f}_s{args.seed}"
            done = (rd / "done.json").exists() and (rd / "ckpt_best.pt").exists()
            if not done and rd.exists():
                partial_root = out_root / "_partial"
                partial_root.mkdir(parents=True, exist_ok=True)
                dest = partial_root / f"{arm}_f{f}_s{args.seed}-{datetime.now().strftime('%Y%m%d-%H%M%S')}"
                shutil.move(str(rd), str(dest))
                log.info("[partial] moved %s -> %s", rd, dest)
            cmd = [
                "scripts/train_stage1.py", "--config", args.config,
                "--run-dir", str(rd), "--fold", str(f), "--seed", str(args.seed),
                "--epochs", str(args.epochs), "--early-stop-patience", str(args.patience),
                *ARMS[arm]["flags"], "--device", args.device, "--num-workers", str(args.num_workers),
            ]
            jobs.append({"name": f"{arm}/f{f}_s{args.seed}", "cmd": cmd, "skip": done, "run_dir": rd})

        pending = [j for j in jobs if not j["skip"]]
        for j in jobs:
            if j["skip"]:
                log.info("[skip] %s (done)", j["name"])
        if pending:
            log.info("=== arm %s: training %d jobs (concurrency %d) ===", arm, len(pending), args.concurrency)

            def _train_one(job: dict) -> dict:
                out = jobs_dir / f"{job['name'].replace('/', '_')}.out"
                log.info("[start] %s", job["name"])
                rc, dt = _run(job["cmd"], out, env)
                if rc == 0:
                    log.info("[done]  %s | %.1fs", job["name"], dt)
                else:
                    log.error("[FAIL]  %s | rc=%d after %.1fs | %s", job["name"], rc, dt, out)
                return {**job, "rc": rc, "elapsed": dt, "log": str(out)}

            failed = []
            with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as ex:
                futs = [ex.submit(_train_one, j) for j in pending]
                for fut in as_completed(futs):
                    res = fut.result()
                    if res["rc"] != 0:
                        failed.append(res)
            if failed:
                log.error("arm %s training failed: %s", arm, [j["name"] for j in failed])
                summary[arm] = {"label": ARMS[arm]["label"], "flags": ARMS[arm]["flags"], "error": "training failed"}
                continue

        # OOF-only evaluation of the 3 fold models (seed 0).
        eval_dir = arm_root / "oof_eval"
        eval_log = jobs_dir / f"eval_{arm}.out"
        rc, dt = _run([
            "scripts/evaluate_stage1_ensemble.py", "--config", args.config,
            "--runs-dir", str(stage1_root), "--out-dir", str(eval_dir),
            "--seeds", str(args.seed), "--oof-only", "--device", args.device,
        ], eval_log, env)
        if rc != 0:
            log.error("arm %s OOF eval failed rc=%d (%s)", arm, rc, eval_log)
            summary[arm] = {"label": ARMS[arm]["label"], "flags": ARMS[arm]["flags"], "error": "eval failed"}
            continue
        sel = _load_json(eval_dir / "selection.json")
        runs = []
        for f in args.folds:
            d = stage1_root / f"f{f}_s{args.seed}" / "done.json"
            if d.exists():
                info = json.loads(d.read_text())
                runs.append({"fold": f, "epochs_run": info.get("epochs_run"),
                             "best_epoch": info.get("best_epoch"),
                             "early_stopped": info.get("stopped_early")})
        oof_at_tau = sel.get("oof_at_tau", {})
        # Also grab the @0.5 row for the selected variant from report.json.
        rep = _load_json(eval_dir / "report.json")
        at_half = rep.get("oof", {}).get(sel.get("variant", ""), {}).get("at_0.5", {})
        summary[arm] = {
            "label": ARMS[arm]["label"],
            "flags": ARMS[arm]["flags"],
            "selected_oof_variant": sel.get("variant"),
            "tau1": sel.get("tau1"),
            "tta": sel.get("tta"),
            "oof_f1_at_0.5": at_half.get("f1"),
            "oof_iou_at_0.5": at_half.get("iou"),
            "oof_f1_at_tau": oof_at_tau.get("f1"),
            "oof_iou_at_tau": oof_at_tau.get("iou"),
            "oof_precision_at_tau": oof_at_tau.get("precision"),
            "oof_recall_at_tau": oof_at_tau.get("recall"),
            "runs": runs,
            "eval_seconds": round(dt, 1),
        }
        log.info("arm %s OOF: tau=%.2f F1=%.4f IoU=%.4f (F1@0.5 %.4f IoU@0.5 %.4f)",
                 arm, float(sel.get("tau1", 0)), float(oof_at_tau.get("f1", 0)),
                 float(oof_at_tau.get("iou", 0)), float(at_half.get("f1", 0)),
                 float(at_half.get("iou", 0)))

    out = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "seed": args.seed,
        "folds": args.folds,
        "epochs": args.epochs,
        "patience": args.patience,
        "baseline_seed0_oof": baseline_seed0,
        "note": "OOF-only arm selection; official test split not evaluated here.",
        "arms": summary,
    }
    (out_root / "summary.json").write_text(json.dumps(out, indent=2, default=str))
    if baseline_seed0:
        b05 = baseline_seed0.get("at_0.5", {})
        bb = baseline_seed0.get("best_by_f1", {})
        base_line = (
            f"tau {bb.get('threshold', 0):.2f} — best F1 {bb.get('f1', 0):.4f}, IoU {bb.get('iou', 0):.4f}; "
            f"F1@0.5 {b05.get('f1', 0):.4f}, IoU@0.5 {b05.get('iou', 0):.4f}"
        )
    else:
        base_line = "not found"
    lines = [
        "# Stage 1 retraining experiments — OOF-only comparison (seed 0, 3 folds)",
        "",
        f"Baseline seed-0 OOF reference (existing checkpoint set, no TTA): {base_line}",
        "",
        "| arm | change | tau | F1@0.5 | IoU@0.5 | F1@tau | IoU@tau | P@tau | R@tau | epochs run (folds) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for arm, info in summary.items():
        if "error" in info:
            lines.append(f"| {arm} | {info['label']} | — | — | — | — | — | — | — | ERROR: {info['error']} |")
            continue
        eps = ", ".join(str(r["epochs_run"]) for r in info.get("runs", []))
        lines.append(
            f"| {arm} | {info['label']} | {info['tau1']:.2f} | {info['oof_f1_at_0.5']:.4f} | "
            f"{info['oof_iou_at_0.5']:.4f} | {info['oof_f1_at_tau']:.4f} | {info['oof_iou_at_tau']:.4f} | "
            f"{info['oof_precision_at_tau']:.4f} | {info['oof_recall_at_tau']:.4f} | {eps} |"
        )
    (out_root / "summary.md").write_text("\n".join(lines) + "\n")
    log.info("experiments complete -> %s / %s", out_root / "summary.json", out_root / "summary.md")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
