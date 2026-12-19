#!/usr/bin/env python
"""Automated GPU pipeline: parallel training -> reports -> aggregate -> AOI -> bundle.

Run detached so SSH drops do not matter, e.g. on the Vast.ai instance:

    nohup bash -c 'export PATH=/venv/main/bin:$PATH; \\
      python scripts/run_gpu_pipeline.py --all' > runs/_pipeline/launcher.log 2>&1 &

Phases (each resumable; completed training runs with ``done.json`` are skipped):
    train      Stage 2 seeds concurrently, then Stage 1 folds x seeds concurrently
    report     make_report.py on every completed run (val + test metrics/plots)
    aggregate  per-epoch CSV, run summary, mean +/- std tables, aggregate curves
    aoi        freeze best val checkpoints -> inference on all AOIs -> aoi_report.py
    bundle     collect_outputs.py -> outputs_bundle.tar.gz + checksum + summary

Pipeline log: ``<runs-dir>/_pipeline/pipeline.log``; per-job stdout:
``<runs-dir>/_pipeline/jobs/<job>.out``.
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
ALL_PHASES = ("train", "report", "aggregate", "aoi", "eval", "bundle")


def _setup_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("pipeline")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("%(asctime)s | %(levelname)-7s | pipeline | %(message)s", "%Y-%m-%d %H:%M:%S")
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    logger.propagate = False
    return logger


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _archive_partial(run_dir: Path, archive_root: Path) -> Path | None:
    if not run_dir.exists():
        return None
    if not any(run_dir.iterdir()):
        shutil.rmtree(run_dir, ignore_errors=True)
        return None
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    dest = archive_root / f"{run_dir.parent.name}_{run_dir.name}-{stamp}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    n = 1
    while dest.exists():
        dest = archive_root / f"{run_dir.parent.name}_{run_dir.name}-{stamp}-{n}"
        n += 1
    shutil.move(str(run_dir), str(dest))
    return dest


def run_command(cmd: list[str], log_file: Path, env: dict[str, str]) -> tuple[int, float]:
    log_file.parent.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    with open(log_file, "w", encoding="utf-8") as out:
        out.write("$ " + " ".join(cmd) + "\n")
        out.flush()
        proc = subprocess.run([sys.executable, *cmd], cwd=ROOT, stdout=out, stderr=subprocess.STDOUT, env=env)
    return proc.returncode, time.perf_counter() - start


def run_jobs(jobs: list[dict], concurrency: int, log: logging.Logger, env: dict[str, str],
             job_log_dir: Path) -> list[dict]:
    """Run pending jobs concurrently; return failed jobs."""
    pending = [j for j in jobs if not j.get("skip")]
    for job in jobs:
        if job.get("skip"):
            log.info("[skip] %s (%s)", job["name"], job.get("skip_reason", "already complete"))
    if not pending:
        log.info("no pending jobs")
        return []

    failures: list[dict] = []

    def _one(job: dict) -> dict:
        out = job_log_dir / f"{job['name'].replace('/', '_')}.out"
        log.info("[start] %s | log %s", job["name"], out)
        rc, dt = run_command(job["cmd"], out, env)
        job = {**job, "rc": rc, "elapsed": dt, "log": str(out)}
        if rc == 0:
            log.info("[done]  %s | %.1fs", job["name"], dt)
        else:
            log.error("[FAIL]  %s | rc=%d after %.1fs | see %s", job["name"], rc, dt, out)
        return job

    with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as ex:
        futures = [ex.submit(_one, job) for job in pending]
        for fut in as_completed(futures):
            res = fut.result()
            if res["rc"] != 0:
                failures.append(res)
    failures.sort(key=lambda j: j["name"])
    return failures


def _plan_train_jobs(args: argparse.Namespace, runs_dir: Path, archive_root: Path,
                     log: logging.Logger) -> list[dict]:
    jobs: list[dict] = []

    def _add(name: str, run_dir: Path, cmd: list[str], stage: str) -> None:
        done = (run_dir / "done.json").exists() and (run_dir / "ckpt_best.pt").exists()
        if done:
            jobs.append({"name": name, "stage": stage, "cmd": cmd, "skip": True,
                         "skip_reason": "done.json + ckpt_best.pt present"})
            return
        archived = _archive_partial(run_dir, archive_root) if run_dir.exists() else None
        if archived:
            log.info("[partial] moved incomplete %s -> %s", run_dir, archived)
        jobs.append({"name": name, "stage": stage, "cmd": cmd, "skip": False})

    for seed in args.seeds:
        rd = runs_dir / "stage2" / f"s{seed}"
        _add(f"train_stage2/s{seed}", rd, [
            "scripts/train_stage2.py",
            "--config", "configs/stage2_worldcover.yaml",
            "--run-dir", str(rd), "--seed", str(seed),
            "--epochs", str(args.stage2_epochs),
            "--early-stop-patience", str(args.patience),
            "--device", args.device, "--num-workers", str(args.workers),
        ], "stage2")
    for fold in args.folds:
        for seed in args.seeds:
            rd = runs_dir / "stage1" / f"f{fold}_s{seed}"
            _add(f"train_stage1/f{fold}_s{seed}", rd, [
                "scripts/train_stage1.py",
                "--config", "configs/stage1_oscd.yaml",
                "--run-dir", str(rd), "--fold", str(fold), "--seed", str(seed),
                "--epochs", str(args.stage1_epochs),
                "--early-stop-patience", str(args.patience),
                "--device", args.device, "--num-workers", str(args.workers),
            ], "stage1")
    return jobs


def phase_train(args: argparse.Namespace, runs_dir: Path, log: logging.Logger, env: dict[str, str]) -> bool:
    archive_root = runs_dir / "_pipeline" / "partial"
    job_log_dir = runs_dir / "_pipeline" / "jobs"
    jobs = _plan_train_jobs(args, runs_dir, archive_root, log)

    s2 = [j for j in jobs if j["stage"] == "stage2"]
    s1 = [j for j in jobs if j["stage"] == "stage1"]
    log.info("=== PHASE train: stage2=%d jobs (concurrency %d), stage1=%d jobs (concurrency %d) ===",
             len(s2), args.concurrency, len(s1), args.concurrency)

    failed_s2 = run_jobs(s2, args.concurrency, log, env, job_log_dir)
    if failed_s2:
        log.error("Stage 2 training failures: %s", [j["name"] for j in failed_s2])
        return False
    failed_s1 = run_jobs(s1, args.concurrency, log, env, job_log_dir)
    if failed_s1:
        log.error("Stage 1 training failures: %s", [j["name"] for j in failed_s1])
        return False
    return True


def phase_report(args: argparse.Namespace, runs_dir: Path, log: logging.Logger, env: dict[str, str]) -> bool:
    from scd.aggregate import collect_runs

    job_log_dir = runs_dir / "_pipeline" / "jobs"
    runs = collect_runs(runs_dir)
    jobs: list[dict] = []
    for rec in runs:
        rd: Path = rec["run_dir"]
        if not (rd / "ckpt_best.pt").exists() or not (rd / "done.json").exists():
            continue
        report = rd / "report.json"
        fresh = report.exists() and report.stat().st_mtime >= (rd / "ckpt_best.pt").stat().st_mtime
        name = f"report/{rec['run']}"
        if fresh:
            jobs.append({"name": name, "skip": True, "skip_reason": "fresh report.json"})
            continue
        jobs.append({
            "name": name, "skip": False,
            "cmd": ["scripts/make_report.py", "--checkpoint", str(rd / "ckpt_best.pt"), "--device", args.device],
        })
    log.info("=== PHASE report: %d runs ===", len(jobs))
    failures = run_jobs(jobs, args.report_concurrency, log, env, job_log_dir)
    if failures:
        log.error("Report failures: %s", [j["name"] for j in failures])
        return False
    return True


def phase_aggregate(args: argparse.Namespace, runs_dir: Path, log: logging.Logger) -> bool:
    from scd.aggregate import aggregate

    log.info("=== PHASE aggregate ===")
    try:
        res = aggregate(runs_dir)
    except Exception as exc:
        log.exception("aggregate failed: %s", exc)
        return False
    log.info("aggregate: %d runs -> %s (summary: %s)", res["n_runs"], res["epoch_metrics"], res["summary_md"])
    return True


def phase_aoi(args: argparse.Namespace, runs_dir: Path, log: logging.Logger, env: dict[str, str]) -> bool:
    from scd.aggregate import freeze_best_runs

    job_log_dir = runs_dir / "_pipeline" / "jobs"
    log.info("=== PHASE aoi ===")
    try:
        frozen = freeze_best_runs(runs_dir)
    except Exception as exc:
        log.exception("checkpoint selection failed: %s", exc)
        return False
    for module in ("stage1", "stage2"):
        info = frozen[module]
        log.info("frozen %s <- %s (epoch %s, %s=%.4f)", module, info["source_run"],
                 info["best_epoch"], info["metric_key"], info["metric_value"])

    cfg = json.loads((ROOT / "configs" / "aoi_validation.json").read_text())
    aoi_root = Path(args.aoi_root)
    failures: list[str] = []
    for aoi in cfg["aois"]:
        name = aoi["name"]
        d = aoi_root / name
        cmd = [
            "scripts/run_inference.py", "--config", "configs/inference.yaml",
            "--t1", str(d / "T1.tif"), "--t2", str(d / "T2.tif"),
            "--scl1", str(d / "SCL1.tif"), "--scl2", str(d / "SCL2.tif"),
            "--out", str(d / "state.tif"),
            "--review-out", str(d / "review.png"),
            "--summary-out", str(d / "summary.json"),
            "--device", args.device,
        ]
        if args.no_extra_outputs:
            cmd.append("--no-extra-outputs")
        rc, dt = run_command(cmd, job_log_dir / f"aoi_{name}.out", env)
        if rc == 0:
            log.info("[done]  aoi/%s | %.1fs", name, dt)
        else:
            log.error("[FAIL]  aoi/%s | rc=%d after %.1fs", name, rc, dt)
            failures.append(name)
    if failures:
        log.error("AOI inference failures: %s", failures)
        return False
    rc, dt = run_command(
        ["scripts/aoi_report.py", "--config", "configs/aoi_validation.json", "--aoi-root", str(aoi_root)],
        job_log_dir / "aoi_report.out", env,
    )
    if rc != 0:
        log.error("aoi_report failed rc=%d", rc)
        return False
    log.info("[done]  aoi_report | %.1fs", dt)
    return True


def phase_eval(args: argparse.Namespace, runs_dir: Path, log: logging.Logger, env: dict[str, str]) -> bool:
    """Independent ground-truth eval: Dynamic World 300 (Stage 2) + OSCD test (Stage 1)."""
    job_log_dir = runs_dir / "_pipeline" / "jobs"
    log.info("=== PHASE eval ===")
    ckpt1 = runs_dir / "stage1" / "best" / "ckpt_best.pt"
    ckpt2 = runs_dir / "stage2" / "best" / "ckpt_best.pt"
    if not ckpt1.exists() or not ckpt2.exists():
        log.error("frozen best checkpoints missing (%s, %s); run the aoi phase first", ckpt1, ckpt2)
        return False
    tiles = ROOT / "data" / "eval_dynamicworld300" / "processed" / "tiles.parquet"
    if not tiles.exists():
        log.error("Dynamic World 300 not downloaded (%s missing); run scripts/fetch_dynamicworld300.py", tiles)
        return False

    rc1, dt1 = run_command([
        "scripts/make_report.py", "--checkpoint", str(ckpt1), "--splits", "test",
        "--out-dir", str(runs_dir / "eval" / "oscd_test"), "--device", args.device,
    ], job_log_dir / "eval_oscd_test.out", env)
    if rc1 == 0:
        log.info("[done]  eval/oscd_test | %.1fs", dt1)
    else:
        log.error("[FAIL]  eval/oscd_test | rc=%d after %.1fs", rc1, dt1)

    rc2, dt2 = run_command([
        "scripts/evaluate_dynamicworld300.py", "--config", "configs/external_eval.yaml",
        "--checkpoint", str(ckpt2), "--out-dir", str(runs_dir / "eval" / "dynamicworld300"),
        "--device", args.device,
    ], job_log_dir / "eval_dynamicworld300.out", env)
    if rc2 == 0:
        log.info("[done]  eval/dynamicworld300 | %.1fs", dt2)
    else:
        log.error("[FAIL]  eval/dynamicworld300 | rc=%d after %.1fs", rc2, dt2)
    return rc1 == 0 and rc2 == 0


def phase_bundle(args: argparse.Namespace, runs_dir: Path, log: logging.Logger, env: dict[str, str]) -> bool:
    log.info("=== PHASE bundle ===")
    rc, dt = run_command([
        "scripts/collect_outputs.py",
        "--runs-dir", str(runs_dir),
        "--aoi-root", str(args.aoi_root),
        "--out", str(args.bundle),
    ], runs_dir / "_pipeline" / "jobs" / "bundle.out", env)
    if rc != 0:
        log.error("bundle failed rc=%d (see %s)", rc, runs_dir / "_pipeline" / "jobs" / "bundle.out")
        return False
    log.info("[done]  bundle -> %s | %.1fs", args.bundle, dt)
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phases", nargs="+", choices=[*ALL_PHASES, "all"], default=["all"])
    ap.add_argument("--all", action="store_true", help="run all phases (same as --phases all)")
    ap.add_argument("--runs-dir", default="runs")
    ap.add_argument("--aoi-root", default="data/real_world_aoi")
    ap.add_argument("--bundle", default="outputs_bundle.tar.gz")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--concurrency", type=int, default=3, help="concurrent training jobs")
    ap.add_argument("--report-concurrency", type=int, default=2)
    ap.add_argument("--workers", type=int, default=4, help="DataLoader workers per training job")
    ap.add_argument("--stage2-epochs", type=int, default=150)
    ap.add_argument("--stage1-epochs", type=int, default=200)
    ap.add_argument("--patience", type=int, default=30, help="early stopping patience for both stages")
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--no-extra-outputs", action="store_true",
                    help="AOI inference: only state/review/summary (skip probability rasters etc.)")
    args = ap.parse_args()

    phases = list(ALL_PHASES) if args.all or "all" in args.phases else list(dict.fromkeys(args.phases))
    runs_dir = Path(args.runs_dir)
    if not runs_dir.is_absolute():
        runs_dir = ROOT / runs_dir
    # Keep relative paths for subprocess commands but run them from ROOT; log paths absolute.
    log = _setup_logger(runs_dir / "_pipeline" / "pipeline.log")
    log.info("pipeline start | phases=%s | device=%s | concurrency=%d | workers=%d", phases, args.device,
             args.concurrency, args.workers)
    log.info("args: %s", json.dumps(vars(args), sort_keys=True, default=str))

    env = os.environ.copy()
    env.setdefault("OMP_NUM_THREADS", str(args.workers))
    env.setdefault("MKL_NUM_THREADS", str(args.workers))
    env.setdefault("MPLBACKEND", "Agg")
    # Pre-warm matplotlib's font cache once so concurrent runs don't race building it.
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # noqa: F401
    except Exception as exc:
        log.warning("matplotlib prewarm failed: %s", exc)

    ok = True
    for phase in phases:
        started = time.perf_counter()
        if phase == "train":
            ok = phase_train(args, runs_dir, log, env)
        elif phase == "report":
            ok = phase_report(args, runs_dir, log, env)
        elif phase == "aggregate":
            ok = phase_aggregate(args, runs_dir, log)
        elif phase == "aoi":
            ok = phase_aoi(args, runs_dir, log, env)
        elif phase == "eval":
            ok = phase_eval(args, runs_dir, log, env)
        elif phase == "bundle":
            ok = phase_bundle(args, runs_dir, log, env)
        log.info("phase %s: %s (%.1fs)", phase, "OK" if ok else "FAILED", time.perf_counter() - started)
        if not ok:
            log.error("pipeline stopped at phase %s", phase)
            raise SystemExit(1)

    log.info("pipeline complete at %s", _now())


if __name__ == "__main__":
    main()
