#!/usr/bin/env python
"""OOF evaluation of Stage-1 checkpoint ensembles + TTA, with OOF-only tau selection.

Protocol:
  * OOF = all 14 OSCD *train* cities; each city is predicted only by the 3 seed models
    of the fold that held that city out. No test data enters ensemble/threshold choice.
  * Test = official 10-city OSCD test split, evaluated once for the selected config.
  * Thresholds 0.05..0.95; tau1 is selected on OOF (max F1). Test-best thresholds are
    reported for reference only.

Outputs under ``--out-dir``: report.json, report.md, sweep_oof.png, sweep_test.png,
selection.json (selected variant, members, tau1, tta).
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import torch

from scd.config import Config
from scd.data.oscd_dataset import OscdDataset
from scd.evaluate import sweep_threshold
from scd.models.factory import build_model
from scd.report import _sweep_plot
from scd.stage1_ensemble import (
    Stage1Member,
    best_threshold_row,
    binary_metrics_from_probs,
    stage1_ensemble_probs,
)
from scd.training.checkpoint import load_checkpoint

THRESHOLDS = [round(0.05 * i, 2) for i in range(1, 20)]  # 0.05 .. 0.95


def _device(name: str) -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _load_members(runs_dir: Path, cfg: Config, device: torch.device, folds: list[int], seeds: list[int]):
    members: dict[tuple[int, int], Stage1Member] = {}
    val_regions: dict[int, list[str]] = {}
    paths: dict[tuple[int, int], str] = {}
    for f in folds:
        for s in seeds:
            rd = runs_dir / f"f{f}_s{s}"
            ckpt_path = rd / "ckpt_best.pt"
            ckpt = load_checkpoint(ckpt_path, map_location="cpu")
            man = ckpt["manifest"]
            if man.get("module") != "stage1":
                raise SystemExit(f"{ckpt_path} is not a stage1 checkpoint")
            model = build_model(cfg)
            model.load_state_dict(ckpt["model"])
            model.to(device).eval()
            members[(f, s)] = Stage1Member(name=f"f{f}_s{s}", model=model, norm_stats=man["norm_stats"])
            paths[(f, s)] = str(ckpt_path)
            vr = list(man.get("val_regions", []))
            if f in val_regions and val_regions[f] != vr:
                raise SystemExit(f"fold {f} val_regions differ between seeds: {val_regions[f]} vs {vr}")
            val_regions[f] = vr
    return members, val_regions, paths


def _load_scenes(ds: OscdDataset, only: set[str] | None = None):
    scenes = {}
    for i, region in enumerate(ds.regions):
        if only is not None and region not in only:
            continue
        t1, t2, mask = ds[i]
        scenes[region] = (t1, t2, mask)
    return scenes


def _eval_maps(city_probs: dict[str, np.ndarray], scenes: dict, thresholds: list[float]) -> dict[str, Any]:
    cities = sorted(city_probs)
    probs = [torch.from_numpy(city_probs[c].astype(np.float32))[None] for c in cities]
    masks = [scenes[c][2].long() for c in cities]
    rows, _ = sweep_threshold(probs, masks, thresholds)
    return {
        "n_cities": len(cities),
        "cities": cities,
        "at_0.5": binary_metrics_from_probs(probs, masks, 0.5),
        "best_by_f1": best_threshold_row(rows, "f1"),
        "best_by_iou": best_threshold_row(rows, "iou"),
        "sweep": rows,
    }


def _mean_maps(maps: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    cities = sorted(maps[0])
    return {c: np.mean([m[c] for m in maps], axis=0).astype(np.float32) for c in cities}


def _fmt_row(row: dict[str, Any], key_prefix: str = "") -> str:
    def g(name, default=0.0):
        return float(row.get(key_prefix + name, row.get(name, default)))
    return (f"F1 {g('f1'):.4f} | IoU {g('iou'):.4f} | P {g('precision'):.4f} | "
            f"R {g('recall'):.4f} | thr {float(row['threshold']):.2f}")


def _markdown(report: dict[str, Any]) -> str:
    sel = report["selected"]
    lines = [
        "# Stage 1 — OOF ensemble + TTA evaluation",
        "",
        f"- **Generated:** {report['generated']}",
        f"- **OOF protocol:** 14 OSCD train cities; each city predicted only by the 3 seeds of the fold that held it out; threshold chosen on OOF only.",
        f"- **Test protocol:** official 10-city OSCD test split, never used for ensemble or threshold selection.",
        f"- **Selected config:** `{sel['variant']}` | `tau1` = **{sel['tau1']:.2f}** (OOF max F1) | TTA = {sel['tta']}",
        f"- **Selected OOF:** {_fmt_row(sel['oof_at_tau'], '')}",
        (f"- **Selected test:** {_fmt_row(sel['test_at_tau'], '')}" if sel.get("test_at_tau") else
         "- **Test:** skipped (`--oof-only` arm-selection mode)"),
        "",
        "## OOF variants",
        "",
        "| variant | F1@0.5 | IoU@0.5 | F1@tau* | IoU@tau* | P@tau* | R@tau* | tau* |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name, res in report["oof"].items():
        a = res["at_0.5"]
        t = res["at_selected_tau"]
        lines.append(
            f"| {name} | {a['f1']:.4f} | {a['iou']:.4f} | {t['f1']:.4f} | {t['iou']:.4f} | "
            f"{t['precision']:.4f} | {t['recall']:.4f} | {t['threshold']:.2f} |"
        )
    if report["test"]:
        lines += [
            "",
            "## Test variants",
            "",
            f"`tau*` = {sel['tau1']:.2f} selected on OOF; `test-best` columns are oracle reference only.",
            "",
            "| variant | F1@0.5 | IoU@0.5 | F1@tau* | IoU@tau* | P@tau* | R@tau* | test-best F1 (ref) | test-best tau (ref) |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for name, res in report["test"].items():
            a = res["at_0.5"]
            t = res["at_selected_tau"]
            b = res["best_by_f1"]
            lines.append(
                f"| {name} | {a['f1']:.4f} | {a['iou']:.4f} | {t['f1']:.4f} | {t['iou']:.4f} | "
                f"{t['precision']:.4f} | {t['recall']:.4f} | {b['f1']:.4f} | {b['threshold']:.2f} |"
            )
    lines += [
        "",
        "## Notes",
        "",
        "- Baseline frozen checkpoint for AOI v1 was `f0_s2` at threshold 0.50 (test F1 0.4261 / IoU 0.2707).",
        "- `selected.json` records the chosen member checkpoints, `tau1` and TTA flag for `configs/inference.yaml`.",
        "- Test-best thresholds are shown only as a diagnostic and are not used for selection.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/stage1_oscd.yaml")
    ap.add_argument("--runs-dir", default="runs/stage1")
    ap.add_argument("--out-dir", default="runs/stage1/ensemble_eval")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--folds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    ap.add_argument("--oof-only", action="store_true",
                    help="only compute OOF metrics (used for experiment arm selection; skips test split)")
    args = ap.parse_args()

    cfg = Config.from_yaml(args.config)
    device = _device(args.device)
    runs_dir = Path(args.runs_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[stage1-ens] device={device} folds={args.folds} seeds={args.seeds}", flush=True)

    members, val_regions, paths = _load_members(runs_dir, cfg, device, args.folds, args.seeds)
    train_ds = OscdDataset(cfg.data_root, "train")
    test_ds = OscdDataset(cfg.data_root, "test")
    all_train = set(train_ds.regions)

    # OOF city -> fold mapping from manifests (verify partition of all train cities).
    oof_regions: list[str] = []
    for f in args.folds:
        oof_regions.extend(val_regions[f])
    if sorted(oof_regions) != sorted(all_train):
        raise SystemExit(
            f"fold val_regions do not partition the train cities: {sorted(oof_regions)} vs {sorted(all_train)}"
        )
    scenes_oof = _load_scenes(train_ds)
    print(f"[stage1-ens] OOF cities={len(scenes_oof)} test cities={len(test_ds.regions)}", flush=True)

    # ---- OOF probability maps: each city only from its held-out fold's models ----
    oof_seed: dict[int, dict[str, np.ndarray]] = {s: {} for s in args.seeds}
    oof_seed_tta: dict[int, dict[str, np.ndarray]] = {s: {} for s in args.seeds}
    for f in args.folds:
        t_fold = time.perf_counter()
        for city in val_regions[f]:
            t1, t2, _ = scenes_oof[city]
            for s in args.seeds:
                mem = members[(f, s)]
                p = stage1_ensemble_probs([mem], t1, t2, device, window=cfg.window_size,
                                          stride=cfg.stride, tta=False)[0].numpy()
                oof_seed[s][city] = p
                p_tta = stage1_ensemble_probs([mem], t1, t2, device, window=cfg.window_size,
                                              stride=cfg.stride, tta=True)[0].numpy()
                oof_seed_tta[s][city] = p_tta
        print(f"[stage1-ens] OOF fold {f} done ({len(val_regions[f])} cities, "
              f"{time.perf_counter()-t_fold:.1f}s)", flush=True)

    oof_maps: dict[str, dict[str, np.ndarray]] = {}
    for s in args.seeds:
        oof_maps[f"oof_seed{s}_notta"] = oof_seed[s]
    oof_maps["oof_seed_ens_notta"] = _mean_maps([oof_seed[s] for s in args.seeds])
    oof_maps["oof_seed_ens_tta"] = _mean_maps([oof_seed_tta[s] for s in args.seeds])

    oof_results = {name: _eval_maps(maps, scenes_oof, THRESHOLDS) for name, maps in oof_maps.items()}
    best_oof_name = max(oof_results, key=lambda n: (oof_results[n]["best_by_f1"]["f1"],
                                                    oof_results[n]["best_by_f1"]["iou"]))
    tau1 = float(oof_results[best_oof_name]["best_by_f1"]["threshold"])
    tta_selected = best_oof_name.endswith("_tta")
    for name, res in oof_results.items():
        maps = oof_maps[name]
        cities = sorted(maps)
        res["at_selected_tau"] = binary_metrics_from_probs(
            [torch.from_numpy(maps[c].astype(np.float32))[None] for c in cities],
            [scenes_oof[c][2].long() for c in cities], tau1,
        )
    print(f"[stage1-ens] OOF selected variant={best_oof_name} tau1={tau1:.2f} "
          f"F1={oof_results[best_oof_name]['at_selected_tau']['f1']:.4f} "
          f"IoU={oof_results[best_oof_name]['at_selected_tau']['iou']:.4f}", flush=True)

    suffix = "tta" if tta_selected else "notta"
    if best_oof_name == "oof_seed_ens_notta" or best_oof_name == "oof_seed_ens_tta":
        selected_test_name = f"all{len(args.folds) * len(args.seeds)}_ens_{suffix}"
        selected_keys = [(f, s) for f in args.folds for s in args.seeds]
    else:
        # per-seed pooled OOF variant: oof_seed{s}_notta
        seed_pick = int(best_oof_name.split("_")[2].replace("seed", ""))
        selected_test_name = f"seed{seed_pick}_fold_ens_{suffix}"
        selected_keys = [(f, seed_pick) for f in args.folds]
    selected_members = [{"run": f"f{f}_s{s}", "path": paths[(f, s)]} for f, s in selected_keys]

    test_results: dict[str, Any] = {}
    if not args.oof_only:
        # ---- Test probability maps: all members on the official 10-city test split ----
        scenes_test = _load_scenes(test_ds)
        test_member: dict[tuple[int, int, bool], dict[str, np.ndarray]] = {}
        for f in args.folds:
            for s in args.seeds:
                for tta in (False, True):
                    t_m = time.perf_counter()
                    maps = {}
                    for city, (t1, t2, _) in scenes_test.items():
                        maps[city] = stage1_ensemble_probs([members[(f, s)]], t1, t2, device,
                                                           window=cfg.window_size, stride=cfg.stride,
                                                           tta=tta)[0].numpy()
                    test_member[(f, s, tta)] = maps
                    print(f"[stage1-ens] test f{f}_s{s} tta={tta} done ({time.perf_counter()-t_m:.1f}s)",
                          flush=True)

        test_maps: dict[str, dict[str, np.ndarray]] = {}
        if (0, 2) in members:
            test_maps["selected_f0_s2_notta"] = test_member[(0, 2, False)]
            test_maps["selected_f0_s2_tta"] = test_member[(0, 2, True)]
        for f in args.folds:
            for tta, sfx in ((False, "notta"), (True, "tta")):
                test_maps[f"fold{f}_seed_ens_{sfx}"] = _mean_maps(
                    [test_member[(f, s, tta)] for s in args.seeds]
                )
        for tta, sfx in ((False, "notta"), (True, "tta")):
            test_maps[f"all{len(args.folds) * len(args.seeds)}_ens_{sfx}"] = _mean_maps(
                [test_member[(f, s, tta)] for f in args.folds for s in args.seeds]
            )
            for s in args.seeds:
                test_maps[f"seed{s}_fold_ens_{sfx}"] = _mean_maps(
                    [test_member[(f, s, tta)] for f in args.folds]
                )

        test_results = {name: _eval_maps(maps, scenes_test, THRESHOLDS) for name, maps in test_maps.items()}
        for name, res in test_results.items():
            maps = test_maps[name]
            cities = sorted(maps)
            res["at_selected_tau"] = binary_metrics_from_probs(
                [torch.from_numpy(maps[c].astype(np.float32))[None] for c in cities],
                [scenes_test[c][2].long() for c in cities], tau1,
            )

    selected = {
        "variant": best_oof_name,
        "test_variant": selected_test_name if test_results else None,
        "tta": tta_selected,
        "tau1": tau1,
        "selection_rule": "max F1 on pooled 14-city OOF threshold sweep; test split not used",
        "folds": list(args.folds),
        "seeds": list(args.seeds),
        "members": selected_members,
        "oof_at_tau": oof_results[best_oof_name]["at_selected_tau"],
        "test_at_tau": test_results[selected_test_name]["at_selected_tau"] if test_results else None,
        "baseline_f0_s2_test_at_0.5": (
            test_results["selected_f0_s2_notta"]["at_0.5"]
            if "selected_f0_s2_notta" in test_results else None
        ),
    }
    report = {
        "generated": datetime.now(timezone.utc).isoformat(),
        "config": str(args.config),
        "window_size": cfg.window_size,
        "stride": cfg.stride,
        "thresholds": THRESHOLDS,
        "oof_protocol": "14 OSCD train cities; each predicted only by the held-out fold's seed models",
        "test_protocol": "official 10-city OSCD test split",
        "oof": oof_results,
        "test": test_results,
        "selected": selected,
    }
    (out_dir / "report.json").write_text(json.dumps(report, indent=2, default=str))
    (out_dir / "report.md").write_text(_markdown(report))
    (out_dir / "selection.json").write_text(json.dumps(selected, indent=2, default=str))

    try:
        _sweep_plot(oof_results[best_oof_name]["sweep"], out_dir / "sweep_oof.png",
                    f"OOF sweep — {best_oof_name}")
        if test_results:
            _sweep_plot(test_results[selected_test_name]["sweep"], out_dir / "sweep_test.png",
                        f"Test sweep — {selected_test_name} (tau={tau1:.2f})")
    except Exception as exc:
        print(f"[stage1-ens] plot warning: {exc}", flush=True)

    print(_markdown(report))
    print(f"[stage1-ens] done in {time.perf_counter()-t0:.1f}s -> {out_dir}", flush=True)


if __name__ == "__main__":
    main()
