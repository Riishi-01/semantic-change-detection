#!/usr/bin/env python
"""Aggregate the AOI validation pass into ``summary.csv`` and ``report.md``."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from scd.data.worldcover_labels import INDEX_TO_NAME


def _load_selection(path: str | None) -> dict | None:
    if not path:
        return None
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def _fmt_top(items: list[dict], limit: int = 3) -> str:
    parts = [f"{it['from']}->{it['to']}:{it['pixels']}" for it in items[:limit]]
    return "; ".join(parts)


def _selection_line(label: str, sel: dict) -> str:
    if "members" in sel:  # Stage-1 ensemble selection.json
        oof = sel.get("oof_at_tau") or {}
        test = sel.get("test_at_tau") or {}
        members = sel.get("members") or []
        return (
            f"- **{label}:** ensemble `{sel.get('variant')}` — {len(members)} checkpoint(s), "
            f"TTA={bool(sel.get('tta'))}, tau1={float(sel.get('tau1', 0)):.2f}; "
            f"OOF F1 {float(oof.get('f1', 0)):.4f} / IoU {float(oof.get('iou', 0)):.4f}; "
            f"test F1 {float(test.get('f1', 0)):.4f} / IoU {float(test.get('iou', 0)):.4f}"
        )
    return (
        f"- **{label}:** `{sel.get('source_run')}` — epoch {sel.get('best_epoch')}, "
        f"{sel.get('metric_key')} {float(sel.get('metric_value', 0)):.4f} "
        f"(seed {sel.get('seed')}, fold {sel.get('fold')})"
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="configs/aoi_validation.json")
    ap.add_argument("--aoi-root", default="data/real_world_aoi")
    ap.add_argument("--stage1-selection", default=None,
                    help="default: runs/stage1/ensemble_eval/selection.json if present, else runs/stage1/best/selection.json")
    ap.add_argument("--stage2-selection", default="runs/stage2/best/selection.json")
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text())
    root = Path(args.aoi_root)
    rows = []
    for aoi in cfg["aois"]:
        d = root / aoi["name"]
        sm_path, fm_path = d / "summary.json", d / "fetch_manifest.json"
        if not (sm_path.exists() and fm_path.exists()):
            print(f"[skip] {aoi['name']}: missing summary.json or fetch_manifest.json")
            continue
        sm = json.loads(sm_path.read_text())
        fm = json.loads(fm_path.read_text())
        top = sorted(sm["class_frac_of_changed"].items(), key=lambda kv: -kv[1])[:4]
        top_named = [
            (INDEX_TO_NAME.get(int(k) - 1, str(k)), v)
            for k, v in top if v > 0
        ]
        transitions = (sm.get("transitions") or {}).get("top", [])
        counts = sm.get("counts", {})
        rows.append({
            "aoi": aoi["name"], "region": aoi.get("region"), "tile": aoi["tile"],
            "early_date": fm["early"]["date"], "late_date": fm["late"]["date"],
            "scl_bad_early": round(fm["early"]["scl_bad_frac"], 4),
            "scl_bad_late": round(fm["late"]["scl_bad_frac"], 4),
            "nodata_frac": round(sm["nodata_frac"], 4),
            "unchanged_frac": round(sm["unchanged_frac"], 4),
            "changed_frac": round(sm["changed_frac"], 4),
            "ambiguous_frac_of_changed": round(sm["ambiguous_frac_of_changed"], 4),
            "confident_changed_pixels": counts.get("confident_changed"),
            "confident_changed_area_ha": round(sm["areas_ha"]["confident_changed"], 2) if "areas_ha" in sm else None,
            "top_classes": "; ".join(f"{k}:{v:.2f}" for k, v in top_named),
            "top_transitions_from_to": _fmt_top(transitions, 5),
        })

    if not rows:
        raise SystemExit(f"no AOI results under {root}; run fetch_aoi_pair.py and run_inference.py first")

    out_csv = root / "summary.csv"
    with open(out_csv, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    sel1 = _load_selection(args.stage1_selection) if args.stage1_selection else None
    if sel1 is None:
        sel1 = _load_selection("runs/stage1/ensemble_eval/selection.json") or _load_selection("runs/stage1/best/selection.json")
    sel2 = _load_selection(args.stage2_selection)
    md = ["# Real-world AOI validation — summary", ""]
    if sel1 or sel2:
        md += ["## Selected checkpoints", ""]
        for label, sel in (("Stage 1 (change)", sel1), ("Stage 2 (semantic)", sel2)):
            if sel:
                md.append(_selection_line(label, sel))
        md.append("")

    md += [
        "## Per-AOI state summary",
        "",
        "| AOI | region | tile | early | late | nodata | changed | ambiguous/changed | confident changed (ha) | top classes (share of changed) |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        ha = "—" if r["confident_changed_area_ha"] is None else f"{r['confident_changed_area_ha']:.1f}"
        md.append(
            f"| {r['aoi']} | {r['region']} | {r['tile']} | {r['early_date']} | {r['late_date']} | "
            f"{r['nodata_frac']} | {r['changed_frac']} | {r['ambiguous_frac_of_changed']} | "
            f"{ha} | {r['top_classes']} |"
        )

    md += [
        "",
        "## Top predicted transitions (from → to, confident changed pixels)",
        "",
        "| AOI | top transitions (pixels) |",
        "|---|---|",
    ]
    for r in rows:
        md.append(f"| {r['aoi']} | {r['top_transitions_from_to'] or '—'} |")
    md += [
        "",
        "Notes: state codes — 0 unchanged, 1..11 changed→class, 12 ambiguous (Stage-1 change "
        "but Stage-2 confidence below `cmin`), 255 nodata/SCL. `from` is the Stage-2 argmax on "
        "T1 and `to` is the Stage-2 argmax on T2; both are model predictions, not ground truth. "
        "Full per-pixel probability/confidence/class rasters, `changed_pixels.csv.gz`, and "
        "machine-readable `summary.json` / `outputs_manifest.json` are in each AOI directory.",
        "",
    ]
    (root / "report.md").write_text("\n".join(md) + "\n")
    print(f"[aoi] wrote {out_csv} and {root / 'report.md'} ({len(rows)} AOIs)")


if __name__ == "__main__":
    main()
