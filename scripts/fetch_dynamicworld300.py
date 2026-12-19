#!/usr/bin/env python
"""Download the Dynamic World 300 test split (expert labels + Sentinel-2 L2A + SCL).

Dataset: https://huggingface.co/datasets/fatmur/dynamicworld-300 (CC-BY-4.0)
Only ``processed/tiles.parquet``, ``labels.yaml`` and ``processed/<split>/`` are fetched
(no train/val imagery); the test split is ~150-250 MB. Writes a fetch manifest with the
resolved Hugging Face commit SHA and file checksums under ``<out>/fetch_manifest.json``.

Usage:
    python scripts/fetch_dynamicworld300.py --out data/eval_dynamicworld300
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

from scd.eval_external import (
    DEFAULT_SELECT_BANDS,
    DW300_IGNORE_CODES,
    RAW_BANDS,
    dw300_class_mapping,
)

DEFAULT_REPO = "fatmur/dynamicworld-300"


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_tiles(path: Path) -> list[dict]:
    try:
        import pyarrow.parquet as pq
    except ImportError as exc:  # pragma: no cover - environment check
        raise SystemExit("pyarrow is required: pip install -e '.[eval]' (or pip install pyarrow)") from exc
    table = pq.read_table(path)
    return table.to_pylist()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--revision", default="main")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out", default="data/eval_dynamicworld300")
    args = ap.parse_args()

    try:
        from huggingface_hub import HfApi, snapshot_download
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("huggingface_hub is required: pip install -e '.[eval]'") from exc

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    patterns = [
        "processed/tiles.parquet",
        "labels.yaml",
        "README.md",
        f"processed/{args.split}/image/**",
        f"processed/{args.split}/label/**",
        f"processed/{args.split}/scl/**",
    ]
    print(f"[dw300] repo={args.repo} revision={args.revision} split={args.split} -> {out}", flush=True)
    snapshot_download(
        repo_id=args.repo, repo_type="dataset", revision=args.revision,
        allow_patterns=patterns, local_dir=str(out),
    )

    commit_sha = None
    try:
        commit_sha = HfApi().dataset_info(args.repo, revision=args.revision).sha
    except Exception as exc:  # network/API hiccup should not hide a completed download
        print(f"[dw300] warning: could not resolve commit sha: {exc}", flush=True)

    tiles_path = out / "processed" / "tiles.parquet"
    if not tiles_path.exists():
        raise SystemExit(f"missing {tiles_path} after download")
    rows = [r for r in _read_tiles(tiles_path) if r.get("split") == args.split]
    with_assets = []
    missing = []
    for r in rows:
        rels = [r.get("image"), r.get("target"), r.get("scl")]
        if not all(rels):
            continue
        paths = [out / "processed" / rel for rel in rels]
        if all(p.exists() for p in paths):
            with_assets.append(r)
        else:
            missing.append({"image": r.get("image"), "target": r.get("target"), "scl": r.get("scl")})
    if not with_assets:
        raise SystemExit(f"no {args.split} rows with image+target+scl under {out}")

    all_files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "fetch_manifest.json")
    total_bytes = sum(p.stat().st_size for p in all_files)
    manifest = {
        "dataset": "dynamicworld300",
        "source": "https://huggingface.co/datasets/" + args.repo,
        "license": "CC-BY-4.0",
        "repo_id": args.repo,
        "revision": args.revision,
        "commit_sha": commit_sha,
        "split": args.split,
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "n_rows_in_split": len(rows),
        "n_with_assets": len(with_assets),
        "n_missing_assets": len(missing),
        "missing_assets": missing,
        "n_files": len(all_files),
        "total_bytes": total_bytes,
        "total_mb": round(total_bytes / 1e6, 2),
        "tiles_parquet_sha256": _sha256(tiles_path),
        "raw_bands": list(RAW_BANDS),
        "select_bands": list(DEFAULT_SELECT_BANDS),
        "label_ignore_codes": list(DW300_IGNORE_CODES),
        "class_mapping": dw300_class_mapping(),
        "files": {
            "tiles": "processed/tiles.parquet",
            "image_dir": f"processed/{args.split}/image",
            "label_dir": f"processed/{args.split}/label",
            "scl_dir": f"processed/{args.split}/scl",
        },
    }
    (out / "fetch_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(
        f"[dw300] ready: {len(with_assets)}/{len(rows)} {args.split} scenes with assets, "
        f"{len(all_files)} files, {total_bytes / 1e6:.1f} MB, commit={commit_sha}",
        flush=True,
    )


if __name__ == "__main__":
    main()
