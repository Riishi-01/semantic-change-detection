#!/usr/bin/env python
"""Fetch + extract the OSCD dataset (Daudt et al. 2018) from the public mirror.

Uses the same archives + SHA-256 checksums as TorchGeo's OSCD loader, as a small
standalone downloader (no torchgeo dependency). Anonymous HTTPS, ~0.5 GB.
"""

from __future__ import annotations

import argparse
import hashlib
import zipfile
from pathlib import Path

import requests

FILES = {
    "Onera Satellite Change Detection dataset - Images.zip": (
        "https://hf.co/datasets/hkristen/oscd/resolve/4958d786c1389ede1511d91a6ecf1a75c4074933/Onera%20Satellite%20Change%20Detection%20dataset%20-%20Images.zip",
        "940b87887511058a933e67cd6d0e43e2eb825a55d8e79a50983dee7f23003656",
    ),
    "Onera Satellite Change Detection dataset - Train Labels.zip": (
        "https://hf.co/datasets/hkristen/oscd/resolve/4958d786c1389ede1511d91a6ecf1a75c4074933/Onera%20Satellite%20Change%20Detection%20dataset%20-%20Train%20Labels.zip",
        "89fb54cd12ad0dbea6c447528139dec305b865294215434bf6dd170fb8fd3ca5",
    ),
    "Onera Satellite Change Detection dataset - Test Labels.zip": (
        "https://hf.co/datasets/hkristen/oscd/resolve/4958d786c1389ede1511d91a6ecf1a75c4074933/Onera%20Satellite%20Change%20Detection%20dataset%20-%20Test%20Labels.zip",
        "2e195eaa1b788b99fa93ea8073e3780bc0b763000b0c49dbf70548acf1e5d67d",
    ),
}


def sha256sum(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(url: str, dest: Path, expected_sha: str, session: requests.Session) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and sha256sum(dest) == expected_sha:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    with session.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                if chunk:
                    f.write(chunk)
    if sha256sum(tmp) != expected_sha:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"sha256 mismatch for {dest.name}")
    tmp.replace(dest)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/oscd")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    session = requests.Session()

    for name, (url, sha) in FILES.items():
        zip_path = download(url, out / name, sha, session)
        target = out / name.replace(".zip", "")
        if not target.exists():
            with zipfile.ZipFile(zip_path) as zf:
                zf.extractall(out)
        print(f"[oscd] {name} -> {target}")

    (out / "license_note.txt").write_text(
        "OSCD (Onera Satellite Change Detection, Daudt et al. 2018). Licence is ambiguous "
        "across sources (CC BY-NC 4.0 per IEEE DataPort vs CC BY-NC-SA per the dataset site). "
        "Treat as non-commercial; save the licence text you receive at download.\n"
    )


if __name__ == "__main__":
    main()
