#!/usr/bin/env python
"""Fetch Sentinel-2 L2A COGs + ESA WorldCover 2020 tiles over anonymous HTTPS.

Sources (verified reachable without an account):
  - Sentinel-2 L2A COGs : https://sentinel-cogs.s3.us-west-2.amazonaws.com/sentinel-s2-l2a-cogs/
  - ESA WorldCover 2020 : https://esa-worldcover.s3.eu-central-1.amazonaws.com/v100/2020/map/

For each AOI tile it lists the summer 2020 granules, reads ``eo:cloud_cover`` from the
granule metadata JSON, picks the clearest granule, and downloads B02/B03/B04/B08/SCL
plus the covering WorldCover 3x3 degree tile. A manifest records what was chosen.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import requests

from scd.data.download import DEFAULT_CHUNK, parallel_download

S2_COGS = "https://sentinel-cogs.s3.us-west-2.amazonaws.com"
WC_BASE = "https://esa-worldcover.s3.eu-central-1.amazonaws.com"
BANDS = ["B02", "B03", "B04", "B08", "SCL"]
DEFAULT_TILES = ["32ULV", "32ULU"]  # same UTM zone -> contiguous, no cross-zone overlap
MONTHS = [6, 7, 8, 9]  # summer 2020


def tile_prefix(tile: str) -> str:
    """'32ULV' -> '32/U/LV' (the sentinel-cogs path layout)."""
    return f"{tile[:2]}/{tile[2]}/{tile[3:]}"


def _get(url: str, **kwargs):
    resp = requests.get(url, timeout=kwargs.pop("timeout", 120), **kwargs)
    resp.raise_for_status()
    return resp


def list_granules(tile: str, year: int, months: list[int]) -> list[tuple[int, str]]:
    """Return (month, granule_name) pairs for a tile over the given months."""
    prefix = f"sentinel-s2-l2a-cogs/{tile_prefix(tile)}/{year}/"
    out: list[tuple[int, str]] = []
    for m in months:
        url = f"{S2_COGS}/?list-type=2&prefix={prefix}{m}/&delimiter=/&max-keys=100"
        xml = _get(url).text
        for g in re.findall(r"<Prefix>([^<]+)</Prefix>", xml):
            name = g.rstrip("/").split("/")[-1]
            if name and not name.endswith(f"{year}/{m}"):
                out.append((m, name))
    return out


def pick_cloud_free_granule(tile: str, year: int, months: list[int]) -> dict | None:
    """Lowest ``eo:cloud_cover`` granule for a tile."""
    best: dict | None = None
    for m, name in list_granules(tile, year, months):
        if not name.startswith("S2"):
            continue
        gpath = f"sentinel-s2-l2a-cogs/{tile_prefix(tile)}/{year}/{m}/{name}"
        try:
            meta = _get(f"{S2_COGS}/{gpath}/{name}.json").json()
        except Exception:
            continue
        cloud = meta.get("properties", {}).get("eo:cloud_cover")
        if cloud is None:
            continue
        if best is None or cloud < best["cloud"]:
            best = {"tile": tile, "granule": name, "month": m, "cloud": cloud,
                    "bbox": meta.get("bbox"), "gpath": gpath}
    return best


def worldcover_tiles_for_bbox(bbox: list[float]) -> list[str]:
    """WorldCover 3x3 degree tile names covering a [minlon, minlat, maxlon, maxlat] bbox."""
    minlon, minlat, maxlon, maxlat = bbox
    lats = range(int(math.floor(minlat / 3)) * 3, int(math.floor(maxlat / 3)) * 3 + 1, 3)
    lons = range(int(math.floor(minlon / 3)) * 3, int(math.floor(maxlon / 3)) * 3 + 1, 3)
    names = []
    for la in lats:
        for lo in lons:
            ns = "N" if la >= 0 else "S"
            ew = "E" if lo >= 0 else "W"
            names.append(f"{ns}{abs(la):02d}{ew}{abs(lo):03d}")
    return names


def download(url: str, dest: Path, session: requests.Session) -> Path:
    """Stream a URL to ``dest`` (atomic, skipped if already present)."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    with session.get(url, stream=True, timeout=300) as r:
        r.raise_for_status()
        tmp = dest.with_suffix(dest.suffix + ".part")
        with open(tmp, "wb") as f:
            for chunk in r.iter_content(1 << 20):
                if chunk:
                    f.write(chunk)
        tmp.replace(dest)
    return dest


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="data/s2_l2a", help="S2 output root")
    ap.add_argument("--worldcover-out", default="data/worldcover", help="WorldCover output root")
    ap.add_argument("--tiles", nargs="+", default=DEFAULT_TILES, help="AOI S2 MGRS tiles")
    ap.add_argument("--year", type=int, default=2020)
    ap.add_argument("--connections", type=int, default=12,
                    help="parallel HTTP range connections per file (the link throttles a single stream)")
    ap.add_argument("--chunk-mb", type=int, default=DEFAULT_CHUNK // (1024 * 1024),
                    help="range chunk size in MB")
    args = ap.parse_args()
    chunk_size = max(1, args.chunk_mb) * 1024 * 1024

    out, wc_out = Path(args.out), Path(args.worldcover_out)
    session = requests.Session()
    manifest = {
        "source": {"s2_cogs": S2_COGS, "worldcover": WC_BASE},
        "year": args.year,
        "tiles": {},
        "worldcover_tiles": [],
    }
    wc_needed: set[str] = set()

    for tile in args.tiles:
        best = pick_cloud_free_granule(tile, args.year, MONTHS)
        if best is None:
            raise SystemExit(f"no granule found for tile {tile}")
        gdir = out / tile / best["granule"]
        gdir.mkdir(parents=True, exist_ok=True)
        for band in BANDS:
            parallel_download(
                f"{S2_COGS}/{best['gpath']}/{band}.tif", gdir / f"{band}.tif",
                connections=args.connections, chunk_size=chunk_size, log=print,
            )
        download(f"{S2_COGS}/{best['gpath']}/{best['granule']}.json",
                 gdir / f"{best['granule']}.json", session)
        wct = worldcover_tiles_for_bbox(best["bbox"])
        wc_needed.update(wct)
        manifest["tiles"][tile] = {**best, "files": [f"{b}.tif" for b in BANDS], "worldcover_tiles": wct}
        print(f"[fetch] {tile}: {best['granule']} cloud={best['cloud']:.3f} wc={wct}", flush=True)

    for wc in sorted(wc_needed):
        url = f"{WC_BASE}/v100/2020/map/ESA_WorldCover_10m_2020_v100_{wc}_Map.tif"
        parallel_download(
            url, wc_out / f"ESA_WorldCover_10m_2020_v100_{wc}_Map.tif",
            connections=args.connections, chunk_size=chunk_size, log=print,
        )
        manifest["worldcover_tiles"].append(wc)
        print(f"[fetch] worldcover {wc}", flush=True)

    out.mkdir(parents=True, exist_ok=True)
    (out / "fetch_manifest.json").write_text(json.dumps(manifest, indent=2))
    print(f"[fetch] wrote {out/'fetch_manifest.json'}")


if __name__ == "__main__":
    main()
