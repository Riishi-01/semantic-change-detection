"""Resumable parallel HTTP range downloader for large remote files (COGs).

The Vast.ai link to ``sentinel-cogs`` throttles a single long-lived stream to a few
hundred KB/s, while fresh short range connections are much faster. This module splits
a file into chunks, fetches them concurrently with ``Range`` requests, writes each at
its offset with ``os.pwrite``, and records completed ranges in a sidecar
``<dest>.part.json`` so an interrupted download resumes where it left off.

If the server does not advertise ``Accept-Ranges: bytes`` it falls back to a plain
streaming download.
"""

from __future__ import annotations

import json
import os
import threading
import time
from pathlib import Path
from typing import Callable, Iterable

import requests

DEFAULT_CHUNK = 8 * 1024 * 1024  # 8 MB
DEFAULT_RETRIES = 4


def plan_ranges(
    total: int,
    done_ranges: Iterable[Iterable[int]],
    chunk_size: int = DEFAULT_CHUNK,
) -> list[tuple[int, int]]:
    """Return missing ``[start, end)`` ranges covering ``[0, total)``.

    ``done_ranges`` may be unsorted, overlapping, or partially cover a chunk; they are
    clipped to ``[0, total)`` and merged, then the gaps are split into ``chunk_size``
    pieces (the last piece may be shorter).
    """
    if total <= 0:
        return []
    clipped = sorted(
        (max(0, int(a)), min(int(total), int(b)))
        for a, b in done_ranges
        if int(b) > int(a) and int(a) < int(total)
    )
    merged: list[tuple[int, int]] = []
    for a, b in clipped:
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))

    missing: list[tuple[int, int]] = []
    cursor = 0
    for a, b in merged:
        if a > cursor:
            missing.append((cursor, a))
        cursor = max(cursor, b)
    if cursor < total:
        missing.append((cursor, total))

    out: list[tuple[int, int]] = []
    for a, b in missing:
        pos = a
        while pos < b:
            out.append((pos, min(pos + int(chunk_size), b)))
            pos += int(chunk_size)
    return out


def probe_remote(url: str, timeout: float = 30.0) -> tuple[int | None, bool]:
    """Return ``(content_length, range_supported)`` for ``url``."""
    try:
        with requests.Session() as s:
            r = s.head(url, allow_redirects=True, timeout=timeout)
            if r.ok and r.headers.get("Content-Length"):
                length = int(r.headers["Content-Length"])
                ranges = r.headers.get("Accept-Ranges", "").lower()
                if "bytes" in ranges:
                    return length, True
            # Some servers do not answer HEAD with range headers; probe a 1-byte GET.
            r = s.get(url, headers={"Range": "bytes=0-0"}, stream=True, timeout=timeout)
            if r.status_code == 206:
                content_range = r.headers.get("Content-Range", "")
                total = content_range.rsplit("/", 1)[-1] if "/" in content_range else ""
                if total.isdigit():
                    return int(total), True
            length = r.headers.get("Content-Length")
            return (int(length) if length and length.isdigit() else None), False
    except requests.RequestException:
        return None, False


def _stream_download(url: str, dest: Path, log: Callable[[str], None]) -> Path:
    tmp = dest.with_name(dest.name + ".part")
    with requests.get(url, stream=True, timeout=(20, 120)) as r:
        r.raise_for_status()
        with open(tmp, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                if chunk:
                    fh.write(chunk)
    os.replace(tmp, dest)
    log(f"[fetch] {dest.name}: streamed {dest.stat().st_size / 1e6:.1f} MB (no range support)")
    return dest


def _fetch_range(
    url: str,
    start: int,
    end: int,
    fd: int,
    *,
    retries: int = DEFAULT_RETRIES,
    timeout: tuple[float, float] = (20.0, 120.0),
) -> tuple[int, int]:
    """Download bytes ``[start, end)`` into ``fd`` at offset ``start`` with retries."""
    headers = {"Range": f"bytes={start}-{end - 1}"}
    last_exc: Exception | None = None
    for attempt in range(int(retries)):
        try:
            pos = start
            with requests.get(url, headers=headers, stream=True, timeout=timeout) as r:
                if r.status_code != 206:
                    raise RuntimeError(f"expected HTTP 206 for range, got {r.status_code}")
                for chunk in r.iter_content(1 << 20):
                    if not chunk:
                        continue
                    written = os.pwrite(fd, chunk, pos)
                    if written != len(chunk):
                        raise OSError(f"short pwrite at {pos}: {written} != {len(chunk)}")
                    pos += len(chunk)
            if pos != end:
                raise RuntimeError(f"short range body: got {pos - start}, expected {end - start}")
            return start, end
        except Exception as exc:  # retry network / short-body errors
            last_exc = exc
            if attempt < int(retries) - 1:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"range {start}-{end - 1} failed after {retries} attempts: {last_exc}")


def parallel_download(
    url: str,
    dest: str | Path,
    *,
    connections: int = 12,
    chunk_size: int = DEFAULT_CHUNK,
    retries: int = DEFAULT_RETRIES,
    log: Callable[[str], None] = print,
) -> Path:
    """Download ``url`` to ``dest`` using parallel range requests, resuming if possible.

    Completed ranges are tracked in ``<dest>.part.json``. A legacy contiguous ``.part``
    file (no sidecar state) is treated as a downloaded prefix and kept.
    """
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        log(f"[fetch] {dest.name}: exists ({dest.stat().st_size / 1e6:.1f} MB) — skip")
        return dest

    total, range_ok = probe_remote(url)
    if not range_ok or not total:
        return _stream_download(url, dest, log)

    part = dest.with_name(dest.name + ".part")
    state_path = dest.with_name(dest.name + ".part.json")
    lock = threading.Lock()

    done_ranges: list[list[int]] = []
    have_state = state_path.exists() and part.exists()
    if have_state:
        try:
            state = json.loads(state_path.read_text())
            if int(state.get("total", -1)) == total:
                done_ranges = [list(map(int, r)) for r in state.get("done", [])]
            else:
                have_state = False
        except Exception:
            have_state = False

    resumed_bytes = 0
    if not have_state:
        # Resume from a legacy contiguous .part file (sequential downloader) if present.
        prefix = 0
        if part.exists():
            prefix = min(part.stat().st_size, total)
        done_ranges = [[0, prefix]] if prefix > 0 else []
        resumed_bytes = prefix
        # Write the state BEFORE resizing the part file so a crash cannot turn zero
        # filled bytes into an apparent complete download on the next run.
        tmp_state = state_path.with_name(state_path.name + ".tmp")
        tmp_state.write_text(json.dumps({"total": total, "done": done_ranges}))
        os.replace(tmp_state, state_path)

    missing = plan_ranges(total, done_ranges, chunk_size)
    fd = os.open(part, os.O_RDWR | os.O_CREAT, 0o644)
    try:
        if os.fstat(fd).st_size != total:
            os.ftruncate(fd, total)

        if not missing:
            os.close(fd)
            fd = -1
            os.replace(part, dest)
            state_path.unlink(missing_ok=True)
            log(f"[fetch] {dest.name}: already complete ({total / 1e6:.1f} MB)")
            return dest

        already = total - sum(b - a for a, b in missing)
        log(
            f"[fetch] {dest.name}: {total / 1e6:.1f} MB, {len(missing)} ranges, "
            f"{max(0, already) / 1e6:.1f} MB already present, connections={connections}"
        )
        started = time.perf_counter()
        errors: list[BaseException] = []

        def worker(start: int, end: int) -> None:
            try:
                _fetch_range(url, start, end, fd, retries=retries)
            except BaseException as exc:  # propagate to the main thread
                errors.append(exc)
                return
            with lock:
                done_ranges.append([start, end])
                tmp = state_path.with_name(state_path.name + ".tmp")
                tmp.write_text(json.dumps({"total": total, "done": done_ranges}))
                os.replace(tmp, state_path)

        workers = max(1, min(int(connections), len(missing)))
        from concurrent.futures import ThreadPoolExecutor, as_completed

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(worker, a, b) for a, b in missing]
            try:
                for fut in as_completed(futures):
                    fut.result()
                    if errors:
                        break
            finally:
                if errors:
                    for f in futures:
                        f.cancel()

        if errors:
            raise RuntimeError(f"{dest.name}: {len(errors)} range(s) failed: {errors[0]}") from errors[0]

        remaining = plan_ranges(total, done_ranges, chunk_size)
        if remaining:
            raise RuntimeError(f"{dest.name}: incomplete after download ({len(remaining)} ranges missing)")
        dt = max(time.perf_counter() - started, 1e-6)
        os.close(fd)
        fd = -1
        os.replace(part, dest)
        state_path.unlink(missing_ok=True)
        new_bytes = total - already
        log(
            f"[fetch] {dest.name}: done {total / 1e6:.1f} MB in {dt:.1f}s "
            f"({new_bytes / dt / 1e6:.2f} MB/s, resumed {resumed_bytes / 1e6:.1f} MB)"
        )
        return dest
    finally:
        if fd >= 0:
            os.close(fd)
