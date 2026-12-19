"""Tests for the resumable parallel HTTP range downloader."""

from __future__ import annotations

import hashlib
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from scd.data.download import parallel_download, plan_ranges


def test_plan_ranges_merges_and_splits():
    assert plan_ranges(100, [], chunk_size=30) == [(0, 30), (30, 60), (60, 90), (90, 100)]
    assert plan_ranges(100, [[0, 30], [30, 60]], chunk_size=30) == [(60, 90), (90, 100)]
    assert plan_ranges(100, [[40, 60], [0, 20]], chunk_size=30) == [(20, 40), (60, 90), (90, 100)]
    assert plan_ranges(100, [[0, 100]]) == []
    assert plan_ranges(0, []) == []
    # Out-of-bounds / overlapping ranges are clipped and merged.
    assert plan_ranges(50, [[-5, 20], [10, 80]]) == []


@contextmanager
def _range_server(payload: bytes):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # silence test output
            pass

        def do_HEAD(self):
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Accept-Ranges", "bytes")
            self.end_headers()

        def do_GET(self):
            rng = self.headers.get("Range")
            if rng and rng.startswith("bytes="):
                a, _, b = rng[6:].partition("-")
                start = int(a)
                end = int(b) + 1 if b else len(payload)
                body = payload[start:end]
                self.send_response(206)
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Content-Range", f"bytes {start}-{end - 1}/{len(payload)}")
                self.end_headers()
                self.wfile.write(body)
            else:
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}/file.bin"
    finally:
        server.shutdown()
        server.server_close()


def test_parallel_download_full_and_resume(tmp_path):
    payload = bytes((i * 37) % 256 for i in range(100_003))
    expected = hashlib.sha256(payload).hexdigest()
    logs: list[str] = []

    with _range_server(payload) as url:
        dest = tmp_path / "full.bin"
        parallel_download(url, dest, connections=4, chunk_size=20_000, log=logs.append)
        assert dest.read_bytes() == payload
        assert hashlib.sha256(dest.read_bytes()).hexdigest() == expected
        assert not dest.with_name(dest.name + ".part").exists()
        assert not dest.with_name(dest.name + ".part.json").exists()

        # Legacy contiguous .part prefix is kept and only the remainder is fetched.
        dest2 = tmp_path / "resume.bin"
        part = dest2.with_name(dest2.name + ".part")
        part.write_bytes(payload[:45_000])
        parallel_download(url, dest2, connections=3, chunk_size=20_000, log=logs.append)
        assert dest2.read_bytes() == payload
        assert not part.exists()
        assert any("resumed" in line or "already present" in line for line in logs)
