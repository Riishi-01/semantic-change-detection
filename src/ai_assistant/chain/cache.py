"""Persistent AI prompt cache for the three suggestion-chip prompts.

The cache is a JSON file keyed by manifest version + prompt kind:
- per-AOI prompts: ``{version}:{aoi_id}:{kind}`` (``summary``, ``class_changes``)
- shared project prompt: ``{version}:project`` (same answer for every image)
"""

from __future__ import annotations

import json
import os
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]

SUGGESTION_KINDS = ("summary", "class_changes", "project")
GLOBAL_KINDS = frozenset({"project"})


def default_cache_path() -> Path:
    cache_dir = os.environ.get("AI_CACHE_DIR")
    base = Path(cache_dir) if cache_dir else ROOT / ".cache"
    return base / "ai_prompt_cache.json"


class PromptCache:
    def __init__(self, path: Path | str | None = None):
        self.path = Path(path) if path is not None else default_cache_path()
        self._lock = threading.Lock()
        self._memory: dict[str, str] | None = None

    def _load(self) -> dict[str, str]:
        if self._memory is not None:
            return self._memory
        try:
            data = json.loads(self.path.read_text())
            self._memory = {str(k): str(v) for k, v in data.items()}
        except (OSError, ValueError, TypeError):
            self._memory = {}
        return self._memory

    def _save(self) -> None:
        if self._memory is None:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(self.path.suffix + ".tmp")
            tmp.write_text(json.dumps(self._memory, indent=2, ensure_ascii=False) + "\n")
            tmp.replace(self.path)
        except OSError:
            # Cache is an optimization; never fail a request because disk is read-only.
            pass

    @staticmethod
    def key(version: str, kind: str, aoi_id: str | None = None) -> str:
        if kind in GLOBAL_KINDS or not aoi_id:
            return f"{version}:{kind}"
        return f"{version}:{aoi_id}:{kind}"

    def get(
        self, version: str, kind: str, aoi_id: str | None = None
    ) -> str | None:
        with self._lock:
            return self._load().get(self.key(version, kind, aoi_id))

    def set(
        self, version: str, kind: str, aoi_id: str | None, text: str
    ) -> None:
        with self._lock:
            self._load()[self.key(version, kind, aoi_id)] = text
            self._save()

    def clear_memory(self) -> None:
        with self._lock:
            self._memory = None
