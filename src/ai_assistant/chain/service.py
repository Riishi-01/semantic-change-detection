"""Orchestration: cached suggestion-chip prompts + streamed chat."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, AsyncIterator

from .cache import GLOBAL_KINDS, SUGGESTION_KINDS, PromptCache
from .final_call import (
    LLMConfig,
    LLMNotConfigured,
    complete_chat_completion,
    stream_chat_completion,
)
from .input import (
    build_chat_messages,
    build_suggestion_messages,
    get_aoi,
    manifest_version,
)


def _plain(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch)).lower()


def _context_header(aoi: dict[str, Any]) -> str:
    meta = aoi["meta"]
    lat = meta["center"]["lat"]
    lon = meta["center"]["lon"]
    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return (
        f"**{meta['name']}** · {abs(lat):.5f}°{ns}, {abs(lon):.5f}°{ew} · "
        f"{meta['dates']['before']} → {meta['dates']['after']}"
    )


def _has_aoi_context(text: str, aoi: dict[str, Any]) -> bool:
    meta = aoi["meta"]
    body = _plain(text)
    names = {_plain(meta["name"]), _plain(meta["shortName"])}
    first_name = _plain(meta["name"].split(",")[0])
    has_place = any(name and name in body for name in names | {first_name})
    has_time = (
        meta["dates"]["before"] in text and meta["dates"]["after"] in text
    ) or (
        meta["dates"]["before"][:4] in text and meta["dates"]["after"][:4] in text
    )
    numbers = []
    for match in re.finditer(r"\d+(?:\.\d+)?", text):
        try:
            numbers.append(float(match.group()))
        except ValueError:
            continue
    lat = abs(meta["center"]["lat"])
    lon = abs(meta["center"]["lon"])
    has_coords = any(abs(value - lat) <= 0.05 for value in numbers) and any(
        abs(value - lon) <= 0.05 for value in numbers
    )
    return bool(has_place and has_time and has_coords)


_cache = PromptCache()


def get_cache() -> PromptCache:
    return _cache


def validate_suggestion_kind(kind: str) -> str:
    if kind not in SUGGESTION_KINDS:
        raise ValueError(f"Unknown suggestion kind: {kind}")
    return kind


async def get_suggestion(
    aoi_id: str,
    kind: str,
    *,
    cache: PromptCache | None = None,
    config: LLMConfig | None = None,
) -> dict[str, Any]:
    """Return the first generated answer for a suggestion-chip prompt.

    Only the three canonical chip kinds are accepted. ``summary`` and
    ``class_changes`` are cached per AOI; ``project`` is cached once globally
    because the general project explanation is the same for every image.
    """
    validate_suggestion_kind(kind)
    aoi = get_aoi(aoi_id)  # validates id
    version = manifest_version()
    prompt_cache = cache or _cache
    cache_aoi = None if kind in GLOBAL_KINDS else aoi_id
    cached = prompt_cache.get(version, kind, cache_aoi)
    if cached:
        return {
            "aoiId": aoi_id,
            "kind": kind,
            "version": version,
            "cached": True,
            "text": cached,
        }
    llm_config = config or LLMConfig.from_env()
    if not llm_config.configured:
        raise LLMNotConfigured(
            "Model API is not configured; set " + ", ".join(llm_config.missing_fields())
        )

    messages = build_suggestion_messages(kind, aoi_id)
    if kind in GLOBAL_KINDS:
        text = await complete_chat_completion(messages, llm_config)
    else:
        text = ""
        for _attempt in range(2):
            text = await complete_chat_completion(messages, llm_config)
            if _has_aoi_context(text, aoi):
                break
        if not _has_aoi_context(text, aoi):
            text = f"{_context_header(aoi)}\n{text}"

    prompt_cache.set(version, kind, cache_aoi, text)
    return {
        "aoiId": aoi_id,
        "kind": kind,
        "version": version,
        "cached": False,
        "text": text,
    }


async def stream_chat(
    aoi_id: str,
    history: list[dict[str, Any]],
    prompt: str | None = None,
    *,
    cache: PromptCache | None = None,
    config: LLMConfig | None = None,
) -> AsyncIterator[str]:
    get_aoi(aoi_id)  # validates id
    version = manifest_version()
    prompt_cache = cache or _cache
    cached_summary = prompt_cache.get(version, "summary", aoi_id)
    messages = build_chat_messages(
        aoi_id,
        history,
        prompt=prompt,
        cached_summary=cached_summary,
    )
    llm_config = config or LLMConfig.from_env()
    if not llm_config.configured:
        raise LLMNotConfigured(
            "Model API is not configured; set " + ", ".join(llm_config.missing_fields())
        )
    async for delta in stream_chat_completion(messages, llm_config):
        yield delta
