"""Orchestration: cached AOI summary + streamed chat."""

from __future__ import annotations

import re
import unicodedata
from typing import Any, AsyncIterator

from .cache import SummaryCache
from .final_call import (
    LLMConfig,
    LLMNotConfigured,
    complete_chat_completion,
    stream_chat_completion,
)
from .input import (
    build_chat_messages,
    build_summary_messages,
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


def _summary_has_context(summary: str, aoi: dict[str, Any]) -> bool:
    meta = aoi["meta"]
    text = _plain(summary)
    names = {_plain(meta["name"]), _plain(meta["shortName"])}
    first_name = _plain(meta["name"].split(",")[0])
    has_place = any(name and name in text for name in names | {first_name})
    has_time = (
        meta["dates"]["before"] in summary and meta["dates"]["after"] in summary
    ) or (
        meta["dates"]["before"][:4] in summary and meta["dates"]["after"][:4] in summary
    )
    numbers = []
    for match in re.finditer(r"\d+(?:\.\d+)?", summary):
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

_cache = SummaryCache()


def get_cache() -> SummaryCache:
    return _cache


async def get_summary(
    aoi_id: str,
    *,
    cache: SummaryCache | None = None,
    config: LLMConfig | None = None,
) -> dict[str, Any]:
    aoi = get_aoi(aoi_id)  # validates id
    version = manifest_version()
    summary_cache = cache or _cache
    cached = summary_cache.get(version, aoi_id)
    if cached:
        return {
            "aoiId": aoi_id,
            "version": version,
            "cached": True,
            "summary": cached,
        }
    llm_config = config or LLMConfig.from_env()
    if not llm_config.configured:
        raise LLMNotConfigured(
            "Model API is not configured; set " + ", ".join(llm_config.missing_fields())
        )
    summary = ""
    for attempt in range(2):
        summary = await complete_chat_completion(
            build_summary_messages(aoi_id), llm_config
        )
        if _summary_has_context(summary, aoi):
            break
    if not _summary_has_context(summary, aoi):
        summary = f"{_context_header(aoi)}\n{summary}"
    summary_cache.set(version, aoi_id, summary)
    return {
        "aoiId": aoi_id,
        "version": version,
        "cached": False,
        "summary": summary,
    }


async def stream_chat(
    aoi_id: str,
    history: list[dict[str, Any]],
    prompt: str | None = None,
    *,
    cache: SummaryCache | None = None,
    config: LLMConfig | None = None,
) -> AsyncIterator[str]:
    get_aoi(aoi_id)  # validates id
    version = manifest_version()
    summary_cache = cache or _cache
    cached_summary = summary_cache.get(version, aoi_id)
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
