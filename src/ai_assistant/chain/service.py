"""Orchestration: cached AOI summary + streamed chat."""

from __future__ import annotations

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

_cache = SummaryCache()


def get_cache() -> SummaryCache:
    return _cache


async def get_summary(
    aoi_id: str,
    *,
    cache: SummaryCache | None = None,
    config: LLMConfig | None = None,
) -> dict[str, Any]:
    get_aoi(aoi_id)  # validates id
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
    summary = await complete_chat_completion(build_summary_messages(aoi_id), llm_config)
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
