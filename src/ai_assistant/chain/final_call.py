"""Minimal OpenAI-compatible streaming client (MiniMax / OpenCode DeepSeek mode).

Configure via environment (never commit secrets)::

    AI_BASE_URL  (or MINIMAX_BASE_URL / OPENCODE_BASE_URL)
    AI_API_KEY   (or MINIMAX_API_KEY  / OPENCODE_API_KEY)
    AI_MODEL     (or MINIMAX_MODEL    / OPENCODE_MODEL)
    AI_FALLBACK_MODEL  (optional; tried if the primary model fails or returns empty)
    AI_FALLBACK_BASE_URL / AI_FALLBACK_API_KEY  (optional overrides; default same as primary)

The base URL is the OpenAI-compatible root, e.g. ``https://api.minimax.io/v1``;
the client posts to ``{base}/chat/completions``.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from typing import Any, AsyncIterator

import httpx

from ..prompt.templates import DEFAULT_MAX_TOKENS, DEFAULT_TEMPERATURE


class LLMError(RuntimeError):
    """Upstream model/provider error."""


class LLMNotConfigured(LLMError):
    """Raised when required provider environment variables are missing."""



def load_env_file(path: "Path | str | None" = None) -> None:
    """Load simple KEY=VALUE lines from a local .env without overriding env."""
    from pathlib import Path as _Path

    env_path = _Path(path) if path is not None else _Path(__file__).resolve().parents[3] / ".env"
    try:
        lines = env_path.read_text().splitlines()
    except OSError:
        return
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value

def _first_env(*names: str) -> str:
    for name in names:
        value = (os.environ.get(name) or "").strip()
        if value:
            return value
    return ""


@dataclass(frozen=True)
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    temperature: float = DEFAULT_TEMPERATURE
    max_tokens: int = DEFAULT_MAX_TOKENS
    timeout: float = 60.0
    fallback_model: str = ""
    fallback_base_url: str = ""
    fallback_api_key: str = ""

    @property
    def configured(self) -> bool:
        return bool(self.base_url and self.api_key and self.model)

    def missing_fields(self) -> list[str]:
        missing = []
        if not self.base_url:
            missing.append("AI_BASE_URL")
        if not self.api_key:
            missing.append("AI_API_KEY")
        if not self.model:
            missing.append("AI_MODEL")
        return missing

    @classmethod
    def from_env(cls) -> "LLMConfig":
        try:
            temperature = float(
                _first_env("AI_TEMPERATURE") or DEFAULT_TEMPERATURE
            )
        except ValueError:
            temperature = DEFAULT_TEMPERATURE
        try:
            max_tokens = int(_first_env("AI_MAX_TOKENS") or DEFAULT_MAX_TOKENS)
        except ValueError:
            max_tokens = DEFAULT_MAX_TOKENS
        return cls(
            base_url=_first_env("AI_BASE_URL", "MINIMAX_BASE_URL", "OPENCODE_BASE_URL"),
            api_key=_first_env("AI_API_KEY", "MINIMAX_API_KEY", "OPENCODE_API_KEY"),
            model=_first_env("AI_MODEL", "MINIMAX_MODEL", "OPENCODE_MODEL"),
            temperature=temperature,
            max_tokens=max_tokens,
            fallback_model=_first_env(
                "AI_FALLBACK_MODEL",
                "MINIMAX_FALLBACK_MODEL",
                "OPENCODE_FALLBACK_MODEL",
            ),
            fallback_base_url=_first_env(
                "AI_FALLBACK_BASE_URL",
                "MINIMAX_FALLBACK_BASE_URL",
                "OPENCODE_FALLBACK_BASE_URL",
            ),
            fallback_api_key=_first_env(
                "AI_FALLBACK_API_KEY",
                "MINIMAX_FALLBACK_API_KEY",
                "OPENCODE_FALLBACK_API_KEY",
            ),
        )


def model_candidates(config: LLMConfig) -> list[LLMConfig]:
    """Return the primary model config and, if set, the fallback model config."""
    candidates = [config]
    if config.fallback_model and config.fallback_model != config.model:
        candidates.append(
            replace(
                config,
                model=config.fallback_model,
                base_url=config.fallback_base_url or config.base_url,
                api_key=config.fallback_api_key or config.api_key,
            )
        )
    return candidates


def _chat_url(base_url: str) -> str:
    base = base_url.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    return f"{base}/chat/completions"


def _headers(config: LLMConfig) -> dict[str, str]:
    return {
        "Authorization": f"Bearer {config.api_key}",
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
    }


def _payload(
    messages: list[dict[str, str]], config: LLMConfig, *, stream: bool
) -> dict[str, Any]:
    return {
        "model": config.model,
        "messages": messages,
        "temperature": config.temperature,
        "max_tokens": config.max_tokens,
        "stream": stream,
    }


def _delta_from_sse_data(data: str) -> str | None:
    """Extract text from one OpenAI-compatible SSE ``data:`` payload."""
    if not data or data == "[DONE]":
        return None
    try:
        parsed = json.loads(data)
    except ValueError:
        return None
    choices = parsed.get("choices") or []
    if not choices:
        return None
    delta = choices[0].get("delta") or {}
    content = delta.get("content")
    if isinstance(content, str):
        return content
    # Some providers send a full message on the last chunk.
    message = choices[0].get("message") or {}
    content = message.get("content")
    return content if isinstance(content, str) else None


def _error_message(response: httpx.Response, body: str) -> str:
    detail = body.strip()
    try:
        parsed = json.loads(body)
        if isinstance(parsed, dict):
            err = parsed.get("error")
            if isinstance(err, dict):
                detail = str(err.get("message") or err)
            elif err:
                detail = str(err)
            elif parsed.get("message"):
                detail = str(parsed["message"])
    except ValueError:
        pass
    if len(detail) > 240:
        detail = detail[:237] + "..."
    return f"LLM request failed ({response.status_code}): {detail or 'empty response'}"


async def _stream_for_model(
    messages: list[dict[str, str]], config: LLMConfig
) -> AsyncIterator[str]:
    timeout = httpx.Timeout(config.timeout, connect=15.0)
    emitted = False
    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            async with client.stream(
                "POST",
                _chat_url(config.base_url),
                headers=_headers(config),
                json=_payload(messages, config, stream=True),
            ) as response:
                if response.status_code >= 400:
                    body = (await response.aread()).decode("utf-8", "replace")
                    raise LLMError(_error_message(response, body))
                async for line in response.aiter_lines():
                    if not line:
                        continue
                    if line.startswith("data:"):
                        delta = _delta_from_sse_data(line[5:].strip())
                        if delta:
                            emitted = True
                            yield delta
    except httpx.TimeoutException as exc:
        raise LLMError("LLM request timed out") from exc
    except httpx.HTTPError as exc:
        raise LLMError(f"LLM connection failed: {exc.__class__.__name__}") from exc
    if not emitted:
        # Providers occasionally stream only reasoning tokens; fetch final text once.
        text = await _complete_for_model(messages, config)
        if text:
            yield text


async def stream_chat_completion(
    messages: list[dict[str, str]], config: LLMConfig
) -> AsyncIterator[str]:
    if not config.configured:
        raise LLMNotConfigured(
            "Model API is not configured; set " + ", ".join(config.missing_fields())
        )
    last_error: LLMError | None = None
    for candidate in model_candidates(config):
        emitted = False
        try:
            async for delta in _stream_for_model(messages, candidate):
                emitted = True
                yield delta
            return
        except LLMError as exc:
            if emitted:
                raise
            last_error = exc
    if last_error is not None:
        raise last_error
    raise LLMError("LLM returned an empty response")


async def _complete_for_model(
    messages: list[dict[str, str]], config: LLMConfig
) -> str:
    timeout = httpx.Timeout(config.timeout, connect=15.0)
    text = ""
    for attempt in range(2):
        try:
            async with httpx.AsyncClient(timeout=timeout) as client:
                response = await client.post(
                    _chat_url(config.base_url),
                    headers={**_headers(config), "Accept": "application/json"},
                    json=_payload(messages, config, stream=False),
                )
        except httpx.TimeoutException as exc:
            raise LLMError("LLM request timed out") from exc
        except httpx.HTTPError as exc:
            raise LLMError(f"LLM connection failed: {exc.__class__.__name__}") from exc
        if response.status_code >= 400:
            raise LLMError(_error_message(response, response.text))
        try:
            data = response.json()
            message = data["choices"][0]["message"]
            if not isinstance(message, dict):
                raise TypeError("message is not an object")
            content = message.get("content")
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMError("LLM returned an unexpected response") from exc
        text = content.strip() if isinstance(content, str) else ""
        if text:
            return text
        # Reasoning models occasionally return only reasoning_content / no
        # content field; retry once, then let the fallback model take over.
        if attempt == 0:
            continue
    raise LLMError("LLM returned an empty response")


async def complete_chat_completion(
    messages: list[dict[str, str]], config: LLMConfig
) -> str:
    if not config.configured:
        raise LLMNotConfigured(
            "Model API is not configured; set " + ", ".join(config.missing_fields())
        )
    last_error: LLMError | None = None
    for candidate in model_candidates(config):
        try:
            return await _complete_for_model(messages, candidate)
        except LLMError as exc:
            last_error = exc
    if last_error is not None:
        raise last_error
    raise LLMError("LLM returned an empty response")
