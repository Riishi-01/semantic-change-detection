"""Minimal FastAPI server exposing the AOI assistant.

Run locally::

    uvicorn ai_assistant.server:app --host 127.0.0.1 --port 8000
"""

from __future__ import annotations

import asyncio
import json
import os
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field

from .chain.final_call import LLMConfig, LLMError, LLMNotConfigured, load_env_file
from .chain.input import load_manifest
from .chain.service import get_suggestion, stream_chat

load_env_file()

app = FastAPI(title="SCD AOI Assistant", version="0.1.0")

_allowed = [
    origin.strip()
    for origin in os.environ.get(
        "ALLOWED_ORIGINS",
        "http://127.0.0.1:5173,http://localhost:5173",
    ).split(",")
    if origin.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed or ["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type"],
)


class HistoryMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str = Field(default="", max_length=4000)


class ChatRequest(BaseModel):
    aoiId: str = Field(min_length=1, max_length=64)
    history: list[HistoryMessage] = Field(default_factory=list, max_length=40)
    prompt: str | None = Field(default=None, max_length=2000)


def _require_aoi(aoi_id: str) -> None:
    if aoi_id not in load_manifest()["aois"]:
        raise HTTPException(status_code=404, detail=f"Unknown AOI: {aoi_id}")


@app.get("/api/health")
async def health() -> dict:
    manifest = load_manifest()
    config = LLMConfig.from_env()
    return {
        "ok": True,
        "version": manifest["version"],
        "aois": len(manifest["aois"]),
        "modelConfigured": config.configured,
        "model": config.model or None,
        "fallbackModel": config.fallback_model or None,
        "models": [m for m in (config.model, config.fallback_model) if m],
    }


SuggestionKind = Literal["summary", "class_changes", "project"]


@app.get("/api/suggestion/{aoi_id}/{kind}")
async def suggestion(aoi_id: str, kind: SuggestionKind):
    _require_aoi(aoi_id)
    try:
        return await get_suggestion(aoi_id, kind)
    except LLMNotConfigured as exc:
        return JSONResponse(status_code=503, content={"detail": str(exc)})
    except LLMError as exc:
        return JSONResponse(status_code=502, content={"detail": str(exc)})


def _sse(event: str, data: str) -> str:
    return f"event: {event}\ndata: {data}\n\n"


@app.post("/api/chat")
async def chat(request: ChatRequest):
    _require_aoi(request.aoiId)
    prompt = (request.prompt or "").strip()
    history = [message.model_dump() for message in request.history]
    if not prompt and not history:
        raise HTTPException(status_code=422, detail="Provide a prompt or history")
    config = LLMConfig.from_env()
    if not config.configured:
        return JSONResponse(
            status_code=503,
            content={
                "detail": "Model API is not configured; set "
                + ", ".join(config.missing_fields())
            },
        )

    async def event_stream():
        try:
            async for delta in stream_chat(
                request.aoiId,
                history,
                prompt=prompt or None,
                config=config,
            ):
                if delta:
                    yield _sse("delta", json.dumps({"text": delta}, ensure_ascii=False))
            yield _sse("done", "[DONE]")
        except asyncio.CancelledError:
            raise
        except LLMNotConfigured as exc:
            yield _sse("error", json.dumps({"message": str(exc)}, ensure_ascii=False))
        except LLMError as exc:
            yield _sse("error", json.dumps({"message": str(exc)}, ensure_ascii=False))
        except Exception:  # keep the stream contract even on unexpected errors
            yield _sse(
                "error",
                json.dumps({"message": "Assistant request failed"}, ensure_ascii=False),
            )

    return StreamingResponse(
        event_stream(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
