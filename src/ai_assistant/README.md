# AOI Assistant — `src/ai_assistant/`

Text-only assistant backend for the semantic change detection viewer. It answers
questions about the 11 AOIs and the project, streams answers over SSE, caches
per-AOI summaries, and falls back across models.

## Files

| Path | Role |
|---|---|
| `precompute/build.py` | Builds `aoi.json` from raw AOI outputs (`summary.json`, `fetch_manifest.json`) — deterministic facts only |
| `precompute/registry.py` | Ordered AOI registry (default **Tukkuguda–Raviryal**) + class legend |
| `aoi.json` | Tracked per-AOI facts: place, dates, centre, class table, transitions, confidence, caveats, version hash |
| `prompt/templates.py` | `SUMMARY_SYSTEM`, `CHAT_SYSTEM` (project-explainer blueprint, tone, guardrails), limits |
| `chain/input.py` | Static `PROJECT_DETAILS` + per-AOI `format_fact_sheet`, chat/summary message builders, history trimming |
| `chain/cache.py` | Persistent summary cache keyed `version:aoiId` in `.cache/ai_summaries.json` (`AI_CACHE_DIR`) |
| `chain/final_call.py` | OpenAI-compatible client: primary → fallback model chain, SSE streaming, retry/empty-content handling |
| `chain/service.py` | Summary cache flow + chat streaming orchestration |
| `server.py` | FastAPI app: `/api/health`, `/api/summary/{aoi_id}`, `/api/chat` |

## Request flow

```
aoi.json + PROJECT_DETAILS ──► build_summary_messages / build_chat_messages
                                      │
                       cached summary? ├─ yes ─► /api/summary returns cached text
                                      │
                                      └─ no  ─► DeepSeek-Flash
                                                  └─ error/timeout/empty ─► MiniMax-M3.1-Flash
                                      │
                                      ├─ /api/summary/{aoi_id} JSON (cached on success)
                                      └─ /api/chat SSE stream (delta / done / error)
```

Context has two tiers:

- **PROJECT DETAILS** — static, identical for every AOI: purpose, both U-Nets, why U-Net/tiling, datasets/training, evaluation numbers + caveats.
- **AOI DETAILS** — active image: place, dates, coordinates, class table, transitions, confidence, caveats.

Both source files are tracked; `.cache/` and `.env` are gitignored.

## Summary caching + AI-style streaming (cost optimization)

- **First summary per AOI** is generated once by the LLM, checked for place, coordinates and timeframe (retry + deterministic header fallback), then stored in `.cache/ai_summaries.json` under `version:aoiId` (version comes from the hash of `aoi.json`'s AOI payload).
- **Every image's summaries** (session cache or server cache hit, for all 11 AOIs) are replayed in the browser with a short typing-dots → streaming-caret reveal (~0.8–1.2 s after fresh generation, ~1.2–1.8 s for cached text). Cached replay makes **no additional LLM call** — this is the AI cost/latency optimization behind the cache. Refreshing after a version bump invalidates old cached entries automatically.
- **Other prompts** send the current-AOI history (including the cached summary) + new prompt to the LLM and stream real SSE deltas.
- The frontend never mentions caches, cost or internal mechanics in user-visible copy.

## Model fallback chain

Configured via env (see `.env.example`):

| Env | Default |
|---|---|
| `AI_BASE_URL` | `https://api.minimax.io/v1` |
| `AI_API_KEY` | required (server-side only) |
| `AI_MODEL` | `DeepSeek-Flash` |
| `AI_FALLBACK_MODEL` | `MiniMax-M3.1-Flash` |
| `AI_FALLBACK_BASE_URL` / `AI_FALLBACK_API_KEY` | optional overrides (default: same base/key) |
| `AI_TEMPERATURE` / `AI_MAX_TOKENS` | `0.2` / `600` |
| `AI_CACHE_DIR` | `.cache` |
| `ALLOWED_ORIGINS` | `http://127.0.0.1:5173,http://localhost:5173` |

- Model IDs verified against `GET https://api.minimax.io/v1/models`: `DeepSeek-Flash` and `MiniMax-M3.1-Flash`.
- **Non-streaming (summary):** primary is tried (with one retry on empty content); on HTTP error, timeout, connection error or empty content the fallback model is tried.
- **Streaming (chat):** primary stream is tried; if it emits no content deltas, a non-streaming completion is attempted; if that fails/returns empty, the fallback model is tried. If content was already emitted, the error surfaces rather than duplicating tokens.
- `/api/health` reports `model`, `fallbackModel`, `models[]`.

## Local run

```bash
python -m ai_assistant.precompute.build          # rebuild aoi.json
cp .env.example .env                             # fill AI_API_KEY
pip install -e ".[dev,assistant]"                # FastAPI + uvicorn + httpx + pytest
uvicorn ai_assistant.server:app --host 127.0.0.1 --port 8000
pytest -q tests/test_ai_assistant.py
```

Env aliases: `AI_BASE_URL` / `AI_API_KEY` / `AI_MODEL` also accept the
`MINIMAX_*` and `OPENCODE_*` aliases (`from_env` reads them in that order).
Frontend points at the API through `web/.env.local`
(`VITE_CHAT_API_URL=http://127.0.0.1:8000`; see `web/.env.example`). Without
that variable the chat falls back to built-in local streaming replies.

## Deployment notes

- Static viewer deploys to GitHub Pages via `.github/workflows/deploy-pages.yml`; set repository Variable `VITE_CHAT_API_URL` to the hosted FastAPI URL (public, not a secret).
- Host FastAPI separately (it needs secrets); set the env vars above plus `ALLOWED_ORIGINS` containing the Pages origin. Use GitHub Secrets only for backend deploy workflows — never expose `AI_API_KEY` in the static build or commit `.env`.
- If the API host filesystem is ephemeral, `.cache/ai_summaries.json` resets on restart; browser session cache and regeneration still work.
