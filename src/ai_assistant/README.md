# AOI Assistant — `src/ai_assistant/`

Text-only assistant backend for the semantic change detection viewer. It answers
questions about the 11 AOIs and the project, streams typed prompts over SSE,
caches the three suggestion-chip prompts in a JSON **AI prompt cache**, and
falls back across models.

## Files

| Path | Role |
|---|---|
| `precompute/build.py` | Builds `aoi.json` from raw AOI outputs (`summary.json`, `fetch_manifest.json`) — deterministic facts only |
| `precompute/registry.py` | Ordered AOI registry (default **Tukkuguda–Raviryal**) + class legend |
| `aoi.json` | Tracked per-AOI facts: place, dates, centre, class table, transitions, confidence, caveats, version hash |
| `prompt/templates.py` | `SUMMARY_SYSTEM`, `CLASS_CHANGES_SYSTEM`, `PROJECT_SYSTEM`, `CHAT_SYSTEM` (tone, guardrails, project blueprint), limits |
| `chain/input.py` | Static `PROJECT_DETAILS` + per-AOI `format_fact_sheet`, suggestion/chat message builders, history trimming |
| `chain/cache.py` | AI prompt cache: JSON at `.cache/ai_prompt_cache.json` (`AI_CACHE_DIR`) |
| `chain/final_call.py` | OpenAI-compatible client: primary → fallback model chain, SSE streaming, retry/empty-content handling |
| `chain/service.py` | Suggestion-cache flow + chat streaming orchestration |
| `server.py` | FastAPI app: `/api/health`, `/api/suggestion/{aoi_id}/{kind}`, `/api/chat` |

## Request flow

```
Suggestion chip click                 Typed composer prompt (e.g. "hi")
        │                                       │
GET /api/suggestion/{aoi}/{kind}         POST /api/chat (SSE, never cached)
        │                                       │
  AI prompt cache hit? ── yes ──► text          └─► LLM stream
        │
        └─ no ─► DeepSeek-Flash ── error/timeout/empty ─► MiniMax-M3.1-Flash
                    │
                    └─► JSON text (stored in AI prompt cache on success)
```

Context has two tiers:

- **PROJECT DETAILS** — static, identical for every AOI: purpose, both U-Nets, why U-Net/tiling, datasets/training, evaluation numbers + caveats.
- **AOI DETAILS** — active image: place, dates, coordinates, class table, transitions, confidence, caveats.

The project prompt uses only `PROJECT DETAILS` (no AOI details), so the answer
is the same for every image. Both source files are tracked; `.cache/` and
`.env` are gitignored.

## AI prompt cache + medium-paced streaming (cost optimization)

- **JSON AI prompt cache:** `.cache/ai_prompt_cache.json` (`AI_CACHE_DIR`).
  Keys are scoped by the manifest version (`version` = hash of `aoi.json`'s AOI
  payload) so a data refresh invalidates old entries automatically:
  - `version:aoiId:summary` — "Summarize the changes" (per image)
  - `version:aoiId:class_changes` — "Biggest class changes" (per image)
  - `version:project` — "Explain the project" (shared by every image)
- **Only chip clicks use the cache.** The first click per image/kind generates
  the answer once via the LLM (`summary` and `class_changes` are validated for
  place/coordinates/timeframe, with one retry + deterministic header fallback),
  stores it in the AI prompt cache, and keeps it in browser session memory.
  `project` is generated once globally and reused across all images. Replays
  make **no additional LLM call** — the AI cost/latency optimization.
- **Any typed prompt** in the composer — including `"hi"` and the exact text of
  a suggestion chip — always goes to `POST /api/chat` and streams live from the
  LLM. The cached summary is injected only as conversation context.
- **Medium pace:** cached replays and live SSE both use the browser's
  `PacedTextStream` (`web/src/lib/pacing.ts`): typing dots, then ~40 ms per
  word-sized chunk with slightly longer punctuation pauses.
- **No canned replies:** if `VITE_CHAT_API_URL` is unset/unreachable the UI
  says "Live assistant isn't connected yet." The frontend never mentions
  caches, cost or internal mechanics in user-visible copy.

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
- **Non-streaming (suggestion cache misses):** primary is tried (with one retry on empty content); on HTTP error, timeout, connection error or empty content the fallback model is tried.
- **Streaming (typed chat):** primary stream is tried; if it emits no content deltas, a non-streaming completion is attempted; if that fails/returns empty, the fallback model is tried. If content was already emitted, the error surfaces rather than duplicating tokens.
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
that variable the chat shows "Live assistant isn't connected yet."

## Deployment notes

- Static viewer deploys to GitHub Pages via `.github/workflows/deploy-pages.yml`; set repository Variable `VITE_CHAT_API_URL` to the hosted API URL (public, not a secret).
- **Primary production backend:** Cloudflare Worker + KV in `worker/` (free tier, same API contract). Deploy with Wrangler and store `AI_API_KEY` as a Worker secret; see [`worker/README.md`](../../worker/README.md). Prompts/facts are generated from this Python source via `worker/scripts/sync_data.py` (CI checks drift).
- **Alternative:** host this FastAPI service using the included `Dockerfile` / `render.yaml`; set `AI_BASE_URL`, `AI_API_KEY`, `AI_MODEL`, `AI_FALLBACK_MODEL` and `ALLOWED_ORIGINS` there. **Never add `AI_API_KEY` to the Pages workflow** — Vite would expose it in the public bundle.
- If the API host filesystem is ephemeral, `.cache/ai_prompt_cache.json` resets on restart; the Worker uses KV instead; browser session memory and regeneration still work.
