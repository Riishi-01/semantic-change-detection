# AOI assistant (`src/ai_assistant`)

Deterministic precompute + brief streaming chat over the 11 AOIs.

## Layout

- `precompute/` — reads `data/real_world_aoi/<aoi>/summary.json` + `fetch_manifest.json`
  and writes `aoi.json` (precomputed facts for the agent).
- `prompt/templates.py` — short, chat-box-sized system prompts.
- `chain/input.py` — fact sheet + cached summary + current-AOI history + new prompt.
- `chain/cache.py` — persistent summary cache keyed by `version:aoiId`.
- `chain/final_call.py` — OpenAI-compatible streaming client.
- `chain/service.py` — summary-once-cached + streamed chat orchestration.
- `server.py` — FastAPI endpoints `/api/health`, `/api/summary/{aoi_id}`, `/api/chat` (SSE).

## Run

```bash
python -m ai_assistant.precompute.build          # rebuild aoi.json
uvicorn ai_assistant.server:app --host 127.0.0.1 --port 8000
```

Install the optional server deps with `pip install -e ".[dev,assistant]"`.

Set model env vars (copy `.env.example`; never commit `.env`):

- `AI_BASE_URL` (or `MINIMAX_BASE_URL` / `OPENCODE_BASE_URL`)
- `AI_API_KEY` (or `MINIMAX_API_KEY` / `OPENCODE_API_KEY`)
- `AI_MODEL` (or `MINIMAX_MODEL` / `OPENCODE_MODEL`) — e.g. the MiniMax/OpenCode
  DeepSeek-mode model id.

Frontend: set `VITE_CHAT_API_URL=http://127.0.0.1:8000` in `web/.env.local`
(see `web/.env.example`). Without it, the chat keeps using local demo streaming.

## Test

```bash
pytest -q tests/test_ai_assistant.py
```
