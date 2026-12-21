# Cloudflare Worker assistant — `worker/`

Free-tier backend for the AI assistant: Cloudflare Worker (TypeScript) + KV
AI prompt cache. Same API contract as the Python FastAPI service in
`src/ai_assistant/`:

- `GET /api/health`
- `GET /api/suggestion/{aoiId}/{kind}` (`summary`, `class_changes`, `project`)
- `POST /api/chat` (SSE `delta` / `done` / `error`)

The Python service stays as the reference implementation. Prompts, manifest
version and pre-rendered AOI fact sheets are generated from it:

```bash
python worker/scripts/sync_data.py          # update src/generated/assistant-data.ts
python worker/scripts/sync_data.py --check  # CI drift check
```

## Free-tier limits (Cloudflare Workers Free)

- 100,000 Worker requests/day, 10 ms CPU per request (waiting on LLM `fetch`
  and stream reads does not count as CPU).
- KV free: 100,000 reads/day and 1,000 writes/day. The AI prompt cache only
  writes once per `version:aoiId:kind` (about 23 writes per manifest version).
- LLM API usage is still billed by MiniMax; the cache avoids repeated calls
  for the three suggestion-chip prompts.

## Local dev

```bash
cd worker
npm install
cp .dev.vars.example .dev.vars   # add AI_API_KEY (gitignored)

# Terminal 1 — Worker on http://127.0.0.1:8787 (local KV simulation)
npx wrangler dev

# Terminal 2 — point the viewer at the Worker
# web/.env.local: VITE_CHAT_API_URL=http://127.0.0.1:8787
cd web && npm run dev
```

Tests / typecheck:

```bash
cd worker
npm run typecheck
npm test
npm run dry-run
```

## One-time Cloudflare deploy (manual Wrangler)

```bash
cd worker
npx wrangler login                              # browser OAuth; no API token needed
npx wrangler kv namespace create AI_PROMPT_CACHE
# paste the returned KV namespace id into worker/wrangler.toml

npx wrangler secret put AI_API_KEY               # paste MiniMax key
npx wrangler deploy                              # prints https://scd-ai-assistant.<subdomain>.workers.dev
```

`AI_API_KEY` is stored as a Cloudflare Worker secret — never committed and
never put in the GitHub Pages build. Non-secret vars (`AI_BASE_URL`,
`AI_MODEL`, `AI_FALLBACK_MODEL`, `ALLOWED_ORIGINS`) live in `wrangler.toml`.

Then set the GitHub Pages repository variable:

- **Settings → Secrets and variables → Actions → Variables**
- `VITE_CHAT_API_URL` = `https://scd-ai-assistant.<subdomain>.workers.dev`
- Re-run **Actions → Deploy web to GitHub Pages**.

Verify:

```bash
curl https://scd-ai-assistant.<subdomain>.workers.dev/api/health
```

Expect `"modelConfigured": true`, `"model": "DeepSeek-Flash"`,
`"fallbackModel": "MiniMax-M3.1-Flash"`, `"runtime": "cloudflare-worker"`.

Notes:

- KV is eventually consistent; a cache write on one edge may take a moment to
  appear on another edge (worst case one extra LLM call).
- The cache is only used for the three suggestion chips. Every typed prompt
  goes to `/api/chat` and streams from the LLM.
- Free plan: exceeding 100k requests/day returns Cloudflare Error 1027; CPU
  overruns return Error 1102. For a demo/portfolio site this is ample.
- If you prefer another host, the root `Dockerfile` / `render.yaml` still run
  the Python FastAPI service.
