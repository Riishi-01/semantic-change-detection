import type { Env } from "./env";
import { AOIS, MANIFEST_VERSION } from "./generated/assistant-data";
import {
  LlmError,
  LlmNotConfigured,
  isConfigured,
  llmConfigFromEnv,
  missingConfigFields,
} from "./llm";
import {
  UnknownAoiError,
  UnknownKindError,
  getSuggestion,
  hasAoi,
  streamChat,
} from "./service";

const DEFAULT_ALLOWED_ORIGINS =
  "http://127.0.0.1:5173,http://localhost:5173";

function allowedOrigins(env: Env): string[] {
  return (env.ALLOWED_ORIGINS || DEFAULT_ALLOWED_ORIGINS)
    .split(",")
    .map((origin) => origin.trim())
    .filter(Boolean);
}

function corsHeaders(request: Request, env: Env): Record<string, string> {
  const origin = request.headers.get("Origin");
  if (!origin) return {};
  const allowed = allowedOrigins(env);
  if (allowed.includes("*")) {
    return {
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
      "Access-Control-Allow-Headers": "Content-Type, Accept",
      Vary: "Origin",
    };
  }
  if (!allowed.includes(origin)) return {};
  return {
    "Access-Control-Allow-Origin": origin,
    "Access-Control-Allow-Methods": "GET, POST, OPTIONS",
    "Access-Control-Allow-Headers": "Content-Type, Accept",
    Vary: "Origin",
  };
}

function jsonResponse(
  data: unknown,
  status: number,
  request: Request,
  env: Env,
): Response {
  return new Response(JSON.stringify(data), {
    status,
    headers: {
      "Content-Type": "application/json; charset=utf-8",
      ...corsHeaders(request, env),
    },
  });
}

function sseFrame(event: string, data: string): string {
  return `event: ${event}\ndata: ${data}\n\n`;
}

async function handleSuggestion(
  request: Request,
  env: Env,
  aoiId: string,
  kind: string,
): Promise<Response> {
  if (!hasAoi(aoiId)) {
    return jsonResponse({ detail: `Unknown AOI: ${aoiId}` }, 404, request, env);
  }
  try {
    const result = await getSuggestion(env, aoiId, kind);
    return jsonResponse(result, 200, request, env);
  } catch (err) {
    if (err instanceof UnknownKindError) {
      return jsonResponse({ detail: err.message }, 422, request, env);
    }
    if (err instanceof UnknownAoiError) {
      return jsonResponse({ detail: err.message }, 404, request, env);
    }
    if (err instanceof LlmNotConfigured) {
      return jsonResponse({ detail: err.message }, 503, request, env);
    }
    if (err instanceof LlmError) {
      return jsonResponse({ detail: err.message }, 502, request, env);
    }
    console.error("Suggestion request failed", err);
    return jsonResponse({ detail: "Assistant request failed" }, 500, request, env);
  }
}

async function handleChat(request: Request, env: Env): Promise<Response> {
  let body: unknown;
  try {
    body = await request.json();
  } catch {
    return jsonResponse({ detail: "Invalid JSON body" }, 422, request, env);
  }
  if (typeof body !== "object" || body === null) {
    return jsonResponse({ detail: "Invalid request body" }, 422, request, env);
  }
  const payload = body as {
    aoiId?: unknown;
    history?: unknown;
    prompt?: unknown;
  };
  const aoiId = typeof payload.aoiId === "string" ? payload.aoiId : "";
  if (!aoiId) {
    return jsonResponse({ detail: "aoiId is required" }, 422, request, env);
  }
  if (!hasAoi(aoiId)) {
    return jsonResponse({ detail: `Unknown AOI: ${aoiId}` }, 404, request, env);
  }
  const prompt = typeof payload.prompt === "string" ? payload.prompt.trim() : "";
  if (prompt.length > 2000) {
    return jsonResponse({ detail: "Prompt is too long" }, 422, request, env);
  }
  const history = Array.isArray(payload.history) ? payload.history : [];
  if (history.length > 40) {
    return jsonResponse({ detail: "History is too long" }, 422, request, env);
  }
  if (
    history.some(
      (item) =>
        typeof item !== "object" ||
        item === null ||
        typeof (item as { content?: unknown }).content === "string" &&
          ((item as { content: string }).content.length > 4000),
    )
  ) {
    return jsonResponse({ detail: "Invalid history message" }, 422, request, env);
  }
  if (!prompt && history.length === 0) {
    return jsonResponse({ detail: "Provide a prompt or history" }, 422, request, env);
  }

  const config = llmConfigFromEnv(env);
  if (!isConfigured(config)) {
    return jsonResponse(
      {
        detail: `Model API is not configured; set ${missingConfigFields(config).join(", ")}`,
      },
      503,
      request,
      env,
    );
  }

  const encoder = new TextEncoder();
  const cors = corsHeaders(request, env);
  const stream = new ReadableStream<Uint8Array>({
    async start(controller) {
      const send = (event: string, data: string) => {
        try {
          controller.enqueue(encoder.encode(sseFrame(event, data)));
        } catch {
          // client disconnected
        }
      };
      try {
        for await (const delta of streamChat(
          env,
          aoiId,
          history,
          prompt || null,
          config,
          request.signal,
        )) {
          if (delta) send("delta", JSON.stringify({ text: delta }));
        }
        send("done", "[DONE]");
      } catch (err) {
        if (request.signal.aborted) {
          // client disconnected; close quietly
        } else if (err instanceof LlmNotConfigured || err instanceof LlmError) {
          send("error", JSON.stringify({ message: err.message }));
        } else {
          console.error("Chat request failed", err);
          send("error", JSON.stringify({ message: "Assistant request failed" }));
        }
      } finally {
        try {
          controller.close();
        } catch {
          // stream already closed
        }
      }
    },
  });

  return new Response(stream, {
    status: 200,
    headers: {
      "Content-Type": "text/event-stream",
      "Cache-Control": "no-cache",
      Connection: "keep-alive",
      "X-Accel-Buffering": "no",
      ...cors,
    },
  });
}

async function handleRequest(request: Request, env: Env): Promise<Response> {
  const url = new URL(request.url);
  const path = url.pathname.replace(/\/+$/, "") || "/";

  if (request.method === "OPTIONS") {
    const cors = corsHeaders(request, env);
    return new Response(null, { status: 204, headers: cors });
  }

  if (path === "/api/health" && request.method === "GET") {
    const config = llmConfigFromEnv(env);
    const models = [config.model, config.fallbackModel].filter(Boolean);
    return jsonResponse(
      {
        ok: true,
        version: MANIFEST_VERSION,
        aois: Object.keys(AOIS).length,
        modelConfigured: isConfigured(config),
        model: config.model || null,
        fallbackModel: config.fallbackModel || null,
        models,
        runtime: "cloudflare-worker",
        cache: "kv",
      },
      200,
      request,
      env,
    );
  }

  const suggestionMatch = path.match(/^\/api\/suggestion\/([^/]+)\/([^/]+)$/);
  if (suggestionMatch && request.method === "GET") {
    const aoiId = decodeURIComponent(suggestionMatch[1]);
    const kind = decodeURIComponent(suggestionMatch[2]);
    return handleSuggestion(request, env, aoiId, kind);
  }

  if (path === "/api/chat" && request.method === "POST") {
    return handleChat(request, env);
  }

  return jsonResponse({ detail: "Not Found" }, 404, request, env);
}

export default {
  async fetch(request: Request, env: Env): Promise<Response> {
    try {
      return await handleRequest(request, env);
    } catch (err) {
      console.error("Unhandled worker error", err);
      return jsonResponse({ detail: "Assistant request failed" }, 500, request, env);
    }
  },
};
