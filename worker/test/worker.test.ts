import { afterEach, describe, expect, it, vi } from "vitest";

import worker from "../src/index";
import { cacheKey } from "../src/cache";
import type { Env } from "../src/env";
import { MANIFEST_VERSION } from "../src/generated/assistant-data";
import {
  completeChatCompletion,
  deltaFromSseData,
  llmConfigFromEnv,
  type ChatMessage,
} from "../src/llm";
import {
  buildChatMessages,
  buildProjectMessages,
  buildSuggestionMessages,
  getAoi,
  getSuggestion,
  hasAoiContext,
} from "../src/service";

class FakeKV {
  store = new Map<string, string>();

  async get(key: string): Promise<string | null> {
    return this.store.get(key) ?? null;
  }

  async put(key: string, value: string): Promise<void> {
    this.store.set(key, value);
  }
}

const SATAMRAI_BRIEF =
  "**Satamrai, Shamshabad, Hyderabad** · 17.28008°N, 78.42986°E · " +
  "2020-03-29 → 2024-03-23.\n- Brief class changes.";

function makeEnv(overrides: Partial<Env> = {}): Env {
  return {
    AI_PROMPT_CACHE: new FakeKV() as unknown as KVNamespace,
    AI_BASE_URL: "https://example.test/v1",
    AI_API_KEY: "test-key",
    AI_MODEL: "DeepSeek-Flash",
    AI_FALLBACK_MODEL: "MiniMax-M3.1-Flash",
    ALLOWED_ORIGINS: "https://riishi-01.github.io",
    ...overrides,
  };
}

function jsonCompletion(content?: string): Response {
  const message: Record<string, string> = { role: "assistant" };
  if (content !== undefined) message.content = content;
  else message.reasoning_content = "thinking only";
  return new Response(JSON.stringify({ choices: [{ message }] }), {
    status: 200,
    headers: { "Content-Type": "application/json" },
  });
}

function streamCompletion(chunks: string[]): Response {
  const body =
    chunks
      .map(
        (chunk) =>
          `data: ${JSON.stringify({ choices: [{ delta: { content: chunk } }] })}\n\n`,
      )
      .join("") + "data: [DONE]\n\n";
  return new Response(body, {
    status: 200,
    headers: { "Content-Type": "text/event-stream" },
  });
}

function requestBody(init?: RequestInit): {
  model?: string;
  messages?: ChatMessage[];
  stream?: boolean;
} {
  return JSON.parse(String(init?.body ?? "{}"));
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe("worker helpers", () => {
  it("scopes cache keys per AOI and keeps project global", () => {
    expect(cacheKey("v1", "summary", "satamrai")).toBe("v1:satamrai:summary");
    expect(cacheKey("v1", "class_changes", "satamrai")).toBe(
      "v1:satamrai:class_changes",
    );
    expect(cacheKey("v1", "project", "satamrai")).toBe("v1:project");
    expect(cacheKey("v1", "project")).toBe("v1:project");
  });

  it("parses SSE deltas", () => {
    expect(deltaFromSseData("[DONE]")).toBeNull();
    expect(deltaFromSseData("not-json")).toBeNull();
    expect(
      deltaFromSseData(
        JSON.stringify({ choices: [{ delta: { content: "Hi" } }] }),
      ),
    ).toBe("Hi");
  });

  it("validates AOI context and builds identical project messages", () => {
    const project = buildProjectMessages();
    expect(project[0].content).toContain("PROJECT DETAILS");
    expect(project[0].content).not.toContain("AOI DETAILS:\n");
    expect(project[0].content).not.toContain("Satamrai");
    expect(buildSuggestionMessages("project", "satamrai")).toEqual(project);

    const chat = buildChatMessages(
      "satamrai",
      [{ role: "user", content: "What changed?" }],
      "Explain ambiguous pixels",
      "Cached brief.",
    );
    expect(chat.map((message) => message.role)).toEqual([
      "system",
      "assistant",
      "user",
      "user",
    ]);
    expect(chat[1].content).toBe("Cached brief.");
    expect(chat[chat.length - 1].content).toBe("Explain ambiguous pixels");
    expect(hasAoiContext(SATAMRAI_BRIEF, getAoi("satamrai"))).toBe(true);
    expect(hasAoiContext("no context", getAoi("satamrai"))).toBe(false);
  });
});

describe("suggestion cache + fallback", () => {
  it("caches summary per AOI, class changes separately, project globally", async () => {
    const env = makeEnv();
    const calls: { model: string; messages: ChatMessage[] }[] = [];
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      const body = requestBody(init);
      calls.push({ model: body.model ?? "", messages: body.messages ?? [] });
      const system = body.messages?.[0]?.content ?? "";
      if (!system.includes("AOI DETAILS:\n")) {
        return jsonCompletion("Project explanation (same everywhere).");
      }
      if (system.includes('Answer "Biggest class changes"')) {
        return jsonCompletion(SATAMRAI_BRIEF);
      }
      return jsonCompletion(SATAMRAI_BRIEF);
    });
    vi.stubGlobal("fetch", fetchMock);

    const summary1 = await getSuggestion(env, "satamrai", "summary");
    const summary2 = await getSuggestion(env, "satamrai", "summary");
    const classes = await getSuggestion(env, "satamrai", "class_changes");
    const project1 = await getSuggestion(env, "satamrai", "project");
    const project2 = await getSuggestion(env, "amsterdam", "project");

    expect(summary1.cached).toBe(false);
    expect(summary2.cached).toBe(true);
    expect(summary2.text).toBe(summary1.text);
    expect(classes.text).toBe(SATAMRAI_BRIEF);
    expect(project1.cached).toBe(false);
    expect(project2.cached).toBe(true);
    expect(project1.text).toBe(project2.text);
    expect(calls).toHaveLength(3);
    expect(calls[2].messages[0].content).not.toContain("AOI DETAILS:\n");

    const kv = env.AI_PROMPT_CACHE as unknown as FakeKV;
    expect(kv.store.has(`${MANIFEST_VERSION}:satamrai:summary`)).toBe(true);
    expect(kv.store.has(`${MANIFEST_VERSION}:satamrai:class_changes`)).toBe(true);
    expect(kv.store.has(`${MANIFEST_VERSION}:project`)).toBe(true);
  });

  it("retries then prepends the deterministic header when context is missing", async () => {
    const env = makeEnv();
    const fetchMock = vi.fn(async () => jsonCompletion("Brief without context."));
    vi.stubGlobal("fetch", fetchMock);

    const result = await getSuggestion(env, "satamrai", "class_changes");
    expect(fetchMock).toHaveBeenCalledTimes(2);
    expect(result.text).toContain("Satamrai, Shamshabad, Hyderabad");
    expect(result.text).toContain("17.28008°N, 78.42986°E");
    expect(result.text).toContain("2020-03-29 → 2024-03-23");
    expect(result.text).toContain("Brief without context.");
  });

  it("falls back when primary returns missing content field", async () => {
    const env = makeEnv();
    const models: string[] = [];
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      const body = requestBody(init);
      models.push(body.model ?? "");
      if (body.model === "DeepSeek-Flash") return jsonCompletion(undefined);
      return jsonCompletion("fallback answer");
    });
    vi.stubGlobal("fetch", fetchMock);

    const config = llmConfigFromEnv(env);
    const messages: ChatMessage[] = [{ role: "user", content: "hi" }];
    const answer = await completeChatCompletion(messages, config);
    expect(answer).toBe("fallback answer");
    expect(models).toEqual([
      "DeepSeek-Flash",
      "DeepSeek-Flash",
      "MiniMax-M3.1-Flash",
    ]);
  });
});

describe("worker HTTP routes", () => {
  it("serves health and CORS, and rejects bad routes", async () => {
    const env = makeEnv();
    const health = await worker.fetch(
      new Request("https://worker.test/api/health", {
        headers: { Origin: "https://riishi-01.github.io" },
      }),
      env,
    );
    expect(health.status).toBe(200);
    expect(health.headers.get("Access-Control-Allow-Origin")).toBe(
      "https://riishi-01.github.io",
    );
    const body = await health.json();
    expect(body).toMatchObject({
      ok: true,
      version: MANIFEST_VERSION,
      aois: 11,
      modelConfigured: true,
      model: "DeepSeek-Flash",
      fallbackModel: "MiniMax-M3.1-Flash",
      runtime: "cloudflare-worker",
      cache: "kv",
    });

    const preflight = await worker.fetch(
      new Request("https://worker.test/api/chat", {
        method: "OPTIONS",
        headers: { Origin: "https://riishi-01.github.io" },
      }),
      env,
    );
    expect(preflight.status).toBe(204);
    expect(preflight.headers.get("Access-Control-Allow-Methods")).toContain("POST");

    const missing = await worker.fetch(
      new Request("https://worker.test/api/suggestion/missing/summary"),
      env,
    );
    expect(missing.status).toBe(404);
    const badKind = await worker.fetch(
      new Request("https://worker.test/api/suggestion/satamrai/other"),
      env,
    );
    expect(badKind.status).toBe(422);

    const unconfigured = makeEnv({ AI_API_KEY: "" });
    const unavailable = await worker.fetch(
      new Request("https://worker.test/api/suggestion/satamrai/summary"),
      unconfigured,
    );
    expect(unavailable.status).toBe(503);
  });

  it("caches chip endpoints and sends typed chat to SSE", async () => {
    const env = makeEnv();
    const kv = env.AI_PROMPT_CACHE as unknown as FakeKV;
    const captured: { model: string; messages: ChatMessage[]; stream: boolean }[] = [];
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      const body = requestBody(init);
      captured.push({
        model: body.model ?? "",
        messages: body.messages ?? [],
        stream: Boolean(body.stream),
      });
      if (body.stream) return streamCompletion(["Hello ", "world"]);
      return jsonCompletion(SATAMRAI_BRIEF);
    });
    vi.stubGlobal("fetch", fetchMock);

    const first = await worker.fetch(
      new Request("https://worker.test/api/suggestion/satamrai/summary"),
      env,
    );
    expect(first.status).toBe(200);
    expect(((await first.json()) as { cached: boolean }).cached).toBe(false);
    const second = await worker.fetch(
      new Request("https://worker.test/api/suggestion/satamrai/summary"),
      env,
    );
    expect(((await second.json()) as { cached: boolean }).cached).toBe(true);
    expect(fetchMock).toHaveBeenCalledTimes(1);
    expect(kv.store.has(`${MANIFEST_VERSION}:satamrai:summary`)).toBe(true);

    const chat = await worker.fetch(
      new Request("https://worker.test/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ aoiId: "satamrai", history: [], prompt: "hi" }),
      }),
      env,
    );
    expect(chat.status).toBe(200);
    expect(chat.headers.get("Content-Type")).toContain("text/event-stream");
    const text = await chat.text();
    expect(text).toContain("event: delta");
    expect(text).toContain('"Hello "');
    expect(text).toContain('"world"');
    expect(text).toContain("event: done");
    expect(captured[1].stream).toBe(true);
    expect(captured[1].messages[captured[1].messages.length - 1]).toEqual({
      role: "user",
      content: "hi",
    });
  });

  it("falls back to MiniMax when primary stream fails", async () => {
    const env = makeEnv();
    const models: string[] = [];
    const fetchMock = vi.fn(async (_url: string, init?: RequestInit) => {
      const body = requestBody(init);
      models.push(body.model ?? "");
      if (body.model === "DeepSeek-Flash") {
        return new Response(JSON.stringify({ error: { message: "down" } }), {
          status: 500,
        });
      }
      return streamCompletion(["fallback ", "stream"]);
    });
    vi.stubGlobal("fetch", fetchMock);

    const chat = await worker.fetch(
      new Request("https://worker.test/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          aoiId: "satamrai",
          history: [],
          prompt: "Explain the project",
        }),
      }),
      env,
    );
    const text = await chat.text();
    expect(text).toContain("fallback ");
    expect(text).toContain("stream");
    expect(text).toContain("event: done");
    expect(models).toEqual(["DeepSeek-Flash", "MiniMax-M3.1-Flash"]);
  });
});
