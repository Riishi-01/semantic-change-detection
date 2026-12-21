import type { Env } from "./env";
import {
  DEFAULT_MAX_TOKENS,
  DEFAULT_TEMPERATURE,
} from "./generated/assistant-data";

export interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export class LlmError extends Error {
  constructor(message: string) {
    super(message);
    this.name = "LlmError";
  }
}

export class LlmNotConfigured extends LlmError {
  constructor(message: string) {
    super(message);
    this.name = "LlmNotConfigured";
  }
}

export interface LlmConfig {
  baseUrl: string;
  apiKey: string;
  model: string;
  temperature: number;
  maxTokens: number;
  timeoutMs: number;
  fallbackModel: string;
  fallbackBaseUrl: string;
  fallbackApiKey: string;
}

function envValue(value: string | undefined): string {
  return (value ?? "").trim();
}

function envNumber(value: string | undefined, fallback: number): number {
  if (!value) return fallback;
  const parsed = Number(value);
  return Number.isFinite(parsed) ? parsed : fallback;
}

export function llmConfigFromEnv(env: Env): LlmConfig {
  return {
    baseUrl: envValue(env.AI_BASE_URL),
    apiKey: envValue(env.AI_API_KEY),
    model: envValue(env.AI_MODEL),
    temperature: envNumber(env.AI_TEMPERATURE, DEFAULT_TEMPERATURE),
    maxTokens: envNumber(env.AI_MAX_TOKENS, DEFAULT_MAX_TOKENS),
    timeoutMs: 60_000,
    fallbackModel: envValue(env.AI_FALLBACK_MODEL),
    fallbackBaseUrl: envValue(env.AI_FALLBACK_BASE_URL),
    fallbackApiKey: envValue(env.AI_FALLBACK_API_KEY),
  };
}

export function missingConfigFields(config: LlmConfig): string[] {
  const missing: string[] = [];
  if (!config.baseUrl) missing.push("AI_BASE_URL");
  if (!config.apiKey) missing.push("AI_API_KEY");
  if (!config.model) missing.push("AI_MODEL");
  return missing;
}

export function isConfigured(config: LlmConfig): boolean {
  return Boolean(config.baseUrl && config.apiKey && config.model);
}

export function modelCandidates(config: LlmConfig): LlmConfig[] {
  const candidates = [config];
  if (config.fallbackModel && config.fallbackModel !== config.model) {
    candidates.push({
      ...config,
      model: config.fallbackModel,
      baseUrl: config.fallbackBaseUrl || config.baseUrl,
      apiKey: config.fallbackApiKey || config.apiKey,
    });
  }
  return candidates;
}

function chatUrl(baseUrl: string): string {
  const base = baseUrl.replace(/\/+$/, "");
  if (base.endsWith("/chat/completions")) return base;
  return `${base}/chat/completions`;
}

function headers(config: LlmConfig): Record<string, string> {
  return {
    Authorization: `Bearer ${config.apiKey}`,
    "Content-Type": "application/json",
    Accept: "text/event-stream",
  };
}

function payload(
  messages: ChatMessage[],
  config: LlmConfig,
  stream: boolean,
): Record<string, unknown> {
  return {
    model: config.model,
    messages,
    temperature: config.temperature,
    max_tokens: config.maxTokens,
    stream,
  };
}

export function deltaFromSseData(data: string): string | null {
  if (!data || data === "[DONE]") return null;
  let parsed: unknown;
  try {
    parsed = JSON.parse(data);
  } catch {
    return null;
  }
  if (typeof parsed !== "object" || parsed === null) return null;
  const choices = (parsed as { choices?: unknown[] }).choices;
  if (!Array.isArray(choices) || choices.length === 0) return null;
  const choice = choices[0] as {
    delta?: { content?: unknown };
    message?: { content?: unknown };
  };
  const deltaContent = choice.delta?.content;
  if (typeof deltaContent === "string") return deltaContent;
  const messageContent = choice.message?.content;
  return typeof messageContent === "string" ? messageContent : null;
}

function errorMessage(response: Response, body: string): string {
  let detail = body.trim();
  try {
    const parsed = JSON.parse(body) as {
      error?: unknown;
      message?: unknown;
    };
    if (typeof parsed.error === "object" && parsed.error !== null) {
      const message = (parsed.error as { message?: unknown }).message;
      detail = String(message ?? JSON.stringify(parsed.error));
    } else if (parsed.error) {
      detail = String(parsed.error);
    } else if (parsed.message) {
      detail = String(parsed.message);
    }
  } catch {
    // keep raw detail
  }
  if (detail.length > 240) detail = `${detail.slice(0, 237)}...`;
  return `LLM request failed (${response.status}): ${detail || "empty response"}`;
}

interface Watchdog {
  signal: AbortSignal;
  timedOut: () => boolean;
  cleanup: () => void;
}

function createWatchdog(timeoutMs: number, external?: AbortSignal): Watchdog {
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  const onAbort = () => controller.abort();
  if (external) {
    if (external.aborted) controller.abort();
    else external.addEventListener("abort", onAbort, { once: true });
  }
  return {
    signal: controller.signal,
    timedOut: () => timedOut,
    cleanup: () => {
      clearTimeout(timer);
      external?.removeEventListener("abort", onAbort);
    },
  };
}

function bridgeError(
  err: unknown,
  watchdog: Watchdog,
  external?: AbortSignal,
): LlmError {
  if (err instanceof LlmError) return err;
  if (watchdog.timedOut()) return new LlmError("LLM request timed out");
  if (external?.aborted) return new LlmError("LLM request aborted");
  const name = err instanceof Error ? err.name : "Error";
  return new LlmError(`LLM connection failed: ${name}`);
}

async function completeForModel(
  messages: ChatMessage[],
  config: LlmConfig,
  external?: AbortSignal,
): Promise<string> {
  for (let attempt = 0; attempt < 2; attempt += 1) {
    const watchdog = createWatchdog(config.timeoutMs, external);
    let text = "";
    try {
      const response = await fetch(chatUrl(config.baseUrl), {
        method: "POST",
        headers: { ...headers(config), Accept: "application/json" },
        body: JSON.stringify(payload(messages, config, false)),
        signal: watchdog.signal,
      });
      if (response.status >= 400) {
        const body = await response.text();
        throw new LlmError(errorMessage(response, body));
      }
      let data: {
        choices?: Array<{ message?: { content?: unknown } }>;
      };
      try {
        data = (await response.json()) as typeof data;
      } catch {
        throw new LlmError("LLM returned an unexpected response");
      }
      const message = data.choices?.[0]?.message;
      if (!message || typeof message !== "object") {
        throw new LlmError("LLM returned an unexpected response");
      }
      const content = message.content;
      text = typeof content === "string" ? content.trim() : "";
    } catch (err) {
      throw bridgeError(err, watchdog, external);
    } finally {
      watchdog.cleanup();
    }
    if (text) return text;
    // Reasoning models occasionally return only reasoning_content / no content.
  }
  throw new LlmError("LLM returned an empty response");
}

export async function completeChatCompletion(
  messages: ChatMessage[],
  config: LlmConfig,
): Promise<string> {
  if (!isConfigured(config)) {
    throw new LlmNotConfigured(
      `Model API is not configured; set ${missingConfigFields(config).join(", ")}`,
    );
  }
  let lastError: LlmError | null = null;
  for (const candidate of modelCandidates(config)) {
    try {
      return await completeForModel(messages, candidate);
    } catch (err) {
      lastError = err instanceof LlmError ? err : new LlmError("LLM request failed");
    }
  }
  if (lastError) throw lastError;
  throw new LlmError("LLM returned an empty response");
}

async function* streamForModel(
  messages: ChatMessage[],
  config: LlmConfig,
  external?: AbortSignal,
): AsyncGenerator<string> {
  const watchdog = createWatchdog(config.timeoutMs, external);
  let emitted = false;
  try {
    const response = await fetch(chatUrl(config.baseUrl), {
      method: "POST",
      headers: headers(config),
      body: JSON.stringify(payload(messages, config, true)),
      signal: watchdog.signal,
    });
    if (response.status >= 400) {
      const body = await response.text();
      throw new LlmError(errorMessage(response, body));
    }
    if (!response.body) {
      throw new LlmError("LLM response did not include a stream");
    }
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    try {
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, "\n");
        let newline = buffer.indexOf("\n");
        while (newline >= 0) {
          const line = buffer.slice(0, newline).trim();
          buffer = buffer.slice(newline + 1);
          if (line.startsWith("data:")) {
            const delta = deltaFromSseData(line.slice(5).trim());
            if (delta) {
              emitted = true;
              yield delta;
            }
          }
          newline = buffer.indexOf("\n");
        }
      }
      const tail = buffer.trim();
      if (tail.startsWith("data:")) {
        const delta = deltaFromSseData(tail.slice(5).trim());
        if (delta) {
          emitted = true;
          yield delta;
        }
      }
    } finally {
      try {
        reader.releaseLock();
      } catch {
        // reader may already be closed
      }
    }
    if (!emitted) {
      watchdog.cleanup();
      // Providers occasionally stream only reasoning tokens; fetch final text.
      const text = await completeForModel(messages, config, external);
      if (text) {
        emitted = true;
        yield text;
      }
    }
  } catch (err) {
    throw bridgeError(err, watchdog, external);
  } finally {
    watchdog.cleanup();
  }
}

export async function* streamChatCompletion(
  messages: ChatMessage[],
  config: LlmConfig,
  signal?: AbortSignal,
): AsyncGenerator<string> {
  if (!isConfigured(config)) {
    throw new LlmNotConfigured(
      `Model API is not configured; set ${missingConfigFields(config).join(", ")}`,
    );
  }
  let lastError: LlmError | null = null;
  for (const candidate of modelCandidates(config)) {
    let emitted = false;
    try {
      for await (const delta of streamForModel(messages, candidate, signal)) {
        emitted = true;
        yield delta;
      }
      return;
    } catch (err) {
      const error = err instanceof LlmError ? err : new LlmError("LLM request failed");
      if (emitted || signal?.aborted) throw error;
      lastError = error;
    }
  }
  if (lastError) throw lastError;
  throw new LlmError("LLM returned an empty response");
}
