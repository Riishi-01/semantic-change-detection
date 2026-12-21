import { getCached, setCached } from "./cache";
import type { Env } from "./env";
import {
  AOIS,
  CHAT_SYSTEM,
  CLASS_CHANGES_SYSTEM,
  CLASS_CHANGES_USER,
  MANIFEST_VERSION,
  PROJECT_DETAILS,
  PROJECT_USER,
  SUGGESTION_KINDS,
  SUMMARY_SYSTEM,
  SUMMARY_USER,
  type AoiPromptData,
  type SuggestionKind,
} from "./generated/assistant-data";
import {
  LlmNotConfigured,
  completeChatCompletion,
  isConfigured,
  llmConfigFromEnv,
  missingConfigFields,
  streamChatCompletion,
  type ChatMessage,
  type LlmConfig,
} from "./llm";

export const MAX_HISTORY_MESSAGES = 10;
export const MAX_HISTORY_CHARS = 6000;

export class UnknownAoiError extends Error {
  constructor(aoiId: string) {
    super(`Unknown AOI: ${aoiId}`);
    this.name = "UnknownAoiError";
  }
}

export class UnknownKindError extends Error {
  constructor(kind: string) {
    super(`Unknown suggestion kind: ${kind}`);
    this.name = "UnknownKindError";
  }
}

export function hasAoi(aoiId: string): boolean {
  return Object.prototype.hasOwnProperty.call(AOIS, aoiId);
}

export function getAoi(aoiId: string): AoiPromptData {
  if (!hasAoi(aoiId)) throw new UnknownAoiError(aoiId);
  return AOIS[aoiId as keyof typeof AOIS];
}

export function validateSuggestionKind(kind: string): SuggestionKind {
  if (!(SUGGESTION_KINDS as readonly string[]).includes(kind)) {
    throw new UnknownKindError(kind);
  }
  return kind as SuggestionKind;
}

function plain(text: string): string {
  return text
    .normalize("NFKD")
    .replace(/\p{M}/gu, "")
    .toLowerCase();
}

function contextHeader(aoi: AoiPromptData): string {
  const lat = aoi.center.lat;
  const lon = aoi.center.lon;
  const ns = lat >= 0 ? "N" : "S";
  const ew = lon >= 0 ? "E" : "W";
  return (
    `**${aoi.name}** · ${Math.abs(lat).toFixed(5)}°${ns}, ` +
    `${Math.abs(lon).toFixed(5)}°${ew} · ` +
    `${aoi.dates.before} → ${aoi.dates.after}`
  );
}

export function hasAoiContext(text: string, aoi: AoiPromptData): boolean {
  const body = plain(text);
  const names = new Set([
    plain(aoi.name),
    plain(aoi.shortName),
    plain(aoi.name.split(",")[0]),
  ]);
  const hasPlace = [...names].some((name) => Boolean(name) && body.includes(name));
  const hasTime =
    (text.includes(aoi.dates.before) && text.includes(aoi.dates.after)) ||
    (text.includes(aoi.dates.before.slice(0, 4)) &&
      text.includes(aoi.dates.after.slice(0, 4)));
  const numbers: number[] = [];
  for (const match of text.matchAll(/\d+(?:\.\d+)?/g)) {
    const value = Number(match[0]);
    if (Number.isFinite(value)) numbers.push(value);
  }
  const lat = Math.abs(aoi.center.lat);
  const lon = Math.abs(aoi.center.lon);
  const hasCoords =
    numbers.some((value) => Math.abs(value - lat) <= 0.05) &&
    numbers.some((value) => Math.abs(value - lon) <= 0.05);
  return Boolean(hasPlace && hasTime && hasCoords);
}

function systemContent(instructions: string, aoi: AoiPromptData): string {
  return (
    `${instructions}\n\nPROJECT DETAILS:\n${PROJECT_DETAILS}\n\n` +
    `AOI DETAILS:\n${aoi.factSheet}`
  );
}

export function buildSummaryMessages(aoiId: string): ChatMessage[] {
  const aoi = getAoi(aoiId);
  return [
    { role: "system", content: systemContent(SUMMARY_SYSTEM, aoi) },
    { role: "user", content: SUMMARY_USER },
  ];
}

export function buildClassChangesMessages(aoiId: string): ChatMessage[] {
  const aoi = getAoi(aoiId);
  return [
    { role: "system", content: systemContent(CLASS_CHANGES_SYSTEM, aoi) },
    { role: "user", content: CLASS_CHANGES_USER },
  ];
}

export function buildProjectMessages(): ChatMessage[] {
  return [
    {
      role: "system",
      content: `${CHAT_SYSTEM}\n\nPROJECT DETAILS:\n${PROJECT_DETAILS}`,
    },
    { role: "user", content: PROJECT_USER },
  ];
}

export function buildSuggestionMessages(
  kind: SuggestionKind,
  aoiId?: string,
): ChatMessage[] {
  if (kind === "project") return buildProjectMessages();
  if (!aoiId) throw new Error("An AOI id is required for this suggestion kind");
  if (kind === "summary") return buildSummaryMessages(aoiId);
  if (kind === "class_changes") return buildClassChangesMessages(aoiId);
  throw new UnknownKindError(kind);
}

function normalizeHistory(history: unknown): ChatMessage[] {
  if (!Array.isArray(history)) return [];
  const result: ChatMessage[] = [];
  for (const item of history) {
    if (typeof item !== "object" || item === null) continue;
    const candidate = item as { role?: unknown; content?: unknown };
    const role = candidate.role;
    const content =
      typeof candidate.content === "string" ? candidate.content.trim() : "";
    if ((role !== "user" && role !== "assistant") || !content) continue;
    result.push({ role, content });
  }
  return result;
}

function trimHistory(
  messages: ChatMessage[],
  maxMessages = MAX_HISTORY_MESSAGES,
  maxChars = MAX_HISTORY_CHARS,
): ChatMessage[] {
  let trimmed = messages.slice(-maxMessages);
  const chars = (items: ChatMessage[]) =>
    items.reduce((sum, item) => sum + item.content.length, 0);
  while (trimmed.length > 1 && chars(trimmed) > maxChars) {
    trimmed = trimmed.slice(1);
  }
  return trimmed;
}

export function buildChatMessages(
  aoiId: string,
  history: unknown,
  prompt?: string | null,
  cachedSummary?: string | null,
): ChatMessage[] {
  const aoi = getAoi(aoiId);
  const system = systemContent(CHAT_SYSTEM, aoi);
  let convo = normalizeHistory(history);
  const cleanedPrompt = (prompt ?? "").trim();
  if (cleanedPrompt) {
    const last = convo[convo.length - 1];
    if (!(last && last.role === "user" && last.content === cleanedPrompt)) {
      convo.push({ role: "user", content: cleanedPrompt });
    }
  }
  const summary = (cachedSummary ?? "").trim();
  if (
    summary &&
    !convo.some((message) => message.role === "assistant" && message.content === summary)
  ) {
    convo = [{ role: "assistant", content: summary }, ...convo];
  }
  if (convo.length === 0) {
    throw new Error("At least one user prompt or history message is required");
  }
  convo = trimHistory(convo);
  return [{ role: "system", content: system }, ...convo];
}

export interface SuggestionResponse {
  aoiId: string;
  kind: SuggestionKind;
  version: string;
  cached: boolean;
  text: string;
}

export async function getSuggestion(
  env: Env,
  aoiId: string,
  kindInput: string,
  configOverride?: LlmConfig,
): Promise<SuggestionResponse> {
  const kind = validateSuggestionKind(kindInput);
  const aoi = getAoi(aoiId);
  const version = MANIFEST_VERSION;
  const cacheAoi = kind === "project" ? undefined : aoiId;
  const cached = await getCached(env, version, kind, cacheAoi);
  if (cached) {
    return { aoiId, kind, version, cached: true, text: cached };
  }
  const config = configOverride ?? llmConfigFromEnv(env);
  if (!isConfigured(config)) {
    throw new LlmNotConfigured(
      `Model API is not configured; set ${missingConfigFields(config).join(", ")}`,
    );
  }

  const messages = buildSuggestionMessages(kind, aoiId);
  let text: string;
  if (kind === "project") {
    text = await completeChatCompletion(messages, config);
  } else {
    let candidateText = "";
    for (let attempt = 0; attempt < 2; attempt += 1) {
      candidateText = await completeChatCompletion(messages, config);
      if (hasAoiContext(candidateText, aoi)) break;
    }
    if (!hasAoiContext(candidateText, aoi)) {
      candidateText = `${contextHeader(aoi)}\n${candidateText}`;
    }
    text = candidateText;
  }

  await setCached(env, version, kind, cacheAoi, text);
  return { aoiId, kind, version, cached: false, text };
}

export async function* streamChat(
  env: Env,
  aoiId: string,
  history: unknown,
  prompt?: string | null,
  configOverride?: LlmConfig,
  signal?: AbortSignal,
): AsyncGenerator<string> {
  getAoi(aoiId);
  const version = MANIFEST_VERSION;
  const cachedSummary = await getCached(env, version, "summary", aoiId);
  const messages = buildChatMessages(aoiId, history, prompt, cachedSummary);
  const config = configOverride ?? llmConfigFromEnv(env);
  if (!isConfigured(config)) {
    throw new LlmNotConfigured(
      `Model API is not configured; set ${missingConfigFields(config).join(", ")}`,
    );
  }
  for await (const delta of streamChatCompletion(messages, config, signal)) {
    yield delta;
  }
}
