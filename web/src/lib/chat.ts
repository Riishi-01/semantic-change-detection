import type { AoiContext } from './aoi';
import { PacedTextStream } from './pacing';

export type ChatRole = 'user' | 'assistant';

export interface ChatMessage {
  id: string;
  role: ChatRole;
  content: string;
}

export interface ContextNotice {
  id: string;
  kind: 'context';
  label: string;
}

export interface StreamHandlers {
  onToken: (token: string) => void;
  signal?: AbortSignal;
}

export type SuggestionKind = 'summary' | 'class_changes' | 'project';

export interface AoiSuggestionResponse {
  aoiId: string;
  kind: SuggestionKind;
  version: string;
  cached: boolean;
  text: string;
}

export const LIVE_ASSISTANT_OFFLINE_MESSAGE = "Live assistant isn't connected yet.";

const rawApiUrl = (import.meta.env.VITE_CHAT_API_URL ?? '').trim();
export const CHAT_API_URL = rawApiUrl.replace(/\/+$/, '');
export const isChatApiConfigured = CHAT_API_URL.length > 0;

function errorDetailFrom(value: unknown, fallback: string): string {
  if (typeof value === 'object' && value !== null && 'detail' in value) {
    const detail = (value as { detail?: unknown }).detail;
    if (typeof detail === 'string' && detail.trim()) return detail.trim();
  }
  if (typeof value === 'string' && value.trim()) return value.trim();
  return fallback;
}

export async function fetchSuggestion(
  aoiId: string,
  kind: SuggestionKind,
  signal?: AbortSignal,
): Promise<AoiSuggestionResponse> {
  if (!CHAT_API_URL) {
    throw new Error(LIVE_ASSISTANT_OFFLINE_MESSAGE);
  }
  const response = await fetch(
    `${CHAT_API_URL}/api/suggestion/${encodeURIComponent(aoiId)}/${kind}`,
    { method: 'GET', headers: { Accept: 'application/json' }, signal },
  );
  let payload: unknown = null;
  try {
    payload = await response.json();
  } catch {
    payload = null;
  }
  if (!response.ok) {
    throw new Error(
      errorDetailFrom(payload, `Assistant request failed (${response.status})`),
    );
  }
  return payload as AoiSuggestionResponse;
}

async function consumeChatStream(
  body: ReadableStream<Uint8Array>,
  onToken: (token: string) => void,
): Promise<void> {
  const reader = body.getReader();
  const decoder = new TextDecoder();
  let buffer = '';
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n');
      let boundary = buffer.indexOf('\n\n');
      while (boundary >= 0) {
        const rawEvent = buffer.slice(0, boundary);
        buffer = buffer.slice(boundary + 2);
        let event = 'message';
        const dataLines: string[] = [];
        for (const line of rawEvent.split('\n')) {
          if (line.startsWith('event:')) event = line.slice(6).trim();
          else if (line.startsWith('data:')) dataLines.push(line.slice(5).trimStart());
        }
        const data = dataLines.join('\n');
        if (event === 'delta') {
          try {
            const parsed = JSON.parse(data) as { text?: string };
            if (typeof parsed.text === 'string' && parsed.text) onToken(parsed.text);
          } catch {
            // Ignore malformed delta frames; keep the stream alive.
          }
        } else if (event === 'error') {
          let message = 'Assistant request failed';
          try {
            const parsed = JSON.parse(data) as { message?: string };
            if (parsed.message) message = parsed.message;
          } catch {
            // keep fallback message
          }
          throw new Error(message);
        } else if (event === 'done') {
          return;
        }
        boundary = buffer.indexOf('\n\n');
      }
    }
  } finally {
    try {
      reader.releaseLock();
    } catch {
      // reader may already be closed
    }
  }
}

async function streamFromApi(
  messages: ChatMessage[],
  context: AoiContext,
  { onToken, signal }: StreamHandlers,
): Promise<void> {
  const lastUser = [...messages].reverse().find((message) => message.role === 'user');
  const prompt = lastUser?.content.trim() ?? '';
  const lastIndex = lastUser ? messages.lastIndexOf(lastUser) : messages.length - 1;
  const history = messages
    .slice(0, Math.max(0, lastIndex))
    .map(({ role, content }) => ({ role, content }));

  const response = await fetch(`${CHAT_API_URL}/api/chat`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', Accept: 'text/event-stream' },
    body: JSON.stringify({ aoiId: context.id, history, prompt }),
    signal,
  });
  if (!response.ok) {
    let payload: unknown = null;
    try {
      payload = await response.json();
    } catch {
      payload = null;
    }
    throw new Error(
      errorDetailFrom(payload, `Chat request failed (${response.status})`),
    );
  }
  if (!response.body) {
    throw new Error('Chat response did not include a stream');
  }

  const pacer = new PacedTextStream({ onToken, signal });
  try {
    await consumeChatStream(response.body, (token) => pacer.push(token));
    pacer.finish();
    await pacer.done();
  } catch (err) {
    if (signal?.aborted) {
      pacer.abort();
      throw err;
    }
    pacer.finish();
    await pacer.done();
    throw err;
  }
}

export function newMessageId(): string {
  if (typeof crypto !== 'undefined' && 'randomUUID' in crypto) {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

/**
 * Stream a reply from the FastAPI assistant (SSE deltas paced at medium speed).
 * There is no built-in canned reply: without a configured API the caller shows
 * that the live assistant is not connected.
 */
export async function sendMessage(
  messages: ChatMessage[],
  context: AoiContext | null,
  { onToken, signal }: StreamHandlers,
): Promise<void> {
  if (!CHAT_API_URL) {
    throw new Error(LIVE_ASSISTANT_OFFLINE_MESSAGE);
  }
  if (!context) throw new Error('Select an AOI before asking the assistant');
  await streamFromApi(messages, context, { onToken, signal });
}
