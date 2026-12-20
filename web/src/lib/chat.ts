import type { AoiContext } from './aoi';
import {
  displayName,
  formatSignedHa,
  formatSignedPct,
} from './imagery';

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

export interface AoiSummaryResponse {
  aoiId: string;
  version: string;
  cached: boolean;
  summary: string;
}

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

export async function fetchAoiSummary(
  aoiId: string,
  signal?: AbortSignal,
): Promise<AoiSummaryResponse> {
  if (!CHAT_API_URL) {
    throw new Error('Chat API is not configured');
  }
  const response = await fetch(
    `${CHAT_API_URL}/api/summary/${encodeURIComponent(aoiId)}`,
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
      errorDetailFrom(payload, `Summary request failed (${response.status})`),
    );
  }
  return payload as AoiSummaryResponse;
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
  await consumeChatStream(response.body, onToken);
}

export function newMessageId(): string {
  if (typeof crypto !== 'undefined' && 'randomUUID' in crypto) {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

function pct(value: number): string {
  return `${value.toFixed(2)}%`;
}

function joinList(items: string[], conjunction = 'and'): string {
  if (items.length === 0) return '';
  if (items.length === 1) return items[0];
  if (items.length === 2) return `${items[0]} ${conjunction} ${items[1]}`;
  return `${items.slice(0, -1).join(', ')}, ${conjunction} ${items[items.length - 1]}`;
}

function topClassLine(context: AoiContext): string {
  const items = context.topClasses
    .slice(0, 3)
    .map((item) => `**${displayName(item.name)}** (${item.pct.toFixed(1)}%)`);
  return items.length ? joinList(items) : 'no confident changed classes';
}

function topTransitionLine(context: AoiContext): string {
  const items = context.topTransitions
    .slice(0, 3)
    .map(
      (item) =>
        `\`${displayName(item.from)} → ${displayName(item.to)}\` (${item.count.toLocaleString()} px)`,
    );
  return items.length ? joinList(items) : 'no confident transitions';
}

function netClassLine(context: AoiContext): string {
  const items = context.classTable
    .slice(0, 3)
    .map(
      (item) =>
        `**${displayName(item.name)}** ${item.beforeHa.toFixed(1)} → ${item.afterHa.toFixed(1)} ha (${formatSignedHa(item.changeHa)}, ${formatSignedPct(item.changePct)} of AOI)`,
    );
  return items.length ? joinList(items) : 'no net class area change';
}

function aoiHeader(context: AoiContext): string {
  return `**${context.name}** (${context.dates.before} → ${context.dates.after})`;
}

function buildDemoReply(prompt: string, context: AoiContext | null): string {
  const p = prompt.toLowerCase();

  if (!context) {
    return `I do not have an AOI loaded yet. Pick a place from the stage to ground answers in its dates, bounds, and change statistics.`;
  }

  if (p.includes('ambiguous') || p.includes('confidence')) {
    return `For ${aoiHeader(context)}, Stage 1 flags **${pct(context.changedPct)}** of the window as changed:

- **Ambiguous pixels** — ${context.ambiguousPixels.toLocaleString()} pixels (${context.ambiguousHa.toFixed(1)} ha), about **${context.ambiguousPctOfChanged.toFixed(1)}%** of flagged change, are below the Stage-2 confidence cutoff and stay code \`12\`.
- **Confident change** — the remaining **${context.confidentHa.toFixed(1)} ha** (${pct(context.confidentPct)} of the valid window) receives a land-cover class.
- **Reading it** — ambiguous pixels are where the two stages disagree in confidence: Stage 1 sees change above \`tau1\`, but Stage 2 is not sure enough about the new class. Review those pixels manually before trusting class totals.`;
  }

  if (p.includes('class') || p.includes('area') || p.includes('transition')) {
    return `For ${aoiHeader(context)}, confident change covers **${context.confidentHa.toFixed(1)} ha** (${pct(context.changedPct)} of the valid window):

- **Net class area change** — ${netClassLine(context)} (full-window Stage-2 area, predicted).
- **Top changed classes** — ${topClassLine(context)}.
- **Top transitions** — ${topTransitionLine(context)}.
- **Rare classes** — shrubland, snow, mangroves and moss are sparse or absent in the training AOI, so treat them cautiously.`;
  }

  if (p.includes('model') || p.includes('architecture') || p.includes('how')) {
    return `The pipeline has three stages:

- **Stage 1 — Siamese U-Net:** compares the earlier and later image and predicts a per-pixel change mask.
- **Stage 2 — Semantic U-Net:** labels the later image with 11 WorldCover classes.
- **Stage 3 — Composition:** combines both outputs into one \`uint8\` state raster using fixed rules.

Both models are frozen before composition, so the semantic stage never sees the change mask. For ${context.shortName}, those stages produce **${context.confidentHa.toFixed(1)} ha** of confident change and **${context.ambiguousHa.toFixed(1)} ha** of ambiguous pixels.`;
  }

  if (p.includes('accuracy') || p.includes('eval') || p.includes('caveat') || p.includes('trust')) {
    const domainCaveat =
      context.group === 'out_of_domain'
        ? `This AOI is **out-of-domain** (${context.groupLabel}), where external evaluation shows weaker performance on classes or regions unlike the training tiles.`
        : context.group === 'in_domain'
          ? `This AOI is an **in-domain** WorldCover tile (${context.groupLabel}), but outputs are still model predictions without ground truth.`
          : `This is a Hyderabad evaluation AOI (${context.groupLabel}), but outputs remain qualitative predictions without ground truth.`;
    return `Keep three caveats in mind for ${context.name}:

- **Predictions, not ground truth.** Change masks and \`from → to\` transitions come from the models.
- **Domain matters.** ${domainCaveat}
- **Confidence helps.** About **${context.ambiguousHa.toFixed(1)} ha** (${context.ambiguousPctOfChanged.toFixed(1)}% of flagged change) is ambiguous and needs human review.${context.note ? `\n\n**AOI note:** ${context.note}` : ''}

Always verify important findings against the source imagery.`;
  }

  if (p.includes('summar')) {
    return `${aoiHeader(context)} — ${context.groupLabel} · tile \`${context.tile}\` · centre ${context.centerLabel}.

- **Scale** — **${pct(context.changedPct)}** flagged as changed; **${context.confidentHa.toFixed(1)} ha** confident change (${pct(context.confidentPct)} of valid), plus **${context.ambiguousHa.toFixed(1)} ha** ambiguous (${context.ambiguousPctOfChanged.toFixed(1)}% of flagged change).
- **Composition** — top changed classes: ${topClassLine(context)}.
- **Net class area change** — ${netClassLine(context)}.
- **Transitions** — ${topTransitionLine(context)}.${context.note ? `\n- **Caveat** — ${context.note}` : ''}

This is a local demo response built from the manifest statistics for the active AOI — wire a model API in \`src/lib/chat.ts\` to generate live prose from the same context object.`;
  }

  return `For ${aoiHeader(context)} I have this AOI context:

- **Where change is** — ${pct(context.changedPct)} of the window flagged, **${context.confidentHa.toFixed(1)} ha** confident change.
- **What it became** — top classes: ${topClassLine(context)}.
- **How sure it is** — **${context.ambiguousHa.toFixed(1)} ha** ambiguous (${context.ambiguousPctOfChanged.toFixed(1)}% of flagged change).

Ask me to summarize the AOI, break down classes/transitions, explain ambiguous pixels, or cover model caveats. This is a local demo response grounded in the active AOI's statistics; connect a MiniMax or DeepSeek endpoint in \`src/lib/chat.ts\` to answer with a live model using the same context.`;
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve) => {
    if (signal?.aborted) {
      resolve();
      return;
    }
    const timer = window.setTimeout(() => {
      signal?.removeEventListener('abort', onAbort);
      resolve();
    }, ms);
    const onAbort = () => {
      window.clearTimeout(timer);
      resolve();
    };
    signal?.addEventListener('abort', onAbort, { once: true });
  });
}

/**
 * Stream a reply. Uses the FastAPI assistant when VITE_CHAT_API_URL is set
 * (SSE deltas), otherwise falls back to the local demo reply generator.
 */
export async function sendMessage(
  messages: ChatMessage[],
  context: AoiContext | null,
  { onToken, signal }: StreamHandlers,
): Promise<void> {
  if (CHAT_API_URL) {
    if (!context) throw new Error('Select an AOI before asking the assistant');
    await streamFromApi(messages, context, { onToken, signal });
    return;
  }

  const lastUser = [...messages].reverse().find((message) => message.role === 'user');
  const reply = buildDemoReply(lastUser?.content ?? '', context);
  const chunks = reply.match(/\S+\s*/g) ?? [reply];

  for (const chunk of chunks) {
    if (signal?.aborted) return;
    onToken(chunk);
    await sleep(12 + Math.random() * 16, signal);
  }
}
