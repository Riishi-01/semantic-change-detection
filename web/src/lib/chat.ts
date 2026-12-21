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

export interface RevealOptions extends StreamHandlers {
  initialDelayMs?: number;
  durationMs?: number;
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
  return `**${context.name}** · ${context.centerLabel} · ${context.dates.before} → ${context.dates.after}`;
}

function buildDemoReply(prompt: string, context: AoiContext | null): string {
  const p = prompt.toLowerCase();

  if (!context) {
    return `I can't see that in this AOI. Pick a place from the stage to ask about its changes.`;
  }

  if (p.includes('ambiguous') || p.includes('confidence') || p.includes('uncertain')) {
    return `${aoiHeader(context)}

- **Low confidence** — ${context.ambiguousPixels.toLocaleString()} pixels (${context.ambiguousHa.toFixed(1)} ha), about ${context.ambiguousPctOfChanged.toFixed(1)}% of flagged change, are too uncertain to classify.
- **Confident change** — ${context.confidentHa.toFixed(1)} ha (${pct(context.confidentPct)} of the valid window) has a class.
- **Reading it** — change is flagged, but the new class is uncertain; review these pixels manually.`;
  }

  if (p.includes('class') || p.includes('area') || p.includes('transition') || p.includes('grew') || p.includes('fell')) {
    return `${aoiHeader(context)}

- **Net class change** — ${netClassLine(context)}.
- **Top changed classes** — ${topClassLine(context)}.
- **Main transitions** — ${topTransitionLine(context)}.`;
  }

  if (
    p.includes('project') ||
    p.includes('model') ||
    p.includes('architecture') ||
    p.includes('how')
  ) {
    return `Semantic change detection, end to end:

- **What it does** — compares two Sentinel-2 dates (T1 earlier, T2 later) per 10 m pixel: flags which pixels changed and labels what changed into what (predicted before → after class, e.g. bare soil → built-up); pixels below the confidence cutoff are ambiguous.
- **Change detection (Siamese U-Net)** — shared encoder on T1 and T2 (9.81 M params); 9-model ensemble + 8× TTA at τ1 = 0.30 flags changed pixels.
- **Segmentation (Semantic U-Net)** — labels 11 WorldCover classes (7.85 M params) on T1 and T2 for before → after changes; cmin = 0.5. Deterministic rules compose the final map. U-Nets keep inference light and tiling handles size.
- **Training** — OSCD (24 cities) for change detection; WorldCover 2020 + Sentinel-2 (3,020 patches) for segmentation; DW300 external only; 200 / 150 epochs, 3 seeds.
- **Evaluation** — Stage 1 OSCD test F1 0.5936 / IoU 0.4221 / AP 0.6359; Stage 2 held-out mIoU 0.524 (support 0.788, pixel acc 0.916); external DW300 mIoU 0.2676 shows domain shift. Predictions, not ground truth.`;
  }

  if (p.includes('accuracy') || p.includes('eval') || p.includes('caveat') || p.includes('trust')) {
    const domainNote =
      context.group === 'out_of_domain'
        ? ' This area is outside the training region, so estimates are less certain.'
        : context.group === 'in_domain'
          ? ' This tile is near the training region; estimates remain model-based.'
          : '';
    return `${aoiHeader(context)}

- **Estimates, not ground truth** — change and class totals are model predictions.
- **Review** — about ${context.ambiguousHa.toFixed(1)} ha (${context.ambiguousPctOfChanged.toFixed(1)}% of flagged change) is uncertain.${domainNote}${context.note ? ` ${context.note}` : ''}`;
  }

  if (p.includes('summar')) {
    return `${aoiHeader(context)}

- **Flagged change** — ${pct(context.changedPct)} of the window; ${context.confidentHa.toFixed(1)} ha confident (${pct(context.confidentPct)}), plus ${context.ambiguousHa.toFixed(1)} ha uncertain.
- **Biggest net shifts** — ${netClassLine(context)}.
- **Main transitions** — ${topTransitionLine(context)}.
- Model-based predictions, not ground truth.`;
  }

  return `${aoiHeader(context)}

- **Change** — ${pct(context.changedPct)} flagged; ${context.confidentHa.toFixed(1)} ha confident change.
- **Main class shifts** — ${topClassLine(context)}.
- **Uncertainty** — ${context.ambiguousHa.toFixed(1)} ha (${context.ambiguousPctOfChanged.toFixed(1)}% of flagged change).

Ask about class changes, transitions, or the project.`;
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
 * Reveal a cached/generated AOI summary with a short AI-like typing rhythm so
 * every image's summary uses the same streaming UX without extra LLM calls.
 */
export async function revealSummaryText(
  text: string,
  {
    onToken,
    signal,
    initialDelayMs = 350,
    durationMs = 1100,
  }: RevealOptions,
): Promise<void> {
  if (!text) return;
  if (initialDelayMs > 0) {
    await sleep(initialDelayMs, signal);
    if (signal?.aborted) return;
  }
  const chunks = text.match(/\S+\s*/g) ?? [text];
  const chunkDelay = Math.max(
    8,
    Math.min(40, durationMs / Math.max(chunks.length, 1)),
  );
  for (let i = 0; i < chunks.length; i += 1) {
    if (signal?.aborted) return;
    onToken(chunks[i]);
    if (i < chunks.length - 1) {
      await sleep(chunkDelay, signal);
    }
  }
}

/**
 * Stream a reply. Uses the FastAPI assistant when VITE_CHAT_API_URL is set
 * (SSE deltas), otherwise falls back to the built-in reply generator.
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
