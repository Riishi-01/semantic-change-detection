export type ChatRole = 'user' | 'assistant';

export interface ChatMessage {
  id: string;
  role: ChatRole;
  content: string;
}

export interface StreamHandlers {
  onToken: (token: string) => void;
  signal?: AbortSignal;
}

export function newMessageId(): string {
  if (typeof crypto !== 'undefined' && 'randomUUID' in crypto) {
    return crypto.randomUUID();
  }
  return `${Date.now()}-${Math.random().toString(36).slice(2, 9)}`;
}

function buildDemoReply(prompt: string): string {
  const p = prompt.toLowerCase();

  if (p.includes('ambiguous') || p.includes('confidence')) {
    return `Ambiguous pixels are where the two stages disagree in confidence.

- **Stage 1** thinks something changed above \`tau1\`.
- **Stage 2** is not confident enough about the new land-cover class, so the pixel is labelled \`12\` instead of a class.
- Raise or lower \`cmin\` to trade coverage for certainty, then review the ambiguous pixels manually.

Adjusting the confidence cutoff changes the number of ambiguous pixels.`;
  }

  if (p.includes('class') || p.includes('area') || p.includes('transition')) {
    return `A useful way to read the class changes:

- **Composition** — start with the classes that account for the largest share of changed area.
- **Transitions** — compare predicted \`from → to\` pairs to separate real land-cover change from same-class change.
- **Rare classes** — shrubland, snow, mangroves and moss are sparse or absent in the training AOI, so treat them cautiously.

Connect an AOI to the panel to see its top classes and transitions.`;
  }

  if (p.includes('model') || p.includes('architecture') || p.includes('how')) {
    return `The pipeline has three stages:

- **Stage 1 — Siamese U-Net:** compares the earlier and later image and predicts a per-pixel change mask.
- **Stage 2 — Semantic U-Net:** labels the later image with 11 WorldCover classes.
- **Stage 3 — Composition:** combines both outputs into one \`uint8\` state raster using fixed rules.

Both models are frozen before composition, so the semantic stage never sees the change mask.`;
  }

  if (p.includes('accuracy') || p.includes('eval') || p.includes('caveat') || p.includes('trust')) {
    return `Keep three caveats in mind when reading outputs:

- **Predictions, not ground truth.** Change masks and \`from → to\` transitions come from the models.
- **Domain matters.** External evaluation shows weaker performance on classes or regions unlike the training AOI.
- **Confidence helps.** Use the ambiguous code and confidence maps to decide what needs human review.

Always verify important findings against the source imagery.`;
  }

  if (p.includes('summar')) {
    return `A concise AOI brief usually has three parts:

- **Scale** — percent changed and confident changed area in hectares.
- **Composition** — which land-cover classes account for most of the change.
- **Caveats** — ambiguous pixels and whether external ground truth exists.

This is a local demo response — wire a model API in \`src/lib/chat.ts\` to generate a summary from live AOI data.`;
  }

  return `Here is how I would approach that in this workspace:

- **Where change is** — Stage 1 produces a change probability and thresholded mask.
- **What it became** — Stage 2 assigns one of 11 land-cover classes to the later image.
- **How sure it is** — pixels below the confidence cutoff become \`ambiguous\` instead of a class.

This is a local demo response. Connect a MiniMax or DeepSeek endpoint in \`src/lib/chat.ts\` to answer with real AOI context.`;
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
 * Demo streaming service. The signature mirrors what a real API-backed
 * implementation would need: history in, incremental tokens out, abortable.
 */
export async function sendMessage(
  messages: ChatMessage[],
  { onToken, signal }: StreamHandlers,
): Promise<void> {
  const lastUser = [...messages].reverse().find((message) => message.role === 'user');
  const reply = buildDemoReply(lastUser?.content ?? '');
  const chunks = reply.match(/\s+|[^\s]+/g) ?? [reply];

  for (const chunk of chunks) {
    if (signal?.aborted) return;
    onToken(chunk);
    await sleep(16 + Math.random() * 24, signal);
  }
}
