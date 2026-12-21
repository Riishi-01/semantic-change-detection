export interface PacingProfile {
  /** Time typing dots stay visible before the first token. */
  initialDelayMs: number;
  /** Delay between emitted word-sized chunks. */
  wordDelayMs: number;
  /** Extra pause after sentence/clause punctuation. */
  punctuationPauseMs: number;
}

export const MEDIUM_PACING: PacingProfile = {
  initialDelayMs: 500,
  wordDelayMs: 40,
  punctuationPauseMs: 85,
};

export interface PacedStreamOptions {
  onToken: (token: string) => void;
  signal?: AbortSignal;
  profile?: PacingProfile;
}

function wait(ms: number, signal?: AbortSignal): Promise<void> {
  if (ms <= 0 || signal?.aborted) return Promise.resolve();
  return new Promise((resolve) => {
    const timer = window.setTimeout(finish, ms);
    function finish() {
      window.clearTimeout(timer);
      signal?.removeEventListener('abort', finish);
      resolve();
    }
    signal?.addEventListener('abort', finish, { once: true });
  });
}

function splitTokens(text: string): string[] {
  return text.match(/\S+\s*|\s+/g) ?? [];
}

function delayAfter(token: string, profile: PacingProfile): number {
  let delay = profile.wordDelayMs;
  if (/[.!?…]\s*$/.test(token)) delay += profile.punctuationPauseMs;
  else if (/[,;:]\s*$/.test(token)) delay += Math.round(profile.punctuationPauseMs * 0.6);
  if (token.includes('\n')) delay += Math.round(profile.punctuationPauseMs * 0.4);
  return delay;
}

/**
 * Queue streamed text (SSE deltas or a cached reply) and release it at a
 * steady medium pace. Emits word-sized chunks so markup stays readable.
 */
export class PacedTextStream {
  private readonly profile: PacingProfile;
  private readonly signal?: AbortSignal;
  private readonly onToken: (token: string) => void;
  private readonly startedAt = Date.now();
  private readonly donePromise: Promise<void>;

  private queue: string[] = [];
  private buffer = '';
  private finished = false;
  private aborted = false;
  private wake: (() => void) | null = null;

  constructor({ onToken, signal, profile = MEDIUM_PACING }: PacedStreamOptions) {
    this.onToken = onToken;
    this.signal = signal;
    this.profile = profile;
    this.donePromise = this.pump();
  }

  push(text: string): void {
    if (this.aborted || this.finished || !text) return;
    this.buffer += text;
    this.enqueueReady(false);
    this.notify();
  }

  finish(): void {
    if (this.aborted || this.finished) return;
    this.enqueueReady(true);
    this.finished = true;
    this.notify();
  }

  abort(): void {
    if (this.aborted) return;
    this.aborted = true;
    this.queue = [];
    this.buffer = '';
    this.finished = true;
    this.notify();
  }

  async done(): Promise<void> {
    await this.donePromise;
  }

  private enqueueReady(final: boolean): void {
    if (!this.buffer) return;
    let cut = this.buffer.length;
    if (!final) {
      const boundary = Math.max(
        this.buffer.lastIndexOf(' '),
        this.buffer.lastIndexOf('\n'),
      );
      if (boundary < 0) {
        // Hold partial words until more text arrives, unless a provider sends
        // one very long unbroken token.
        if (this.buffer.length < 36) return;
      } else {
        cut = boundary + 1;
      }
    }
    const ready = this.buffer.slice(0, cut);
    this.buffer = this.buffer.slice(cut);
    for (const token of splitTokens(ready)) {
      this.queue.push(token);
    }
  }

  private notify(): void {
    const fn = this.wake;
    this.wake = null;
    fn?.();
  }

  private waitForWork(): Promise<void> {
    if (this.aborted || this.finished || this.signal?.aborted) {
      return Promise.resolve();
    }
    return new Promise((resolve) => {
      const done = () => {
        this.wake = null;
        this.signal?.removeEventListener('abort', done);
        resolve();
      };
      this.wake = done;
      this.signal?.addEventListener('abort', done, { once: true });
      if (this.signal?.aborted) done();
    });
  }

  private async pump(): Promise<void> {
    const elapsed = Date.now() - this.startedAt;
    const remaining = this.profile.initialDelayMs - elapsed;
    if (remaining > 0) await wait(remaining, this.signal);

    for (;;) {
      if (this.aborted || this.signal?.aborted) {
        this.abort();
        return;
      }
      if (this.queue.length === 0) {
        if (this.finished) return;
        await this.waitForWork();
        continue;
      }
      const token = this.queue.shift() as string;
      this.onToken(token);
      await wait(delayAfter(token, this.profile), this.signal);
    }
  }
}

export async function revealPacedText(
  text: string,
  options: PacedStreamOptions,
): Promise<void> {
  if (!text) return;
  const stream = new PacedTextStream(options);
  stream.push(text);
  stream.finish();
  await stream.done();
}
