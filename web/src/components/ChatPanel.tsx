import { useEffect, useRef, useState } from 'react';
import type { FormEvent, KeyboardEvent } from 'react';
import { buildAoiContext } from '../lib/aoi';
import {
  CHAT_API_URL,
  fetchAoiSummary,
  revealSummaryText,
  sendMessage,
  newMessageId,
  type ChatMessage,
  type ContextNotice,
} from '../lib/chat';
import type { AoiMeta } from '../lib/imagery';
import { MarkdownLite } from '../lib/MarkdownLite';
import {
  CheckIcon,
  CloseIcon,
  CopyIcon,
  SendIcon,
  SparkleIcon,
  StopIcon,
} from './Icons';

const SUGGESTIONS = [
  {
    label: 'Summarize the changes',
    tone: 'peach',
  },
  {
    label: 'Biggest class changes',
    tone: 'blue',
  },
  {
    label: 'Explain the project',
    tone: 'lime',
  },
] as const;

type ChatItem = ChatMessage | ContextNotice;

function isMessage(item: ChatItem): item is ChatMessage {
  return !('kind' in item);
}

function isSummaryPrompt(text: string): boolean {
  const normalized = text.trim().toLowerCase().replace(/[?.!]+$/, '');
  return (
    normalized === 'summarize the changes' ||
    normalized === 'summarize what changed in this aoi' ||
    normalized === 'summarize'
  );
}

function currentAoiMessages(items: ChatItem[]): ChatMessage[] {
  let start = 0;
  for (let index = items.length - 1; index >= 0; index -= 1) {
    if (!isMessage(items[index])) {
      start = index + 1;
      break;
    }
  }
  return items.slice(start).filter(isMessage);
}

interface ChatPanelProps {
  open: boolean;
  onClose: () => void;
  aoi: AoiMeta | null;
}

function TypingDots() {
  return (
    <span className="typing-dots" aria-label="Assistant is typing">
      <span />
      <span />
      <span />
    </span>
  );
}

export function ChatPanel({ open, onClose, aoi }: ChatPanelProps) {
  const [items, setItems] = useState<ChatItem[]>([]);
  const [input, setInput] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingId, setStreamingId] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);
  const prevAoiIdRef = useRef<string | null>(null);
  const summaryCacheRef = useRef<Map<string, string>>(new Map());
  const aoiId = aoi?.id ?? null;
  const aoiName = aoi?.name ?? '';

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  useEffect(() => {
    // Switching AOI changes the assistant's internal context: stop any reply
    // still streaming under the old place and mark the switch in the thread.
    const previous = prevAoiIdRef.current;
    prevAoiIdRef.current = aoiId;
    if (!aoiId || previous === null || previous === aoiId) return;
    abortRef.current?.abort();
    setItems((prev) => {
      if (!prev.some(isMessage)) return prev;
      return [
        ...prev,
        { id: newMessageId(), kind: 'context', label: aoiName },
      ];
    });
  }, [aoiId, aoiName]);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = '0px';
    el.style.height = `${Math.min(el.scrollHeight, 148)}px`;
  }, [input]);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    if (items.length === 0) {
      el.scrollTop = 0;
      return;
    }
    el.scrollTop = el.scrollHeight;
  }, [items, isStreaming]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.key !== 'Escape') return;
      // The AOI picker handles Escape itself; don't also collapse the panel.
      if (document.querySelector('.aoi-picker')) return;
      onClose();
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [open, onClose]);

  async function submitPrompt(raw: string) {
    const text = raw.trim();
    if (!text || isStreaming) return;

    const userMessage: ChatMessage = {
      id: newMessageId(),
      role: 'user',
      content: text,
    };
    const assistantId = newMessageId();
    const context = buildAoiContext(aoi);

    // In API mode the AOI summary is fetched once (server caches it too), then
    // replayed from memory for the rest of the session. Every summary (fresh or
    // cached, for any AOI) uses the same short AI-style reveal animation.
    if (CHAT_API_URL && aoi && isSummaryPrompt(text)) {
      const cached = summaryCacheRef.current.get(aoi.id);
      setInput('');
      setItems((prev) => [
        ...prev,
        userMessage,
        { id: assistantId, role: 'assistant', content: '' },
      ]);
      setIsStreaming(true);
      setStreamingId(assistantId);
      const controller = new AbortController();
      abortRef.current = controller;

      const appendToken = (token: string) => {
        setItems((prev) =>
          prev.map((item) =>
            isMessage(item) && item.id === assistantId
              ? { ...item, content: item.content + token }
              : item,
          ),
        );
      };

      try {
        let summaryText = cached;
        if (!summaryText) {
          const result = await fetchAoiSummary(aoi.id, controller.signal);
          summaryCacheRef.current.set(aoi.id, result.summary);
          summaryText = result.summary;
        }
        await revealSummaryText(summaryText, {
          onToken: appendToken,
          signal: controller.signal,
          initialDelayMs: cached ? 350 : 180,
          durationMs: cached ? 1100 : 850,
        });
      } catch (err) {
        if (!controller.signal.aborted) {
          const message =
            err instanceof Error ? err.message : 'Unable to load the AOI summary';
          setItems((prev) =>
            prev.map((item) =>
              isMessage(item) && item.id === assistantId && !item.content
                ? { ...item, content: message }
                : item,
            ),
          );
        }
      } finally {
        if (controller.signal.aborted) {
          setItems((prev) =>
            prev.map((item) =>
              isMessage(item) && item.id === assistantId && !item.content
                ? { ...item, content: 'Response stopped.' }
                : item,
            ),
          );
        }
        if (abortRef.current === controller) abortRef.current = null;
        setIsStreaming(false);
        setStreamingId(null);
        window.requestAnimationFrame(() => textareaRef.current?.focus());
      }
      return;
    }

    const history = [...currentAoiMessages(items), userMessage];

    setItems((prev) => [
      ...prev,
      userMessage,
      { id: assistantId, role: 'assistant', content: '' },
    ]);
    setInput('');
    setIsStreaming(true);
    setStreamingId(assistantId);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await sendMessage(history, context, {
        signal: controller.signal,
        onToken: (token) => {
          setItems((prev) =>
            prev.map((item) =>
              isMessage(item) && item.id === assistantId
                ? { ...item, content: item.content + token }
                : item,
            ),
          );
        },
      });
    } catch (err) {
      if (!controller.signal.aborted) {
        const message =
          err instanceof Error ? err.message : 'Assistant request failed';
        setItems((prev) =>
          prev.map((item) =>
            isMessage(item) && item.id === assistantId
              ? {
                  ...item,
                  content: item.content ? `${item.content}\n\n_${message}_` : message,
                }
              : item,
          ),
        );
      }
    } finally {
      if (controller.signal.aborted) {
        setItems((prev) =>
          prev.map((item) =>
            isMessage(item) && item.id === assistantId && !item.content
              ? { ...item, content: 'Response stopped.' }
              : item,
          ),
        );
      }
      if (abortRef.current === controller) abortRef.current = null;
      setIsStreaming(false);
      setStreamingId(null);
      window.requestAnimationFrame(() => textareaRef.current?.focus());
    }
  }

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    void submitPrompt(input);
  }

  function handleKeyDown(event: KeyboardEvent<HTMLTextAreaElement>) {
    if (event.key === 'Enter' && !event.shiftKey && !event.nativeEvent.isComposing) {
      event.preventDefault();
      void submitPrompt(input);
    }
  }

  function stopStreaming() {
    abortRef.current?.abort();
  }

  async function copyMessage(id: string, content: string) {
    try {
      await navigator.clipboard.writeText(content);
      setCopiedId(id);
      window.setTimeout(() => {
        setCopiedId((current) => (current === id ? null : current));
      }, 1600);
    } catch {
      // Clipboard access may be blocked in some browsers; fail quietly.
    }
  }

  return (
    <aside
      className={`chat-panel${open ? '' : ' is-closed'}`}
      aria-label="AI assistant"
      aria-hidden={!open}
    >
      <header className="chat-header">
        <div className="ai-mark">
          <SparkleIcon width={18} height={18} />
        </div>
        <div className="chat-heading">
          <h2 className="chat-title">AI Assistant</h2>
          <p className="chat-status" title={aoi?.name}>
            <span className="chat-aoi-chip">
              <span className="status-dot" />
              <span className="chat-aoi-name">{aoi ? aoi.name : 'Loading AOI…'}</span>
            </span>
          </p>
        </div>
        <div className="header-actions">
          <button
            type="button"
            className="icon-button"
            onClick={onClose}
            title="Close panel"
            aria-label="Close panel"
          >
            <CloseIcon />
          </button>
        </div>
      </header>

      <div
        className="messages"
        ref={scrollRef}
        role="log"
        aria-live="polite"
        aria-relevant="additions text"
      >
        {items.length === 0 ? (
          <div className="empty-state">
            <div className="empty-mark">
              <SparkleIcon width={20} height={20} />
            </div>
            <div className="empty-copy">
              <h3>
                Hi — I&apos;m the change analyst for {aoi ? aoi.shortName : 'this AOI'}.
              </h3>
              <p>Ask about class changes, transitions, or the project.</p>
            </div>
            <div className="suggestions" aria-label="Suggested prompts">
              {SUGGESTIONS.map((suggestion) => (
                <button
                  key={suggestion.label}
                  type="button"
                  className={`suggestion ${suggestion.tone}`}
                  onClick={() => void submitPrompt(suggestion.label)}
                >
                  {suggestion.label}
                </button>
              ))}
            </div>
          </div>
        ) : (
          items.map((item) => {
            if (!isMessage(item)) {
              return (
                <div key={item.id} className="context-divider" role="separator">
                  <span>
                    Context switched to <strong>{item.label}</strong>
                  </span>
                </div>
              );
            }
            const message = item;
            const active = isStreaming && message.id === streamingId;
            if (message.role === 'user') {
              return (
                <article key={message.id} className="message user">
                  <div className="user-bubble">{message.content}</div>
                </article>
              );
            }
            return (
              <article key={message.id} className="message assistant">
                <div className="assistant-row">
                  <div className="assistant-avatar">
                    <SparkleIcon width={13} height={13} />
                  </div>
                  <div className="assistant-body">
                    {message.content ? <MarkdownLite content={message.content} /> : null}
                    {active && !message.content ? <TypingDots /> : null}
                    {active && message.content ? (
                      <span className="stream-caret" aria-hidden="true" />
                    ) : null}
                  </div>
                </div>
                {message.content && !active ? (
                  <div className="message-actions">
                    <button
                      type="button"
                      className={`copy-button${copiedId === message.id ? ' copied' : ''}`}
                      onClick={() => void copyMessage(message.id, message.content)}
                      aria-label="Copy response"
                    >
                      {copiedId === message.id ? (
                        <>
                          <CheckIcon width={13} height={13} />
                          Copied
                        </>
                      ) : (
                        <>
                          <CopyIcon width={13} height={13} />
                          Copy
                        </>
                      )}
                    </button>
                  </div>
                ) : null}
              </article>
            );
          })
        )}
      </div>

      <form className="composer-wrap" onSubmit={handleSubmit}>
        <div className="composer">
          <textarea
            ref={textareaRef}
            value={input}
            onChange={(event) => setInput(event.target.value)}
            onKeyDown={handleKeyDown}
            rows={1}
            maxLength={1200}
            placeholder="Ask about the imagery or its change…"
            aria-label="Message the AI assistant"
          />
          <div className="composer-row">
            <span className="composer-hint">
              <kbd>Enter</kbd> to send · <kbd>Shift</kbd> + <kbd>Enter</kbd> for a new line
            </span>
            {isStreaming ? (
              <button
                type="button"
                className="send-button stop"
                onClick={stopStreaming}
                aria-label="Stop response"
                title="Stop generating"
              >
                <StopIcon />
              </button>
            ) : (
              <button
                type="submit"
                className="send-button"
                disabled={!input.trim()}
                aria-label="Send message"
                title="Send"
              >
                <SendIcon />
              </button>
            )}
          </div>
        </div>
        <p className="composer-note">Ask the AI a question about the map.</p>
      </form>
    </aside>
  );
}
