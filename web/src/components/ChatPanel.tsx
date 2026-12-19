import { useEffect, useRef, useState } from 'react';
import type { FormEvent, KeyboardEvent } from 'react';
import {
  sendMessage,
  newMessageId,
  type ChatMessage,
} from '../lib/chat';
import { MarkdownLite } from '../lib/MarkdownLite';
import { formatLatLon, type LatLon } from '../lib/geo';
import {
  CheckIcon,
  CloseIcon,
  CopyIcon,
  PlusIcon,
  SendIcon,
  SparkleIcon,
  StopIcon,
} from './Icons';

const SUGGESTIONS = [
  {
    label: 'Summarize what changed in this AOI',
    tone: 'peach',
  },
  {
    label: 'Which land-cover classes gained the most area?',
    tone: 'blue',
  },
  {
    label: 'Explain the ambiguous pixels in the output',
    tone: 'lime',
  },
] as const;

interface ChatPanelProps {
  open: boolean;
  onClose: () => void;
  coordinates: LatLon | null;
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

export function ChatPanel({ open, onClose, coordinates }: ChatPanelProps) {
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState('');
  const [isStreaming, setIsStreaming] = useState(false);
  const [streamingId, setStreamingId] = useState<string | null>(null);
  const [copiedId, setCopiedId] = useState<string | null>(null);

  const abortRef = useRef<AbortController | null>(null);
  const textareaRef = useRef<HTMLTextAreaElement>(null);
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    return () => abortRef.current?.abort();
  }, []);

  useEffect(() => {
    const el = textareaRef.current;
    if (!el) return;
    el.style.height = '0px';
    el.style.height = `${Math.min(el.scrollHeight, 148)}px`;
  }, [input]);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTop = el.scrollHeight;
  }, [messages, isStreaming]);

  useEffect(() => {
    if (!open) return;
    const onKeyDown = (event: globalThis.KeyboardEvent) => {
      if (event.key === 'Escape') onClose();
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
    const history = [...messages, userMessage];

    setMessages([...history, { id: assistantId, role: 'assistant', content: '' }]);
    setInput('');
    setIsStreaming(true);
    setStreamingId(assistantId);

    const controller = new AbortController();
    abortRef.current = controller;

    try {
      await sendMessage(history, {
        signal: controller.signal,
        onToken: (token) => {
          setMessages((prev) =>
            prev.map((message) =>
              message.id === assistantId
                ? { ...message, content: message.content + token }
                : message,
            ),
          );
        },
      });
    } finally {
      if (controller.signal.aborted) {
        setMessages((prev) =>
          prev.map((message) =>
            message.id === assistantId && !message.content
              ? { ...message, content: 'Response stopped.' }
              : message,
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

  function handleNewChat() {
    abortRef.current?.abort();
    setMessages([]);
    setInput('');
    setCopiedId(null);
    setIsStreaming(false);
    setStreamingId(null);
    window.requestAnimationFrame(() => textareaRef.current?.focus());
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
          <p className="chat-status">
            <span className="status-dot" />
            Satamrai, Shamshabad, Hyderabad
          </p>
        </div>
        <div className="header-actions">
          <button
            type="button"
            className="icon-button"
            onClick={handleNewChat}
            title="New chat"
            aria-label="New chat"
          >
            <PlusIcon />
          </button>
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
        {messages.length === 0 ? (
          <div className="empty-state">
            <div className="empty-mark">
              <SparkleIcon width={20} height={20} />
            </div>
            <div className="empty-copy">
              <h3>How can I help you read this change?</h3>
              <p>
                Ask about land-cover transitions, ambiguous pixels, or how the two
                stages fit together.
              </p>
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
          messages.map((message) => {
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
        <p className="composer-note">
          Demo mode — replies are generated locally. Connect a model API for live answers.
        </p>
      </form>

      <div className="coord-footer" aria-label="Cursor latitude and longitude">
        <span className="coord-footer-dot" aria-hidden="true" />
        <span className="coord-footer-value">
          {coordinates ? formatLatLon(coordinates) : '—'}
        </span>
      </div>
    </aside>
  );
}
