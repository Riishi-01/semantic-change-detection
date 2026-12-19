import { useState } from 'react';
import { ChatPanel } from './components/ChatPanel';
import { SparkleIcon } from './components/Icons';

export default function App() {
  const [panelOpen, setPanelOpen] = useState(true);

  return (
    <div className={`page${panelOpen ? '' : ' panel-closed'}`}>
      <div className="backdrop">
        <header className="site-header">
          <div className="brand">
            <span className="brand-mark">SC</span>
            <span className="brand-name">Sentinel-2 change</span>
          </div>
          <span className="preview-pill">Design preview</span>
        </header>

        <main className="hero">
          <p className="eyebrow">
            <span className="eyebrow-line" />
            AI workspace
          </p>
          <h1>
            Ask the imagery.
            <br />
            <span>Read the change.</span>
          </h1>
          <p className="hero-copy">
            A calm, focused assistant for exploring land-cover change — ask about a
            scene, a class, or a confidence score.
          </p>
          <div className="tag-row" aria-label="Pipeline stages">
            <span className="tag peach">Stage 1 · Change</span>
            <span className="tag blue">Stage 2 · 11 classes</span>
            <span className="tag lime">Stage 3 · Composition</span>
          </div>
        </main>

        <footer className="site-footer">
          <span>Local design template</span>
          <span>Panel + composer</span>
        </footer>
      </div>

      <ChatPanel open={panelOpen} onClose={() => setPanelOpen(false)} />

      {!panelOpen ? (
        <button
          type="button"
          className="reopen-pill"
          onClick={() => setPanelOpen(true)}
          aria-label="Open AI assistant"
        >
          <span className="reopen-mark">
            <SparkleIcon width={15} height={15} />
          </span>
          <span>AI Assistant</span>
        </button>
      ) : null}
    </div>
  );
}
