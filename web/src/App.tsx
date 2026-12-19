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
            <h1 className="brand-name">Semantic change detection</h1>
          </div>
          <a className="header-link" href="./architecture.html">
            Project Architecture
            <span aria-hidden="true">↗</span>
          </a>
        </header>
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
