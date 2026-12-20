import { useEffect, useState } from 'react';
import { ChatPanel } from './components/ChatPanel';
import { MaskControl } from './components/MaskControl';
import { ScLegend } from './components/ScLegend';
import { SatamraiStage } from './components/SatamraiStage';
import { SparkleIcon } from './components/Icons';
import { DATA_BASE, type ImageryMeta } from './lib/imagery';

export default function App() {
  const [panelOpen, setPanelOpen] = useState(true);
  const [meta, setMeta] = useState<ImageryMeta | null>(null);
  const [maskEnabled, setMaskEnabled] = useState(true);

  useEffect(() => {
    let cancelled = false;
    fetch(`${DATA_BASE}meta.json`)
      .then((res) => {
        if (!res.ok) throw new Error('Unable to load imagery metadata');
        return res.json() as Promise<ImageryMeta>;
      })
      .then((data) => {
        if (!cancelled) setMeta(data);
      })
      .catch(() => {
        // Stage/legend show their own loading fallbacks; keep the shell quiet.
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return (
    <div className={`page${panelOpen ? ' ai-open' : ' panel-closed'}`}>
      <header className="top-island">
        <div className="island-primary">
          <div className="brand">
            <span className="brand-mark">SC</span>
            <h1 className="brand-name">Semantic change detection</h1>
          </div>
          <span className="top-divider" aria-hidden="true" />
          <MaskControl
            enabled={maskEnabled}
            onToggle={() => setMaskEnabled((prev) => !prev)}
          />
          <nav className="island-links" aria-label="Project links">
            <a
              className="header-link island-link"
              href="https://github.com/Riishi-01/semantic-change-detection"
              target="_blank"
              rel="noreferrer noopener"
            >
              <span>GitHub</span>
              <span aria-hidden="true">↗</span>
            </a>
            <a className="header-link island-link" href="./architecture.html">
              <span>Project Architecture</span>
              <span aria-hidden="true">↗</span>
            </a>
          </nav>
        </div>
        <div className="island-divider" aria-hidden="true" />
        <ScLegend meta={meta} />
      </header>

      <div className="workspace">
        <main className="stage">
          <SatamraiStage meta={meta} maskEnabled={maskEnabled} />
        </main>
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
