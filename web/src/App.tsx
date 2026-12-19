import { useEffect, useState } from 'react';
import { ChatPanel } from './components/ChatPanel';
import { ScLegend } from './components/ScLegend';
import { SatamraiStage } from './components/SatamraiStage';
import { SparkleIcon } from './components/Icons';
import { DATA_BASE, type ImageryMeta } from './lib/imagery';

const DESKTOP_BREAKPOINT = 1280;
const LEGEND_STORAGE_KEY = 'scd-legend-open';

export default function App() {
  const [panelOpen, setPanelOpen] = useState(true);
  const [legendOpen, setLegendOpen] = useState<boolean>(() => {
    const saved = window.localStorage.getItem(LEGEND_STORAGE_KEY);
    if (window.innerWidth < DESKTOP_BREAKPOINT) return false;
    return saved === null ? true : saved === '1';
  });
  const [meta, setMeta] = useState<ImageryMeta | null>(null);
  const [maskEnabled, setMaskEnabled] = useState(true);
  const [overlayPct, setOverlayPct] = useState(65);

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

  useEffect(() => {
    const media = window.matchMedia(`(max-width: ${DESKTOP_BREAKPOINT - 1}px)`);
    const onChange = () => {
      if (media.matches && panelOpen) setLegendOpen(false);
    };
    media.addEventListener('change', onChange);
    return () => media.removeEventListener('change', onChange);
  }, [panelOpen]);

  function toggleLegend() {
    setLegendOpen((prev) => {
      const next = !prev;
      window.localStorage.setItem(LEGEND_STORAGE_KEY, next ? '1' : '0');
      return next;
    });
  }

  function openAssistant() {
    if (window.innerWidth < DESKTOP_BREAKPOINT) setLegendOpen(false);
    setPanelOpen(true);
  }

  return (
    <div
      className={`page${panelOpen ? ' ai-open' : ' panel-closed'}${
        legendOpen ? ' legend-open' : ''
      }`}
    >
      <div className="workspace">
        <header className="site-header">
          <div className="brand">
            <span className="brand-mark">SC</span>
            <h1 className="brand-name">Semantic change detection</h1>
          </div>
        </header>

        <main className="stage">
          <SatamraiStage
            meta={meta}
            maskEnabled={maskEnabled}
            overlayPct={overlayPct}
          />
        </main>
      </div>

      <ScLegend
        meta={meta}
        open={legendOpen}
        onToggle={toggleLegend}
        maskEnabled={maskEnabled}
        overlayPct={overlayPct}
        onMaskToggle={() => setMaskEnabled((prev) => !prev)}
        onOpacityChange={setOverlayPct}
      />

      <ChatPanel open={panelOpen} onClose={() => setPanelOpen(false)} />

      {!panelOpen ? (
        <button
          type="button"
          className="reopen-pill"
          onClick={openAssistant}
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
