import { useCallback, useEffect, useMemo, useState } from 'react';
import { ChatPanel } from './components/ChatPanel';
import { MaskControl } from './components/MaskControl';
import { ScLegend } from './components/ScLegend';
import { ImageryStage } from './components/ImageryStage';
import { SparkleIcon } from './components/Icons';
import { INDEX_URL, type AoiIndex } from './lib/imagery';

export default function App() {
  const [panelOpen, setPanelOpen] = useState(true);
  const [index, setIndex] = useState<AoiIndex | null>(null);
  const [loadError, setLoadError] = useState<string | null>(null);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [maskEnabled, setMaskEnabled] = useState(true);

  useEffect(() => {
    let cancelled = false;
    fetch(INDEX_URL)
      .then((res) => {
        if (!res.ok) throw new Error('Unable to load AOI manifest');
        return res.json() as Promise<AoiIndex>;
      })
      .then((data) => {
        if (cancelled) return;
        setIndex(data);
        const preferred = data.aois.find((aoi) => aoi.id === data.defaultAoi);
        setActiveId((preferred ?? data.aois[0])?.id ?? null);
      })
      .catch((err) => {
        if (!cancelled) {
          setLoadError(err instanceof Error ? err.message : 'Unable to load AOI manifest');
        }
      });
    return () => {
      cancelled = true;
    };
  }, []);

  const aois = useMemo(() => index?.aois ?? [], [index]);
  const activeIndex = useMemo(() => {
    const found = aois.findIndex((aoi) => aoi.id === activeId);
    return found >= 0 ? found : 0;
  }, [aois, activeId]);
  const activeAoi = aois[activeIndex] ?? null;

  const navigate = useCallback(
    (delta: number) => {
      setActiveId((current) => {
        if (aois.length === 0) return current;
        const currentIndex = Math.max(
          0,
          aois.findIndex((aoi) => aoi.id === current),
        );
        const nextIndex = Math.min(aois.length - 1, Math.max(0, currentIndex + delta));
        return aois[nextIndex]?.id ?? current;
      });
    },
    [aois],
  );

  const selectAoi = useCallback((id: string) => {
    setActiveId(id);
  }, []);

  return (
    <div className={`page${panelOpen ? ' ai-open' : ' panel-closed'}`}>
      <header className="top-island">
        <div className="island-primary">
          <div className="brand">
            <span className="brand-mark">SC</span>
            <h1 className="brand-name">Semantic change detection</h1>
          </div>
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
        <ScLegend legend={index?.legend ?? null} />
      </header>

      <div className="workspace">
        <main className="stage">
          <ImageryStage
            aois={aois}
            activeIndex={activeIndex}
            legend={index?.legend ?? []}
            maskEnabled={maskEnabled}
            loading={!index && !loadError}
            loadError={loadError}
            onNavigate={navigate}
            onSelect={selectAoi}
          />
        </main>
      </div>

      <ChatPanel
        open={panelOpen}
        onClose={() => setPanelOpen(false)}
        aoi={activeAoi}
      />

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
