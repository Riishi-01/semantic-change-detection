import type { CSSProperties } from 'react';
import { displayName, type ImageryMeta } from '../lib/imagery';
import { ChevronIcon } from './Icons';

interface ScLegendProps {
  meta: ImageryMeta | null;
  open: boolean;
  onToggle: () => void;
  maskEnabled: boolean;
  overlayPct: number;
  onMaskToggle: () => void;
  onOpacityChange: (value: number) => void;
}

export function ScLegend({
  meta,
  open,
  onToggle,
  maskEnabled,
  overlayPct,
  onMaskToggle,
  onOpacityChange,
}: ScLegendProps) {
  if (!open) {
    return (
      <button
        type="button"
        className="legend-rail"
        onClick={onToggle}
        aria-expanded={false}
        aria-label="Open SCD legend"
      >
        <span
          className={`legend-rail-dot${maskEnabled ? ' is-on' : ''}`}
          aria-hidden="true"
        />
        <span>SCD Legend</span>
        <ChevronIcon width={14} height={14} />
      </button>
    );
  }

  const stateItems = meta?.legend.filter((item) => item.kind === 'state') ?? [];
  const classItems = meta?.legend.filter((item) => item.kind === 'class') ?? [];

  return (
    <aside className="legend-panel" aria-label="SCD legend">
      <header className="legend-header">
        <div className="legend-title-wrap">
          <h2 className="legend-title">SCD Legend</h2>
          <p className="legend-subtitle">
            {meta
              ? `${meta.shortName} · ${meta.dates.before.slice(0, 4)} → ${meta.dates.after.slice(0, 4)}`
              : 'Loading…'}
          </p>
        </div>
        <button
          type="button"
          className="legend-collapse"
          onClick={onToggle}
          aria-expanded={true}
          aria-label="Collapse legend"
          title="Collapse legend"
        >
          <ChevronIcon width={15} height={15} />
        </button>
      </header>

      <div className={`mask-control${maskEnabled ? ' is-on' : ''}`}>
        <div className="mask-control-row">
          <span className="mask-control-label">SCD Mask</span>
          <button
            type="button"
            role="switch"
            aria-checked={maskEnabled}
            aria-label="Toggle semantic change detection mask"
            className={`mask-switch${maskEnabled ? ' is-on' : ''}`}
            onClick={onMaskToggle}
          >
            <span className="mask-switch-knob" aria-hidden="true" />
          </button>
        </div>
        <div className="mask-slider-row">
          <input
            type="range"
            className="mask-range"
            min={0}
            max={100}
            step={1}
            value={maskEnabled ? overlayPct : 0}
            disabled={!maskEnabled}
            onChange={(event) => onOpacityChange(Number(event.target.value))}
            aria-label="SCD mask opacity"
            style={{ '--pct': `${maskEnabled ? overlayPct : 0}%` } as CSSProperties}
          />
          <span className="mask-value">{maskEnabled ? `${overlayPct}%` : 'Off'}</span>
        </div>
      </div>

      <div className="legend-scroll">
        {meta ? (
          <>
            <section className="legend-group">
              <h3 className="legend-group-title">State</h3>
              {stateItems.map((item) => (
                <div className="legend-row" key={item.code}>
                  <span
                    className="legend-swatch"
                    style={{ backgroundColor: item.color }}
                    aria-hidden="true"
                  />
                  <span className="legend-code">{item.code}</span>
                  <span className="legend-name">{displayName(item.name)}</span>
                </div>
              ))}
            </section>
            <section className="legend-group">
              <h3 className="legend-group-title">Changed → class</h3>
              {classItems.map((item) => (
                <div className="legend-row" key={item.code}>
                  <span
                    className="legend-swatch"
                    style={{ backgroundColor: item.color }}
                    aria-hidden="true"
                  />
                  <span className="legend-code">{item.code}</span>
                  <span className="legend-name">{displayName(item.name)}</span>
                </div>
              ))}
            </section>
          </>
        ) : (
          <p className="legend-loading">Loading legend…</p>
        )}
      </div>

      <footer className="legend-footer">
        <a className="header-link legend-arch-link" href="./architecture.html">
          <span>Project Architecture</span>
          <span aria-hidden="true">↗</span>
        </a>
      </footer>
    </aside>
  );
}
