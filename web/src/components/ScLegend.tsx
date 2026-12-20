import { displayName, type ImageryMeta } from '../lib/imagery';
import { ChevronIcon } from './Icons';

interface ScLegendProps {
  meta: ImageryMeta | null;
  open: boolean;
  onToggle: () => void;
}

export function ScLegend({ meta, open, onToggle }: ScLegendProps) {
  const items = meta?.legend ?? [];

  return (
    <aside
      className={`legend-island${open ? '' : ' is-collapsed'}`}
      aria-label="SCD legend"
    >
      {open ? (
        <div className="legend-scroll" role="list">
          {meta ? (
            items.map((item) => (
              <div
                className="legend-item"
                key={item.code}
                role="listitem"
                title={`${item.code} · ${displayName(item.name)}`}
              >
                <span
                  className="legend-chip"
                  style={{ backgroundColor: item.color }}
                  aria-hidden="true"
                />
                <span className="legend-label">{displayName(item.name)}</span>
              </div>
            ))
          ) : (
            <span className="legend-loading">Loading legend…</span>
          )}
        </div>
      ) : (
        <button
          type="button"
          className="legend-collapsed"
          onClick={onToggle}
          aria-expanded={false}
          aria-label="Expand legend"
        >
          <span className="legend-dots" aria-hidden="true">
            {items.map((item) => (
              <span
                className="legend-dot"
                key={item.code}
                style={{ backgroundColor: item.color }}
              />
            ))}
          </span>
          <span className="legend-collapsed-label">Legend</span>
          <ChevronIcon width={14} height={14} />
        </button>
      )}

      <div className="legend-island-right">
        {open ? (
          <button
            type="button"
            className="legend-collapse"
            onClick={onToggle}
            aria-expanded={true}
            aria-label="Collapse legend"
            title="Collapse legend"
          >
            <ChevronIcon width={14} height={14} />
          </button>
        ) : null}
        <a className="header-link legend-arch-link" href="./architecture.html">
          <span>Project Architecture</span>
          <span aria-hidden="true">↗</span>
        </a>
      </div>
    </aside>
  );
}
