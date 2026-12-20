import { displayName, type ImageryMeta } from '../lib/imagery';

interface ScLegendProps {
  meta: ImageryMeta | null;
}

export function ScLegend({ meta }: ScLegendProps) {
  const items = meta?.legend ?? [];

  return (
    <div className="island-legend" role="list" aria-label="SCD legend">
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
  );
}
