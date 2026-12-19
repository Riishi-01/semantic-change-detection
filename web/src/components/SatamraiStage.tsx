import { useEffect, useMemo, useRef, useState } from 'react';
import type { CSSProperties, PointerEvent as ReactPointerEvent } from 'react';
import { utmToLatLon, type LatLon } from '../lib/geo';
import { DATA_BASE, displayName, type ImageryMeta } from '../lib/imagery';

type PanelKey = 'before' | 'after';

interface Buffers {
  state: Uint8Array;
  from: Uint8Array;
  to: Uint8Array;
}

interface TooltipState {
  x: number;
  y: number;
  code: number;
  fromCode: number;
  toCode: number;
}

interface SatamraiStageProps {
  meta: ImageryMeta | null;
  onCoordsChange: (coords: LatLon | null) => void;
}

interface PendingPointer {
  panel: PanelKey;
  clientX: number;
  clientY: number;
  rect: DOMRect;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

export function SatamraiStage({ meta, onCoordsChange }: SatamraiStageProps) {
  const [buffers, setBuffers] = useState<Buffers | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [overlayPct, setOverlayPct] = useState(65);
  const [tooltip, setTooltip] = useState<TooltipState | null>(null);

  const rafRef = useRef<number | null>(null);
  const pendingRef = useRef<PendingPointer | null>(null);
  const stateRef = useRef({ meta, buffers, overlayPct });
  stateRef.current = { meta, buffers, overlayPct };

  useEffect(() => {
    let cancelled = false;
    async function load() {
      try {
        const [stateRes, fromRes, toRes] = await Promise.all([
          fetch(`${DATA_BASE}state.bin`),
          fetch(`${DATA_BASE}from.bin`),
          fetch(`${DATA_BASE}to.bin`),
        ]);
        if (!stateRes.ok || !fromRes.ok || !toRes.ok) {
          throw new Error('Unable to load change-mask data');
        }
        const [stateBuf, fromBuf, toBuf] = await Promise.all([
          stateRes.arrayBuffer(),
          fromRes.arrayBuffer(),
          toRes.arrayBuffer(),
        ]);
        if (cancelled) return;
        setBuffers({
          state: new Uint8Array(stateBuf),
          from: new Uint8Array(fromBuf),
          to: new Uint8Array(toBuf),
        });
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : 'Unable to load change-mask data');
        }
      }
    }
    void load();
    return () => {
      cancelled = true;
    };
  }, []);

  useEffect(() => {
    return () => {
      if (rafRef.current !== null) window.cancelAnimationFrame(rafRef.current);
    };
  }, []);

  const legendByCode = useMemo(() => {
    const map = new Map<number, ImageryMeta['legend'][number]>();
    meta?.legend.forEach((item) => map.set(item.code, item));
    return map;
  }, [meta]);

  function handlePointerMove(panel: PanelKey, event: ReactPointerEvent<HTMLDivElement>) {
    if (!meta || !buffers) return;
    pendingRef.current = {
      panel,
      clientX: event.clientX,
      clientY: event.clientY,
      rect: event.currentTarget.getBoundingClientRect(),
    };
    if (rafRef.current !== null) return;

    rafRef.current = window.requestAnimationFrame(() => {
      rafRef.current = null;
      const pending = pendingRef.current;
      const current = stateRef.current;
      if (!pending || !current.meta || !current.buffers) return;

      const { panel: p, clientX, clientY, rect } = pending;
      const { meta: m, buffers: b, overlayPct: pct } = current;
      const nx = clamp((clientX - rect.left) / rect.width, 0, 0.999999);
      const ny = clamp((clientY - rect.top) / rect.height, 0, 0.999999);

      const easting = m.bounds.left + nx * (m.bounds.right - m.bounds.left);
      const northing = m.bounds.top - ny * (m.bounds.top - m.bounds.bottom);
      const ll = utmToLatLon(easting, northing, m.utmZone, m.northern);
      onCoordsChange(ll);

      if (p === 'after' && pct > 0) {
        const col = clamp(Math.floor(nx * m.width), 0, m.width - 1);
        const row = clamp(Math.floor(ny * m.height), 0, m.height - 1);
        const index = row * m.width + col;
        const code = b.state[index];
        if ((code >= 1 && code <= 11) || code === 12) {
          const tooltipW = 280;
          const tooltipH = 86;
          let x = clientX + 16;
          if (x + tooltipW > rect.right - 8) x = clientX - tooltipW - 16;
          const minX = Math.max(12, rect.left + 8);
          const maxX = Math.max(minX, rect.right - tooltipW - 8);
          x = clamp(x, minX, maxX);
          let y = clientY + 18;
          if (y + tooltipH > window.innerHeight - 12) y = clientY - tooltipH - 14;
          y = clamp(y, 12, Math.max(12, window.innerHeight - tooltipH - 12));
          setTooltip({
            x,
            y,
            code,
            fromCode: b.from[index],
            toCode: b.to[index],
          });
        } else {
          setTooltip(null);
        }
      } else {
        setTooltip(null);
      }
    });
  }

  function handlePointerLeave(panel: PanelKey) {
    pendingRef.current = null;
    onCoordsChange(null);
    if (panel === 'after') setTooltip(null);
  }

  function handleSliderChange(value: number) {
    setOverlayPct(value);
    if (value === 0) setTooltip(null);
  }

  if (error) {
    return <p className="stage-state">{error}</p>;
  }

  if (!meta) {
    return <p className="stage-state">Loading Satamrai imagery…</p>;
  }

  const tooltipItem = tooltip ? legendByCode.get(tooltip.code) : null;
  const fromName =
    tooltip && legendByCode.get(tooltip.fromCode)
      ? displayName(legendByCode.get(tooltip.fromCode)!.name)
      : 'unknown';
  const toName =
    tooltip && legendByCode.get(tooltip.toCode)
      ? displayName(legendByCode.get(tooltip.toCode)!.name)
      : 'unknown';

  return (
    <section className="imagery-stage" aria-label="Satellite imagery before and after">
      <div className="image-grid">
        <figure className="image-panel">
          <div
            className="image-frame"
            onPointerMove={(event) => handlePointerMove('before', event)}
            onPointerLeave={() => handlePointerLeave('before')}
          >
            <img
              src={`${DATA_BASE}before.webp`}
              alt={`Before satellite imagery — Satamrai, ${meta.dates.before}`}
              draggable={false}
            />
            <span className="image-tag">Before · {meta.dates.before}</span>
          </div>
        </figure>

        <figure className="image-panel">
          <div
            className="image-frame"
            onPointerMove={(event) => handlePointerMove('after', event)}
            onPointerLeave={() => handlePointerLeave('after')}
          >
            <img
              src={`${DATA_BASE}after.webp`}
              alt={`After satellite imagery — Satamrai, ${meta.dates.after}`}
              draggable={false}
            />
            <img
              className="scd-overlay"
              src={`${DATA_BASE}overlay.webp`}
              alt=""
              aria-hidden="true"
              draggable={false}
              style={{ opacity: overlayPct / 100 }}
            />
            <span className="image-tag">After · {meta.dates.after}</span>
          </div>
        </figure>
      </div>

      <div className="scd-control">
        <div className="scd-control-head">
          <span className="scd-control-title">
            <span className="scd-dot" aria-hidden="true" />
            Semantic Change Detection
          </span>
          <span className="scd-value" aria-live="polite">
            {overlayPct}% overlay
          </span>
        </div>
        <input
          className="scd-range"
          type="range"
          min={0}
          max={100}
          step={1}
          value={overlayPct}
          onChange={(event) => handleSliderChange(Number(event.target.value))}
          aria-label="Semantic change detection overlay opacity"
          style={{ '--pct': `${overlayPct}%` } as CSSProperties}
        />
      </div>

      {tooltip && tooltipItem ? (
        <div
          className="map-tooltip"
          role="tooltip"
          style={{ left: tooltip.x, top: tooltip.y }}
        >
          <span
            className="tooltip-swatch"
            style={{ backgroundColor: tooltipItem.color }}
            aria-hidden="true"
          />
          <div className="tooltip-copy">
            <strong>
              {tooltip.code === 12
                ? 'Ambiguous change (code 12)'
                : `Changed → ${displayName(tooltipItem.name)} (code ${tooltip.code})`}
            </strong>
            <span>
              {tooltip.code === 12
                ? `Below confidence cutoff · predicted ${fromName} → ${toName}`
                : `From ${fromName} → ${toName}`}
            </span>
          </div>
        </div>
      ) : null}
    </section>
  );
}
