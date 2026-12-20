import { useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import type { PointerEvent as ReactPointerEvent } from 'react';
import { formatLatLon, utmToLatLon, type LatLon } from '../lib/geo';
import {
  aoiAssetBase,
  displayName,
  formatHa,
  formatPct,
  formatSignedHa,
  formatSignedPct,
  type AoiMeta,
  type LegendItem,
} from '../lib/imagery';
import { ArrowLeftIcon, ArrowRightIcon, ChevronIcon } from './Icons';
import { MaskSlider } from './MaskSlider';

type CoordKey = 'before' | 'after';
type PanelKey = CoordKey | 'mask';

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

interface ImageryStageProps {
  aois: AoiMeta[];
  activeIndex: number;
  legend: LegendItem[];
  maskOpacity: number;
  loading: boolean;
  loadError: string | null;
  onNavigate: (delta: number) => void;
  onSelect: (id: string) => void;
  onMaskOpacityChange: (value: number) => void;
}

interface PendingPointer {
  panel: PanelKey;
  clientX: number;
  clientY: number;
  rect: DOMRect;
}

interface SwipeStart {
  pointerId: number;
  x: number;
  y: number;
}

function clamp(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, value));
}

function padIndex(index: number): string {
  return String(index + 1).padStart(2, '0');
}

function AoiInfoCard({ aoi }: { aoi: AoiMeta }) {
  const topClasses = aoi.stats.topClasses
    .slice(0, 2)
    .map((item) => `${displayName(item.name)} ${item.pct.toFixed(1)}%`)
    .join(' · ');

  return (
    <div className="aoi-card">
      <span className="aoi-card-kicker">
        {aoi.groupLabel} · {aoi.tile}
      </span>
      <strong className="aoi-card-title">{aoi.name}</strong>
      <span className="aoi-card-dates">
        {aoi.dates.before} → {aoi.dates.after}
      </span>
      <span className="aoi-card-stats">
        {formatPct(aoi.stats.changedPct)} changed · {formatHa(aoi.stats.confidentHa)} confident
      </span>
      <span className="aoi-card-coords">{formatLatLon(aoi.center)}</span>
      {topClasses ? <span className="aoi-card-top">Top: {topClasses}</span> : null}
    </div>
  );
}

export function ImageryStage({
  aois,
  activeIndex,
  legend,
  maskOpacity,
  loading,
  loadError,
  onNavigate,
  onSelect,
  onMaskOpacityChange,
}: ImageryStageProps) {
  const meta = aois[activeIndex] ?? null;
  const activeId = meta?.id ?? null;

  const [bufferEntry, setBufferEntry] = useState<{ id: string; buffers: Buffers } | null>(
    null,
  );
  const [maskError, setMaskError] = useState<string | null>(null);
  const [coords, setCoords] = useState<Record<CoordKey, LatLon | null>>({
    before: null,
    after: null,
  });
  const [tooltip, setTooltip] = useState<TooltipState | null>(null);
  const [pickerOpen, setPickerOpen] = useState(false);
  const [slideDir, setSlideDir] = useState<'next' | 'prev'>('next');

  const rafRef = useRef<number | null>(null);
  const pendingRef = useRef<PendingPointer | null>(null);
  const cacheRef = useRef<Map<string, Buffers>>(new Map());
  const prevIndexRef = useRef<number | null>(null);
  const swipeRef = useRef<SwipeStart | null>(null);
  const navigateRef = useRef(onNavigate);
  const pickerRef = useRef<HTMLDivElement>(null);
  const pickerButtonRef = useRef<HTMLButtonElement>(null);

  const buffers = bufferEntry && bufferEntry.id === activeId ? bufferEntry.buffers : null;
  const stateRef = useRef({ meta, buffers, maskOpacity });
  stateRef.current = { meta, buffers, maskOpacity };
  navigateRef.current = onNavigate;

  useLayoutEffect(() => {
    const prev = prevIndexRef.current;
    if (prev !== null && prev !== activeIndex) {
      setSlideDir(activeIndex > prev ? 'next' : 'prev');
    }
    prevIndexRef.current = activeIndex;
  }, [activeIndex]);

  useEffect(() => {
    const aoi = meta;
    setCoords({ before: null, after: null });
    setTooltip(null);
    setMaskError(null);
    if (!aoi) {
      setBufferEntry(null);
      return;
    }
    const cached = cacheRef.current.get(aoi.id);
    if (cached) {
      setBufferEntry({ id: aoi.id, buffers: cached });
      return;
    }
    setBufferEntry(null);
    let cancelled = false;

    async function load() {
      if (!aoi) return;
      try {
        const base = aoiAssetBase(aoi.id);
        const [stateRes, fromRes, toRes] = await Promise.all([
          fetch(`${base}state.bin`),
          fetch(`${base}from.bin`),
          fetch(`${base}to.bin`),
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
        const entry: Buffers = {
          state: new Uint8Array(stateBuf),
          from: new Uint8Array(fromBuf),
          to: new Uint8Array(toBuf),
        };
        cacheRef.current.set(aoi.id, entry);
        setBufferEntry({ id: aoi.id, buffers: entry });
      } catch (err) {
        if (!cancelled) {
          setMaskError(
            err instanceof Error ? err.message : 'Unable to load change-mask data',
          );
        }
      }
    }

    void load();
    return () => {
      cancelled = true;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeId]);

  // Warm the browser cache for the neighbouring AOIs so swipes feel instant.
  useEffect(() => {
    const neighbours = [activeIndex - 1, activeIndex + 1]
      .map((index) => aois[index])
      .filter((aoi): aoi is AoiMeta => Boolean(aoi));
    neighbours.forEach((aoi) => {
      const base = aoiAssetBase(aoi.id);
      ['before.webp', 'after.webp', 'overlay.webp'].forEach((file) => {
        const img = new Image();
        img.src = `${base}${file}`;
      });
    });
  }, [aois, activeIndex]);

  useEffect(() => {
    return () => {
      if (rafRef.current !== null) window.cancelAnimationFrame(rafRef.current);
    };
  }, []);

  useEffect(() => {
    if (maskOpacity === 0) setTooltip(null);
  }, [maskOpacity]);

  useEffect(() => {
    setPickerOpen(false);
  }, [activeId]);

  useEffect(() => {
    if (!pickerOpen) return;
    function handlePointerDown(event: PointerEvent) {
      if (pickerRef.current && !pickerRef.current.contains(event.target as Node)) {
        setPickerOpen(false);
      }
    }
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') {
        event.preventDefault();
        event.stopPropagation();
        setPickerOpen(false);
        pickerButtonRef.current?.focus();
      }
    }
    document.addEventListener('pointerdown', handlePointerDown);
    window.addEventListener('keydown', handleKeyDown, true);
    return () => {
      document.removeEventListener('pointerdown', handlePointerDown);
      window.removeEventListener('keydown', handleKeyDown, true);
    };
  }, [pickerOpen]);

  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent) {
      if (event.defaultPrevented || event.metaKey || event.ctrlKey || event.altKey) return;
      const target = event.target;
      if (target instanceof HTMLElement) {
        const tag = target.tagName;
        if (
          tag === 'INPUT' ||
          tag === 'TEXTAREA' ||
          tag === 'SELECT' ||
          target.isContentEditable ||
          target.closest('.chat-panel')
        ) {
          return;
        }
      }
      if (event.key === 'ArrowLeft') {
        event.preventDefault();
        navigateRef.current(-1);
      } else if (event.key === 'ArrowRight') {
        event.preventDefault();
        navigateRef.current(1);
      }
    }
    window.addEventListener('keydown', handleKeyDown);
    return () => window.removeEventListener('keydown', handleKeyDown);
  }, []);

  const legendByCode = useMemo(() => {
    const map = new Map<number, LegendItem>();
    legend.forEach((item) => map.set(item.code, item));
    return map;
  }, [legend]);

  function handlePointerMove(panel: PanelKey, event: ReactPointerEvent<HTMLDivElement>) {
    const current = stateRef.current;
    if (!current.meta || !current.buffers) return;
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
      const active = stateRef.current;
      if (!pending || !active.meta || !active.buffers) return;

      const { panel: p, clientX, clientY, rect } = pending;
      const { meta: m, buffers: b, maskOpacity: opacity } = active;
      const nx = clamp((clientX - rect.left) / rect.width, 0, 0.999999);
      const ny = clamp((clientY - rect.top) / rect.height, 0, 0.999999);

      const easting = m.bounds.left + nx * (m.bounds.right - m.bounds.left);
      const northing = m.bounds.top - ny * (m.bounds.top - m.bounds.bottom);
      const ll = utmToLatLon(easting, northing, m.utmZone, m.northern);
      if (p !== 'mask') {
        setCoords((prev) => ({ ...prev, [p]: ll }));
      }

      const showTooltip = p === 'mask' || (p === 'after' && opacity > 0);
      if (showTooltip) {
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
    if (panel !== 'mask') {
      setCoords((prev) => ({ ...prev, [panel]: null }));
    }
    if (panel === 'after' || panel === 'mask') setTooltip(null);
  }

  function handleStagePointerDown(event: ReactPointerEvent<HTMLElement>) {
    if (event.pointerType === 'mouse' && event.button !== 0) return;
    const target = event.target as HTMLElement | null;
    if (
      target?.closest(
        'button, a, input, label, [role="listbox"], .aoi-picker, .stage-nav, .aoi-card-wrap',
      )
    ) {
      return;
    }
    swipeRef.current = {
      pointerId: event.pointerId,
      x: event.clientX,
      y: event.clientY,
    };
  }

  function handleStagePointerUp(event: ReactPointerEvent<HTMLElement>) {
    const start = swipeRef.current;
    if (!start || start.pointerId !== event.pointerId) return;
    swipeRef.current = null;
    const dx = event.clientX - start.x;
    const dy = event.clientY - start.y;
    if (Math.abs(dx) >= 56 && Math.abs(dx) > Math.abs(dy) * 1.3) {
      onNavigate(dx < 0 ? 1 : -1);
    }
  }

  function handleStagePointerCancel(event: ReactPointerEvent<HTMLElement>) {
    if (swipeRef.current?.pointerId === event.pointerId) swipeRef.current = null;
  }

  if (loadError) {
    return <p className="stage-state">{loadError}</p>;
  }

  if (loading || !meta) {
    return <p className="stage-state">Loading AOI imagery…</p>;
  }

  const base = aoiAssetBase(meta.id);
  const tooltipItem = tooltip ? legendByCode.get(tooltip.code) : null;
  const fromName =
    tooltip && legendByCode.get(tooltip.fromCode)
      ? displayName(legendByCode.get(tooltip.fromCode)!.name)
      : 'unknown';
  const toName =
    tooltip && legendByCode.get(tooltip.toCode)
      ? displayName(legendByCode.get(tooltip.toCode)!.name)
      : 'unknown';
  const overlayOpacity = maskOpacity / 100;
  const prevAoi = aois[activeIndex - 1] ?? null;
  const nextAoi = aois[activeIndex + 1] ?? null;
  const classTable = meta.stats.classTable;

  return (
    <section
      className="imagery-stage"
      aria-label="Satellite imagery before and after"
      onPointerDown={handleStagePointerDown}
      onPointerUp={handleStagePointerUp}
      onPointerCancel={handleStagePointerCancel}
    >
      <div className="stage-header">
        <div className="stage-location">
          <span className="stage-place">{meta.name}</span>
          <span className="stage-sep" aria-hidden="true">
            ·
          </span>
          <span className="stage-center-coords">{formatLatLon(meta.center)}</span>
        </div>
        <div className="aoi-picker-wrap" ref={pickerRef}>
          <button
            ref={pickerButtonRef}
            type="button"
            className="aoi-picker-button"
            onClick={() => setPickerOpen((open) => !open)}
            aria-haspopup="listbox"
            aria-expanded={pickerOpen}
            aria-label={`Browse AOIs — ${activeIndex + 1} of ${aois.length}`}
            title="Browse all AOIs"
          >
            <span className="aoi-picker-index">{padIndex(activeIndex)}</span>
            <span className="aoi-picker-total">
              / {String(aois.length).padStart(2, '0')}
            </span>
            <ChevronIcon
              width={12}
              height={12}
              className={`aoi-picker-chevron${pickerOpen ? ' is-open' : ''}`}
            />
          </button>
          {pickerOpen ? (
            <div className="aoi-picker" role="listbox" aria-label="AOIs">
              {aois.map((aoi, index) => {
                const active = index === activeIndex;
                return (
                  <button
                    key={aoi.id}
                    type="button"
                    role="option"
                    aria-selected={active}
                    className={`aoi-picker-item${active ? ' is-active' : ''}`}
                    onClick={() => {
                      onSelect(aoi.id);
                      setPickerOpen(false);
                    }}
                  >
                    <span className="aoi-picker-item-top">
                      <span className="aoi-picker-item-index">{padIndex(index)}</span>
                      <span className="aoi-picker-item-name">{aoi.name}</span>
                      <span className="aoi-picker-item-pct">
                        {formatPct(aoi.stats.changedPct)}
                      </span>
                    </span>
                    <span className="aoi-picker-item-meta">
                      {aoi.dates.before} → {aoi.dates.after} ·{' '}
                      {formatHa(aoi.stats.confidentHa)}
                    </span>
                    <span className="aoi-picker-item-meta aoi-picker-item-sub">
                      {formatLatLon(aoi.center)} · {aoi.groupLabel}
                    </span>
                  </button>
                );
              })}
            </div>
          ) : null}
        </div>
      </div>

      {maskError ? <p className="stage-state stage-state-inline">{maskError}</p> : null}

      <div className="stage-body">
        <div key={meta.id} className={`aoi-slide slide-${slideDir}`}>
          <div className="panel-grid">
            <figure className="image-panel">
              <figcaption className="image-caption">
                <div className="caption-row">
                  <span className="image-title">Before · {meta.dates.before}</span>
                  <span
                    className="image-coords"
                    aria-label="Before image cursor latitude and longitude"
                  >
                    {coords.before ? formatLatLon(coords.before) : '—'}
                  </span>
                </div>
              </figcaption>
              <div
                className="image-frame"
                onPointerMove={(event) => handlePointerMove('before', event)}
                onPointerLeave={() => handlePointerLeave('before')}
              >
                <img
                  src={`${base}before.webp`}
                  alt={`Before satellite imagery — ${meta.name}, ${meta.dates.before}`}
                  draggable={false}
                />
              </div>
            </figure>

            <figure className="image-panel">
              <figcaption className="image-caption">
                <div className="caption-row">
                  <span className="image-title">After · {meta.dates.after}</span>
                  <MaskSlider value={maskOpacity} onChange={onMaskOpacityChange} />
                </div>
                <div className="caption-row caption-row-end">
                  <span
                    className="image-coords"
                    aria-label="After image cursor latitude and longitude"
                  >
                    {coords.after ? formatLatLon(coords.after) : '—'}
                  </span>
                </div>
              </figcaption>
              <div
                className="image-frame"
                onPointerMove={(event) => handlePointerMove('after', event)}
                onPointerLeave={() => handlePointerLeave('after')}
              >
                <img
                  src={`${base}after.webp`}
                  alt={`After satellite imagery — ${meta.name}, ${meta.dates.after}`}
                  draggable={false}
                />
                <img
                  className="scd-overlay"
                  src={`${base}overlay.webp`}
                  alt=""
                  aria-hidden="true"
                  draggable={false}
                  style={{ opacity: overlayOpacity }}
                />
              </div>
            </figure>

            <figure className="aux-panel mask-panel">
              <figcaption className="aux-caption">
                <div className="caption-row">
                  <span className="image-title">Change mask</span>
                  <span className="aux-caption-stat">
                    {formatPct(meta.stats.changedPct)} changed
                  </span>
                </div>
                <span className="aux-caption-sub">
                  {meta.dates.before} → {meta.dates.after}
                </span>
              </figcaption>
              <div
                className="image-frame mask-frame"
                onPointerMove={(event) => handlePointerMove('mask', event)}
                onPointerLeave={() => handlePointerLeave('mask')}
              >
                <img
                  src={`${base}overlay.webp`}
                  alt={`Change mask — ${meta.name}, ${meta.dates.before} to ${meta.dates.after}`}
                  draggable={false}
                />
              </div>
            </figure>

            <figure className="aux-panel data-panel">
              <figcaption className="aux-caption">
                <div className="caption-row">
                  <span className="image-title">Top changed classes</span>
                  <span className="aux-caption-stat">net area</span>
                </div>
                <span className="aux-caption-sub">
                  {meta.dates.before} → {meta.dates.after}
                </span>
              </figcaption>
              <div className="data-card">
                <table className="class-table">
                  <thead>
                    <tr>
                      <th scope="col">Class</th>
                      <th scope="col">{meta.dates.before}</th>
                      <th scope="col">{meta.dates.after}</th>
                      <th scope="col">Change</th>
                    </tr>
                  </thead>
                  <tbody>
                    {classTable.length > 0 ? (
                      classTable.map((row) => {
                        const tone =
                          row.changeHa > 0
                            ? 'is-pos'
                            : row.changeHa < 0
                              ? 'is-neg'
                              : 'is-zero';
                        return (
                          <tr key={row.code}>
                            <th scope="row">
                              <span
                                className="table-swatch"
                                style={{ backgroundColor: row.color }}
                                aria-hidden="true"
                              />
                              <span className="table-class">{displayName(row.name)}</span>
                            </th>
                            <td className="table-num">
                              <span className="table-value">
                                {row.beforeHa.toFixed(1)}
                                <span className="table-unit"> ha</span>
                              </span>
                              <span className="table-pct">
                                {row.beforePct.toFixed(1)}%
                              </span>
                            </td>
                            <td className="table-num">
                              <span className="table-value">
                                {row.afterHa.toFixed(1)}
                                <span className="table-unit"> ha</span>
                              </span>
                              <span className="table-pct">
                                {row.afterPct.toFixed(1)}%
                              </span>
                            </td>
                            <td className={`table-num table-change ${tone}`}>
                              <span className="table-value">
                                {formatSignedHa(row.changeHa)}
                              </span>
                              <span className="table-pct">
                                {formatSignedPct(row.changePct)}
                              </span>
                            </td>
                          </tr>
                        );
                      })
                    ) : (
                      <tr>
                        <td className="table-empty" colSpan={4}>
                          No net class area change
                        </td>
                      </tr>
                    )}
                  </tbody>
                </table>
                <p className="data-note">
                  Predicted Stage-2 area · full AOI · ranked by |change| · excludes unchanged
                </p>
              </div>
            </figure>
          </div>
        </div>

        <div className={`nav-wrap prev${prevAoi ? '' : ' is-end'}`}>
          <button
            type="button"
            className="stage-nav"
            onClick={() => onNavigate(-1)}
            disabled={!prevAoi}
            aria-label={prevAoi ? `Previous AOI: ${prevAoi.name}` : 'Previous AOI'}
            title={prevAoi ? `Previous: ${prevAoi.name}` : 'First AOI'}
          >
            <ArrowLeftIcon />
          </button>
          {prevAoi ? (
            <div className="aoi-card-wrap" role="tooltip">
              <AoiInfoCard aoi={prevAoi} />
            </div>
          ) : null}
        </div>

        <div className={`nav-wrap next${nextAoi ? '' : ' is-end'}`}>
          <button
            type="button"
            className="stage-nav"
            onClick={() => onNavigate(1)}
            disabled={!nextAoi}
            aria-label={nextAoi ? `Next AOI: ${nextAoi.name}` : 'Next AOI'}
            title={nextAoi ? `Next: ${nextAoi.name}` : 'Last AOI'}
          >
            <ArrowRightIcon />
          </button>
          {nextAoi ? (
            <div className="aoi-card-wrap" role="tooltip">
              <AoiInfoCard aoi={nextAoi} />
            </div>
          ) : null}
        </div>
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
