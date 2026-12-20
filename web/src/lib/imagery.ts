export interface LegendItem {
  code: number;
  name: string;
  color: string;
  kind: 'state' | 'class';
}

export interface AoiClassShare {
  code: number;
  name: string;
  pct: number;
}

export interface AoiTransition {
  from: string;
  to: string;
  count: number;
}

export interface AoiClassArea {
  code: number;
  name: string;
  color: string;
  beforeHa: number;
  afterHa: number;
  changeHa: number;
  beforePct: number;
  afterPct: number;
  changePct: number;
}

export interface AoiStats {
  changedPct: number;
  confidentPct: number;
  confidentHa: number;
  ambiguousHa: number;
  ambiguousPctOfChanged: number;
  totalHa: number;
  changedPixels: number;
  ambiguousPixels: number;
  topClasses: AoiClassShare[];
  topTransitions: AoiTransition[];
  classAreas: AoiClassArea[];
  classTable: AoiClassArea[];
}

export interface AoiMeta {
  id: string;
  aoi: string;
  name: string;
  shortName: string;
  group: 'hyderabad' | 'out_of_domain' | 'in_domain';
  groupLabel: string;
  tile: string;
  width: number;
  height: number;
  sourceWidth: number;
  sourceHeight: number;
  crs: string;
  utmZone: number;
  northern: boolean;
  pixelSizeM: number;
  bounds: {
    left: number;
    bottom: number;
    right: number;
    top: number;
  };
  center: { lat: number; lon: number };
  dates: { before: string; after: string };
  stats: AoiStats;
  note?: string;
}

export interface AoiIndex {
  defaultAoi: string;
  legend: LegendItem[];
  aois: AoiMeta[];
}

const normalizedBase = import.meta.env.BASE_URL.endsWith('/')
  ? import.meta.env.BASE_URL
  : `${import.meta.env.BASE_URL}/`;

export const DATA_BASE = `${normalizedBase}data/`;
export const INDEX_URL = `${DATA_BASE}aois.json`;

export function aoiAssetBase(id: string): string {
  return `${DATA_BASE}aois/${id}/`;
}

export function displayName(name: string): string {
  return name.replace(/_/g, ' ');
}

export function formatPct(value: number): string {
  return `${value.toFixed(2)}%`;
}

export function formatHa(value: number): string {
  return `${value.toFixed(1)} ha`;
}

export function formatSignedPct(value: number, digits = 1): string {
  const sign = value > 0 ? '+' : value < 0 ? '−' : '';
  return `${sign}${Math.abs(value).toFixed(digits)}%`;
}

export function formatSignedHa(value: number): string {
  const sign = value > 0 ? '+' : value < 0 ? '−' : '';
  return `${sign}${Math.abs(value).toFixed(1)} ha`;
}
