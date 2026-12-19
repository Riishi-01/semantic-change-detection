export interface LegendItem {
  code: number;
  name: string;
  color: string;
  kind: 'state' | 'class';
}

export interface ImageryMeta {
  name: string;
  shortName: string;
  aoi: string;
  tile: string;
  width: number;
  height: number;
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
  legend: LegendItem[];
}

const normalizedBase = import.meta.env.BASE_URL.endsWith('/')
  ? import.meta.env.BASE_URL
  : `${import.meta.env.BASE_URL}/`;

export const DATA_BASE = `${normalizedBase}data/satamrai/`;

export function displayName(name: string): string {
  return name.replace(/_/g, ' ');
}
