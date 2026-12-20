import { formatLatLon } from './geo';
import type { AoiClassArea, AoiClassShare, AoiMeta, AoiTransition } from './imagery';

export interface AoiContext {
  id: string;
  name: string;
  shortName: string;
  group: AoiMeta['group'];
  groupLabel: string;
  tile: string;
  dates: { before: string; after: string };
  center: { lat: number; lon: number };
  centerLabel: string;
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
  classTable: AoiClassArea[];
  note?: string;
}

export function buildAoiContext(aoi: AoiMeta | null): AoiContext | null {
  if (!aoi) return null;
  return {
    id: aoi.id,
    name: aoi.name,
    shortName: aoi.shortName,
    group: aoi.group,
    groupLabel: aoi.groupLabel,
    tile: aoi.tile,
    dates: aoi.dates,
    center: aoi.center,
    centerLabel: formatLatLon(aoi.center),
    changedPct: aoi.stats.changedPct,
    confidentPct: aoi.stats.confidentPct,
    confidentHa: aoi.stats.confidentHa,
    ambiguousHa: aoi.stats.ambiguousHa,
    ambiguousPctOfChanged: aoi.stats.ambiguousPctOfChanged,
    totalHa: aoi.stats.totalHa,
    changedPixels: aoi.stats.changedPixels,
    ambiguousPixels: aoi.stats.ambiguousPixels,
    topClasses: aoi.stats.topClasses,
    topTransitions: aoi.stats.topTransitions,
    classTable: aoi.stats.classTable,
    note: aoi.note,
  };
}
