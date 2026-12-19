export interface LatLon {
  lat: number;
  lon: number;
}

const WGS84_A = 6378137;
const WGS84_F = 1 / 298.257223563;
const WGS84_E2 = WGS84_F * (2 - WGS84_F);
const K0 = 0.9996;

/**
 * Convert WGS84 UTM easting/northing (metres) to latitude/longitude (degrees).
 * Standard inverse transverse Mercator series, accurate to well under a metre
 * for a 5 km AOI window.
 */
export function utmToLatLon(
  easting: number,
  northing: number,
  zone: number,
  northern = true,
): LatLon {
  const ep2 = WGS84_E2 / (1 - WGS84_E2);
  const x = easting - 500000;
  const y = northern ? northing : northing - 10000000;

  const m = y / K0;
  const mu =
    m /
    (WGS84_A *
      (1 -
        WGS84_E2 / 4 -
        (3 * WGS84_E2 ** 2) / 64 -
        (5 * WGS84_E2 ** 3) / 256));
  const e1 = (1 - Math.sqrt(1 - WGS84_E2)) / (1 + Math.sqrt(1 - WGS84_E2));
  const phi1 =
    mu +
    ((3 * e1) / 2 - (27 * e1 ** 3) / 32) * Math.sin(2 * mu) +
    ((21 * e1 ** 2) / 16 - (55 * e1 ** 4) / 32) * Math.sin(4 * mu) +
    ((151 * e1 ** 3) / 96) * Math.sin(6 * mu) +
    ((1097 * e1 ** 4) / 512) * Math.sin(8 * mu);

  const sinPhi1 = Math.sin(phi1);
  const cosPhi1 = Math.cos(phi1);
  const tanPhi1 = Math.tan(phi1);

  const n1 = WGS84_A / Math.sqrt(1 - WGS84_E2 * sinPhi1 ** 2);
  const t1 = tanPhi1 ** 2;
  const c1 = ep2 * cosPhi1 ** 2;
  const r1 =
    (WGS84_A * (1 - WGS84_E2)) / (1 - WGS84_E2 * sinPhi1 ** 2) ** 1.5;
  const d = x / (n1 * K0);

  const latRad =
    phi1 -
    ((n1 * tanPhi1) / r1) *
      (d ** 2 / 2 -
        ((5 + 3 * t1 + 10 * c1 - 4 * c1 ** 2 - 9 * ep2) * d ** 4) / 24 +
        ((61 + 90 * t1 + 298 * c1 + 45 * t1 ** 2 - 252 * ep2 - 3 * c1 ** 2) *
          d ** 6) /
          720);

  const lonRad =
    (d -
      ((1 + 2 * t1 + c1) * d ** 3) / 6 +
      ((5 - 2 * c1 + 28 * t1 - 3 * c1 ** 2 + 8 * ep2 + 24 * t1 ** 2) *
        d ** 5) /
        120) /
    cosPhi1;

  const lon0 = (((zone - 1) * 6 - 180 + 3) * Math.PI) / 180;
  const lon = lon0 + lonRad;

  return {
    lat: (latRad * 180) / Math.PI,
    lon: (lon * 180) / Math.PI,
  };
}

export function formatLatLon({ lat, lon }: LatLon): string {
  const ns = lat >= 0 ? 'N' : 'S';
  const ew = lon >= 0 ? 'E' : 'W';
  return `${Math.abs(lat).toFixed(5)}°${ns}, ${Math.abs(lon).toFixed(5)}°${ew}`;
}
