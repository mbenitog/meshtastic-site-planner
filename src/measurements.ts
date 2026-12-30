/* Reads signal measurements from a CSV: any table with latitude, longitude and
 * RSSI and/or SNR columns, including the Meshtastic app's range test export. */

import type { Measurement } from './ultraBackend';

function splitLine(line: string, sep: string): string[] {
  const out: string[] = [];
  let cell = '';
  let quoted = false;
  for (const ch of line) {
    if (ch === '"') quoted = !quoted;
    else if (ch === sep && !quoted) {
      out.push(cell);
      cell = '';
    } else cell += ch;
  }
  out.push(cell);
  return out.map((c) => c.trim());
}

export function parseMeasurementsCsv(text: string): Measurement[] {
  const lines = text.replace(/^\uFEFF/, '').split(/\r?\n/).filter((l) => l.trim());
  if (lines.length < 2) throw new Error('The file has no measurements.');
  const sep = [';', '\t', ','].reduce((a, b) => (lines[0].split(b).length > lines[0].split(a).length ? b : a));
  const header = splitLine(lines[0], sep).map((h) => h.toLowerCase());
  const rows = lines.slice(1).map((l) => splitLine(l, sep));

  const columns = (re: RegExp) => header.flatMap((h, i) => (re.test(h) ? [i] : []));
  const lats = columns(/(^|[\s_])lat(itude)?$/);
  const lons = columns(/(^|[\s_])(lon|lng|long|longitude)$/);
  const [rssi] = columns(/rssi/);
  const [snr] = columns(/snr/);
  if (!lats.length || lats.length !== lons.length) throw new Error('No latitude/longitude columns found.');
  if (rssi === undefined && snr === undefined) throw new Error('No RSSI or SNR column found.');

  const num = (row: string[], i: number | undefined): number | undefined => {
    if (i === undefined || !row[i]) return undefined;
    const v = Number(sep === ',' ? row[i] : row[i].replace(',', '.'));
    return Number.isFinite(v) ? v : undefined;
  };
  // With both ends logged, the one that moved is where each reading belongs.
  const spots = lats.map((c, i) => new Set(rows.map((r) => `${r[c]},${r[lons[i]]}`)).size);
  const pair = spots.indexOf(Math.max(...spots));

  const points = rows.flatMap((row) => {
    const lat = num(row, lats[pair]);
    const lon = num(row, lons[pair]);
    const m = { rssi: num(row, rssi), snr: num(row, snr) };
    if (lat === undefined || lon === undefined || (lat === 0 && lon === 0)) return [];
    if (Math.abs(lat) > 85 || Math.abs(lon) > 180) return [];
    return m.rssi === undefined && m.snr === undefined ? [] : [{ lat, lon, ...m }];
  });
  if (!points.length) throw new Error('No row has both a position and a signal reading.');
  return points;
}
