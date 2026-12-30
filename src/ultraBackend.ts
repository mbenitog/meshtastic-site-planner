/* Client of the ultra backend (backend/ultra). Coverage is drawn from map tiles
 * the server renders for each zoom level; the browser itself only downloads a
 * small lat/lon preview grid, which feeds contours and exports. */

import type { LinkProfilePoint } from './engine/core.ts';
import type { CoverageProgress, CoverageResult } from './engine/CoverageEngine';
import { CLIMATE_CODES, POLARIZATION_CODES } from './engine/params';
import type { CoverageStats } from './coverageStats';
import type { DisplaySettings } from './map/overlay';
import type { SplatParams, UltraSite, UltraSurfaceMode } from './types';
import { defaultUltraBackendUrl } from './utils';

export interface UltraElevationProbe {
  available: boolean;
  lat: number;
  lon: number;
  ground_m?: number;
  surface_m?: number;
  structure_m?: number;
  source?: string;
  nearby_structure?: {
    elevation_m: number;
    distance_m: number;
    height_above_point_m?: number;
    lat: number;
    lon: number;
  } | null;
  error?: string;
}

export const SURFACE_MODES: Array<{ value: UltraSurfaceMode; label: string }> = [
  { value: 'lod_dtm_plus_buildings', label: 'Terrain + buildings' },
  { value: 'lod_dtm_plus_surface', label: 'Terrain + buildings + trees' },
  { value: 'dtm_only', label: 'Bare terrain' },
];

/** Range presets, km, and the cell the backend uses up to each (DETAIL in
 * backend/ultra/surface.py). */
export const RANGES = [
  { km: 10, cellM: 2.5 },
  { km: 30, cellM: 2.5 },
  { km: 50, cellM: 2.5 },
  { km: 100, cellM: 5 },
  { km: 150, cellM: 5 },
];

/** Size in metres of the squares a run with these settings will have. */
export function detailM(s: SplatParams['simulation']): number | undefined {
  if (!s.ultra_backend) return s.high_resolution ? 30 : 90;
  return RANGES.find((r) => Number(s.simulation_extent) <= r.km)?.cellM;
}

export interface BestSite {
  lat: number;
  lon: number;
  elevation_m: number;
  covered_km2: number;
  added_km2: number;
}

interface UltraJob {
  job_id: string;
  status: 'queued' | 'building_surface' | 'running_native' | 'coverage_ready' | 'failed' | 'cancelled';
  progress: { phase: CoverageProgress['phase']; fraction: number };
  error?: string;
  coverage?: {
    preview: Pick<CoverageResult, 'width' | 'height' | 'bounds' | 'pixelDegrees'>;
    bounds_wgs84: CoverageResult['bounds'];
    no_signal: number;
    stats: CoverageStats;
    surface_mode: string;
    rough_terrain?: boolean;
    source_counts: Record<string, number>;
  };
  result?: { sites: BestSite[] };
}

export interface NetworkStats {
  covered_km2: number;
  redundant_km2: number;
  gap_km2: number;
  nodes: Array<{ covered_km2: number; exclusive_km2: number }>;
}

export interface Measurement {
  lat: number;
  lon: number;
  rssi?: number;
  snr?: number;
}

export interface MeasurementComparison {
  used: number;
  ignored: number;
  bias_db?: number;
  rmse_db?: number;
  rmse_calibrated_db?: number;
  suggested_calibration_db?: number;
  points: Array<{ lat: number; lon: number; measured_dbm: number; predicted_dbm: number; error_db: number }>;
}

export interface UltraBackendResult {
  result: CoverageResult;
  stats: CoverageStats;
  ultra: UltraSite;
}

export type NetworkMode = 'off' | 'signal' | 'count' | 'gaps';

export function ultraBaseUrl(params: SplatParams): string {
  return (params.simulation.ultra_backend_url || defaultUltraBackendUrl()).replace(/\/$/, '');
}

async function request(url: string, init?: RequestInit): Promise<Response> {
  const response = await fetch(url, init);
  if (response.ok) return response;
  let detail = '';
  try {
    const body = await response.json();
    detail = typeof body.detail === 'string' ? body.detail : JSON.stringify(body.detail);
  } catch {
    /* not JSON: the status alone has to do */
  }
  throw new Error(`Ultra backend: ${detail || `HTTP ${response.status}`}`);
}

async function getJson<T>(url: string, signal?: AbortSignal): Promise<T> {
  return (await request(url, { signal })).json() as Promise<T>;
}

async function postJson<T>(url: string, body: unknown, signal?: AbortSignal): Promise<T> {
  const response = await request(url, {
    method: 'POST',
    signal,
    headers: { 'content-type': 'application/json' },
    body: JSON.stringify(body),
  });
  return response.json() as Promise<T>;
}

export function probeUltraElevation(
  baseUrl: string,
  lat: number,
  lon: number,
  signal?: AbortSignal
): Promise<UltraElevationProbe> {
  return postJson(`${baseUrl}/elevation/probe`, { lat, lon }, signal);
}

function sleep(ms: number, signal?: AbortSignal): Promise<void> {
  return new Promise((resolve, reject) => {
    const abort = () => {
      clearTimeout(id);
      reject(new DOMException('Aborted', 'AbortError'));
    };
    const id = setTimeout(() => {
      signal?.removeEventListener('abort', abort);
      resolve();
    }, ms);
    if (signal?.aborted) abort();
    else signal?.addEventListener('abort', abort, { once: true });
  });
}

interface RunOptions {
  signal?: AbortSignal;
  onProgress?: (p: CoverageProgress) => void;
}

/** Submit a job and follow it to the end; aborting also cancels it on the server. */
async function runJob(baseUrl: string, path: string, body: unknown, opts: RunOptions): Promise<UltraJob> {
  let job = await postJson<UltraJob>(`${baseUrl}${path}`, body, opts.signal);
  const jobUrl = `${baseUrl}/ultra/jobs/${job.job_id}`;
  try {
    for (let wait = 250; ; wait = Math.min(1500, wait * 1.3)) {
      const { phase, fraction } = job.progress;
      opts.onProgress?.({ phase, fraction, completed: Math.round(fraction * 100), total: 100 });
      if (job.status === 'coverage_ready') return job;
      if (job.status === 'cancelled') throw new DOMException('Cancelled', 'AbortError');
      if (job.status === 'failed') throw new Error(`Ultra backend job failed: ${job.error ?? 'unknown error'}`);
      await sleep(wait, opts.signal);
      job = await getJson<UltraJob>(jobUrl, opts.signal);
    }
  } catch (error) {
    if (opts.signal?.aborted) await fetch(`${jobUrl}/cancel`, { method: 'POST' }).catch(() => undefined);
    throw error;
  }
}

function jobRequest(params: SplatParams) {
  const { transmitter: tx, receiver: rx, environment: env, simulation: sim } = params;
  return {
    lat: tx.tx_lat,
    lon: tx.tx_lon,
    radius_km: sim.simulation_extent,
    frequency_mhz: tx.tx_freq,
    tx_height_m: tx.tx_height,
    rx_height_m: rx.rx_height,
    tx_power_w: tx.tx_power,
    tx_gain_dbi: tx.tx_gain,
    rx_gain_dbi: rx.rx_gain,
    system_loss_db: rx.rx_loss,
    calibration_db: sim.ultra_calibration_db,
    rx_sensitivity_dbm: rx.rx_sensitivity,
    ground_dielectric: env.ground_dielectric,
    ground_conductivity: env.ground_conductivity,
    atmosphere_bending: env.atmosphere_bending,
    radio_climate: CLIMATE_CODES[env.radio_climate],
    polarization: POLARIZATION_CODES[env.polarization],
    confidence: sim.situation_fraction / 100,
    reliability: sim.time_fraction / 100,
    surface_mode: sim.ultra_surface_mode,
    rough_terrain: sim.ultra_rough_terrain,
  };
}

export async function runUltraBackend(params: SplatParams, opts: RunOptions = {}): Promise<UltraBackendResult> {
  const baseUrl = ultraBaseUrl(params);
  const job = await runJob(baseUrl, '/ultra/jobs', jobRequest(params), opts);
  const coverage = job.coverage;
  if (!coverage) throw new Error('Ultra backend returned no coverage');

  const { width, height, bounds, pixelDegrees } = coverage.preview;
  const response = await request(`${baseUrl}/ultra/jobs/${job.job_id}/preview`, { signal: opts.signal });
  const raw = new Int16Array(await response.arrayBuffer());
  if (raw.length !== width * height) {
    throw new Error(`Ultra preview size mismatch: expected ${width * height}, got ${raw.length}`);
  }
  const dbm = Float32Array.from(raw, (v) => (v === coverage.no_signal ? NaN : v / 10));
  return {
    result: {
      dbm,
      width,
      height,
      bounds,
      pixelDegrees,
      stats: { radials: 0, pages: 0, pagesWithData: 0, itmWarnings: [], elapsedMs: 0, workers: 1 },
    },
    stats: coverage.stats,
    ultra: {
      baseUrl,
      jobId: job.job_id,
      bounds: coverage.bounds_wgs84,
      surfaceMode: coverage.surface_mode,
      roughTerrain: coverage.rough_terrain,
      sourceCounts: coverage.source_counts,
    },
  };
}

export async function findBestSites(
  params: SplatParams,
  searchRadiusKm: number,
  existing: UltraSite[],
  opts: RunOptions = {}
): Promise<BestSite[]> {
  const body = {
    ...jobRequest(params),
    search_radius_km: searchRadiusKm,
    existing_jobs: existing.map((s) => s.jobId),
  };
  const job = await runJob(ultraBaseUrl(params), '/ultra/best-site', body, opts);
  return job.result?.sites ?? [];
}

/** Level of each site at a point, dBm; null outside its radius. */
export async function fetchUltraSignal(
  sites: UltraSite[],
  lat: number,
  lon: number,
  signal?: AbortSignal
): Promise<Record<string, number | null>> {
  const query = new URLSearchParams({ jobs: sites.map((s) => s.jobId).join(','), lat: String(lat), lon: String(lon) });
  return (await getJson<{ dbm: Record<string, number | null> }>(`${sites[0].baseUrl}/ultra/signal?${query}`, signal)).dbm;
}

/** Measured heights from the transmitter to a point. ``radiusKm`` is the range
 * of the run whose detail the profile should have. */
export async function fetchUltraProfile(
  params: SplatParams,
  to: { lat: number; lon: number },
  radiusKm?: number,
  signal?: AbortSignal
): Promise<LinkProfilePoint[]> {
  const p = await postJson<{ distance_m: number[]; surface_m: number[]; ground_m: number[] }>(
    `${ultraBaseUrl(params)}/ultra/profile`,
    {
      lat: params.transmitter.tx_lat,
      lon: params.transmitter.tx_lon,
      to,
      surface_mode: params.simulation.ultra_surface_mode,
      radius_km: radiusKm,
    },
    signal
  );
  return p.distance_m.map((d, i) => ({ distanceKm: d / 1000, groundM: p.surface_m[i], bareM: p.ground_m[i] }));
}

/** Free the server's disk space. Best effort: old results also expire there. */
export function deleteUltraJob(site: UltraSite): void {
  void fetch(`${site.baseUrl}/ultra/jobs/${site.jobId}`, { method: 'DELETE' }).catch(() => undefined);
}

function styleQuery(display: DisplaySettings, sensitivityDbm: number): URLSearchParams {
  return new URLSearchParams({
    cmap: display.color_scale,
    min: String(display.min_dbm),
    max: String(display.max_dbm),
    threshold: String(sensitivityDbm),
  });
}

/** MapLibre raster source of one or several coverages. MapLibre asks for the
 * tiles in view at the current zoom, down to the native 2.5 m. */
export function ultraTileSource(
  sites: UltraSite[],
  display: DisplaySettings,
  sensitivityDbm: number,
  mode: Exclude<NetworkMode, 'off'> = 'signal'
) {
  const query = styleQuery(display, sensitivityDbm);
  query.set('jobs', sites.map((s) => s.jobId).join(','));
  query.set('mode', mode);
  const b = sites.map((s) => s.bounds);
  return {
    type: 'raster' as const,
    tiles: [`${sites[0].baseUrl}/ultra/tiles/{z}/{x}/{y}.png?${query}`],
    tileSize: 512,
    maxzoom: 15,
    bounds: [
      Math.min(...b.map((x) => x.west)),
      Math.min(...b.map((x) => x.south)),
      Math.max(...b.map((x) => x.east)),
      Math.max(...b.map((x) => x.north)),
    ] as [number, number, number, number],
  };
}

export function ultraExportUrl(site: UltraSite, display: DisplaySettings, sensitivityDbm: number): string {
  return `${site.baseUrl}/ultra/jobs/${site.jobId}/export.zip?${styleQuery(display, sensitivityDbm)}`;
}

export function fetchNetworkStats(sites: UltraSite[], sensitivityDbm: number, signal?: AbortSignal): Promise<NetworkStats> {
  const jobs = sites.map((s) => s.jobId).join(',');
  return getJson(`${sites[0].baseUrl}/ultra/combined/stats?jobs=${jobs}&threshold=${sensitivityDbm}`, signal);
}

export function compareMeasurements(site: UltraSite, points: Measurement[]): Promise<MeasurementComparison> {
  return postJson(`${site.baseUrl}/ultra/jobs/${site.jobId}/measurements`, { points });
}
