import { describe, it, expect, afterEach, vi } from 'vitest';

import { runUltraBackend, ultraTileSource } from '../src/ultraBackend';
import { parseMeasurementsCsv } from '../src/measurements';
import type { SplatParams } from '../src/types';

const PARAMS: SplatParams = {
  transmitter: {
    name: 'Test',
    tx_lat: 40.41696,
    tx_lon: -3.703508,
    tx_power: 0.15,
    tx_freq: 869.525,
    tx_height: 2,
    tx_gain: 3,
  },
  receiver: { rx_sensitivity: -130, rx_height: 1, rx_gain: 3, rx_loss: 2 },
  environment: {
    radio_climate: 'continental_temperate',
    polarization: 'vertical',
    clutter_height: 0.5,
    ground_dielectric: 15,
    ground_conductivity: 0.005,
    atmosphere_bending: 301,
  },
  simulation: {
    situation_fraction: 95,
    time_fraction: 95,
    simulation_extent: 0.05,
    high_resolution: true,
    ultra_backend: true,
    ultra_backend_url: 'http://ultra.test',
    ultra_surface_mode: 'lod_dtm_plus_buildings',
    ultra_calibration_db: 0,
  },
  display: { color_scale: 'plasma', min_dbm: -130, max_dbm: -80, overlay_transparency: 50 },
};

const COVERAGE = {
  preview: { width: 2, height: 2, bounds: { north: 40.42, south: 40.4, east: -3.69, west: -3.71 }, pixelDegrees: 0.01 },
  bounds_wgs84: { north: 40.42, south: 40.4, east: -3.69, west: -3.71 },
  no_signal: -32768,
  stats: { thresholdDbm: -130, areaKm2: 1, maxRangeKm: 2, coveredFraction: 0.5 },
  surface_mode: 'lod_dtm_plus_buildings',
  source_counts: { dtm_plus_mdsn_e025: 4 },
};
const progress = { phase: 'terrain', fraction: 0 };

describe('ultra backend client', () => {
  let calls: Array<{ url: string; body?: any }>;

  /** Answers by URL suffix; the longest matching suffix wins. */
  function serve(routes: Record<string, () => unknown>) {
    calls = [];
    vi.stubGlobal(
      'fetch',
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input);
        calls.push({ url, body: init?.body ? JSON.parse(String(init.body)) : undefined });
        const key = Object.keys(routes).find((r) => url.endsWith(r));
        if (!key) throw new Error(`unexpected fetch ${url}`);
        const answer = routes[key]();
        return answer instanceof Response ? answer : Response.json(answer);
      })
    );
  }

  afterEach(() => vi.unstubAllGlobals());

  it('sends every radio parameter and returns the preview grid', async () => {
    let polls = 0;
    serve({
      '/ultra/jobs': () => ({ job_id: 'abc', status: 'queued', progress }),
      '/ultra/jobs/abc': () => ({ job_id: 'abc', status: polls++ ? 'coverage_ready' : 'running_native', progress, coverage: COVERAGE }),
      '/ultra/jobs/abc/preview': () => new Response(new Int16Array([-800, -1205, -32768, -900]).buffer),
    });
    const params = structuredClone(PARAMS);
    params.environment.radio_climate = 'maritime_temperate_land';
    params.simulation.ultra_calibration_db = -4;
    const r = await runUltraBackend(params);
    expect(calls[0].body).toMatchObject({
      radio_climate: 6,
      polarization: 1,
      confidence: 0.95,
      system_loss_db: 2,
      calibration_db: -4,
      surface_mode: 'lod_dtm_plus_buildings',
    });
    expect(r.result.dbm[1]).toBeCloseTo(-120.5, 4);
    expect(r.result.dbm[2]).toBeNaN();
    expect(r.stats.areaKm2).toBe(1);
    expect(r.ultra).toMatchObject({ jobId: 'abc', baseUrl: 'http://ultra.test' });
  });

  it('reports why a job failed', async () => {
    serve({ '/ultra/jobs': () => ({ job_id: 'x', status: 'failed', progress, error: 'IGN is down' }) });
    await expect(runUltraBackend(PARAMS)).rejects.toThrow(/IGN is down/);
  });

  it('cancels the server job when aborted', async () => {
    serve({
      '/ultra/jobs': () => ({ job_id: 'x', status: 'queued', progress }),
      '/ultra/jobs/x/cancel': () => ({}),
    });
    const abort = new AbortController();
    const run = runUltraBackend(PARAMS, { signal: abort.signal, onProgress: () => abort.abort() });
    await expect(run).rejects.toMatchObject({ name: 'AbortError' });
    expect(calls[calls.length - 1].url).toMatch(/cancel$/);
  });

  it('builds one tile source for several nodes', () => {
    const a = { baseUrl: 'http://u', jobId: 'a', bounds: COVERAGE.bounds_wgs84, surfaceMode: '', sourceCounts: {} };
    const b = { ...a, jobId: 'b', bounds: { north: 41, south: 40.41, east: -3, west: -3.7 } };
    const source = ultraTileSource([a, b], PARAMS.display, -127, 'gaps');
    expect(source.bounds).toEqual([-3.71, 40.4, -3, 41]);
    expect(source.tiles[0]).toContain('/ultra/tiles/{z}/{x}/{y}.png?');
    const query = new URLSearchParams(source.tiles[0].split('?')[1]);
    expect(query.get('jobs')).toBe('a,b');
    expect(query.get('mode')).toBe('gaps');
    expect(query.get('threshold')).toBe('-127');
  });
});

describe('parseMeasurementsCsv', () => {
  it('reads simple and semicolon/decimal-comma files', () => {
    expect(parseMeasurementsCsv('lat,lon,rssi\n40.1,-3.2,-101\n,,\n')).toEqual([{ lat: 40.1, lon: -3.2, rssi: -101, snr: undefined }]);
    expect(parseMeasurementsCsv('Latitude;Longitude;SNR\r\n40,1;-3,2;-7,5')[0]).toMatchObject({ lat: 40.1, lon: -3.2, snr: -7.5 });
  });

  it('uses the end that moved in a range test export', () => {
    const csv =
      '"date","time","from","sender name","sender lat","sender long","rx lat","rx long","rx elevation","rx snr","distance","hop limit","payload"\n' +
      '"2024-01-01","10:00","1","A, base","40.0","-3.0","40.1","-3.1","600","5.5","100","0","seq 1"\n' +
      '"2024-01-01","10:01","1","A, base","40.0","-3.0","40.2","-3.2","600","-3","200","0","seq 2"\n';
    expect(parseMeasurementsCsv(csv).map((p) => [p.lat, p.snr])).toEqual([[40.1, 5.5], [40.2, -3]]);
  });

  it('explains what is missing', () => {
    expect(() => parseMeasurementsCsv('a,b\n1,2')).toThrow(/latitude/i);
    expect(() => parseMeasurementsCsv('lat,lon\n1,2')).toThrow(/RSSI/);
  });
});

describe('maplibre patch', () => {
  it('patches maplibregl.ImageSource so textures report isSizePowerOfTwo === false', async () => {
    const { patchMapLibreImageSource } = await import('../src/map/maplibreFix');
    patchMapLibreImageSource();
    const maplibregl = (await import('maplibre-gl')).default;
    const evented = { listens: () => false, fire: () => {} };
    const source = new (maplibregl as any).ImageSource('test-img', {
      url: 'http://test/img.png',
      coordinates: [[0, 0], [1, 0], [1, 1], [0, 1]],
    }, {} as any, evented);
    source.image = { width: 4096, height: 4096 };
    source.tiles = { '0': { state: 'unloaded' } };
    const fakeStore = { set: () => {}, setDefault: () => {} };
    source.map = {
      painter: {
        context: {
          gl: {
            createTexture: () => ({}),
            bindTexture: () => {},
            texParameteri: () => {},
            texImage2D: () => {},
            RGBA: 6408,
            LINEAR: 9729,
            CLAMP_TO_EDGE: 33071,
          },
          pixelStoreUnpackFlipY: fakeStore,
          pixelStoreUnpack: fakeStore,
          pixelStoreUnpackPremultiplyAlpha: fakeStore,
        },
      },
      fire: () => {},
    };
    source.prepare();
    expect(source.texture).toBeDefined();
    expect(source.texture.isSizePowerOfTwo()).toBe(false);
  });
});

