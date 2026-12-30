import { defineStore } from 'pinia';
// import { useLocalStorage } from '@vueuse/core';
import { randanimalSync } from 'randanimal';
import maplibregl from 'maplibre-gl';
import { type Site, type SplatParams, type UltraSite } from './types.ts';
import { cloneObject, defaultUltraBackendUrl, generateUUID } from './utils.ts';
import { draftPinElement, sitePinElement, targetPinElement } from './layers.ts';
import { BASEMAPS, DEFAULT_BASEMAP, applyBasemap, emptyStyle } from './map/styles.ts';
import { BasemapControl, ExportControl, MeasureControl } from './map/controls.ts';
import { SearchControl } from './map/search.ts';
import { coverageImage, cropToRadius } from './map/overlay.ts';
import { coverageContours } from './map/contours.ts';
import { canShareFiles, exportGeoJSON, exportKml, exportPngWorldFile, postCoverageToBridge, shareGeoJSON } from './map/export.ts';
import type { WasmCoverageEngine } from './engine/WasmCoverageEngine.ts';
import type { CoverageProgress } from './engine/CoverageEngine.ts';
import { toEngineParams, type CoverageRequest, METERS_PER_FOOT, MAX_RADIUS_METERS } from './engine/params.ts';
import { analyzeLink, linkColor, type LinkAnalysis } from './engine/link.ts';
import type { LinkProfilePoint } from './engine/core.ts';
import { firstUltraOffer, loadParams, mergeParams, saveParams } from './persist.ts';
import {
  decodeSharedHash,
  decodeSharedQuery,
  sharedRunRequested,
  buildShareUrl,
  clearSharedHash,
  clearSharedQuery,
} from './permalink.ts';
import { coverageStats, levelAt } from './coverageStats.ts';
import { TerrainService } from './terrain/TerrainService.ts';
import {
  deleteUltraJob,
  fetchUltraProfile,
  fetchUltraSignal,
  probeUltraElevation,
  runUltraBackend,
  SURFACE_MODES,
  ultraBaseUrl,
  ultraExportUrl,
  ultraTileSource,
  type MeasurementComparison,
  type NetworkMode,
  type UltraElevationProbe,
} from './ultraBackend.ts';

// Module-level singletons: workers, terrain cache, and map handles outlive
// store hot-reloads and never need to be reactive.
let engine: WasmCoverageEngine | undefined;
let terrain: TerrainService | undefined;
let abortController: AbortController | undefined;
let map: maplibregl.Map | undefined;
let currentMarker: maplibregl.Marker | undefined;
let probeAbort: AbortController | undefined;
let probeTimer: ReturnType<typeof setTimeout> | undefined;
let lastProbedCoords: { lat: number; lon: number } | null = null;
const siteMarkers = new Map<string, maplibregl.Marker>();
// Active only while "place on map" is armed.
let placeEscHandler: ((e: KeyboardEvent) => void) | undefined;
let placeClickHandler: ((e: maplibregl.MapMouseEvent) => void) | undefined;
// Point-to-point link mode (#14): target marker, arming handlers, in-flight run.
let targetMarker: maplibregl.Marker | undefined;
let linkEscHandler: ((e: KeyboardEvent) => void) | undefined;
let linkClickHandler: ((e: maplibregl.MapMouseEvent) => void) | undefined;
let linkAbort: AbortController | undefined;
const LINK_LINE_ID = 'mt-p2p-link';
let linkDot: maplibregl.Marker | undefined;
let mapClickTimer: ReturnType<typeof setTimeout> | undefined;
// Level under the mouse.
let hoverNext: { lat: number; lon: number } | undefined;
let hoverBusy = false;
let hoverGone = false;
// Measure/ruler tool (#15).
let measureControl: MeasureControl | undefined;
let measureClickHandler: ((e: maplibregl.MapMouseEvent) => void) | undefined;
let measureEscHandler: ((e: KeyboardEvent) => void) | undefined;
let measureA: { lat: number; lon: number } | null = null;
const MEASURE_SRC = 'mt-measure';
const NETWORK_ID = 'coverage-network';
const SURVEY_ID = 'mt-survey';

/** Wrap a longitude into [-180, 180). */
function wrapLon(lon: number): number {
  return ((((lon + 180) % 360) + 360) % 360) - 180;
}

/** The site heard best at a point; the nearest one if none reaches it. */
function strongest(levels: { site: Site; dbm: number | null }[], to?: { lat: number; lon: number }) {
  const heard = levels.filter((l) => l.dbm !== null);
  if (heard.length) return heard.reduce((a, b) => (b.dbm! > a.dbm! ? b : a));
  const km = ({ site }: { site: Site }) =>
    to ? haversineKm(site.params.transmitter.tx_lat, site.params.transmitter.tx_lon, to.lat, to.lon) : 0;
  return levels.reduce((a, b) => (km(b) < km(a) ? b : a));
}

/** Great-circle distance in km (for sizing the link's terrain region). */
function haversineKm(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const R = 6371;
  const toRad = (d: number) => (d * Math.PI) / 180;
  const dLat = toRad(lat2 - lat1);
  const dLon = toRad(lon2 - lon1);
  const a =
    Math.sin(dLat / 2) ** 2 +
    Math.cos(toRad(lat1)) * Math.cos(toRad(lat2)) * Math.sin(dLon / 2) ** 2;
  return 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
}

/** Initial great-circle bearing from A to B, degrees (0 = north, clockwise). */
function bearingDeg(lat1: number, lon1: number, lat2: number, lon2: number): number {
  const toRad = (d: number) => (d * Math.PI) / 180;
  const φ1 = toRad(lat1);
  const φ2 = toRad(lat2);
  const Δλ = toRad(lon2 - lon1);
  const y = Math.sin(Δλ) * Math.cos(φ2);
  const x = Math.cos(φ1) * Math.sin(φ2) - Math.sin(φ1) * Math.cos(φ2) * Math.cos(Δλ);
  return ((Math.atan2(y, x) * 180) / Math.PI + 360) % 360;
}

// Lazily import the WASM engine so it (and the wasm glue) stays out of the
// initial bundle — it's only needed once the user runs a simulation, link, or
// highpoint search (#16, code-split).
async function getEngine(): Promise<WasmCoverageEngine> {
  if (!engine) {
    const { WasmCoverageEngine } = await import('./engine/WasmCoverageEngine.ts');
    engine = new WasmCoverageEngine();
  }
  return engine;
}

function getTerrain(): TerrainService {
  terrain ??= new TerrainService();
  return terrain;
}

/** Map: backend per-cell source labels to short human-readable labels. */
const SOURCE_LABEL: Record<string, string> = {
  dtm_plus_mdsn_e025: 'LiDAR',
  dtm_plus_mdsn_v025: 'veg',
  dtm_plus_mds05: '5 m',
  world_30m: 'world 30 m',
  dtm_only: 'DTM',
  unknown: '?',
};

function formatSourceCounts(counts: Record<string, number>): string {
  const total = Object.values(counts).reduce((a, b) => a + b, 0);
  if (total === 0) return '—';
  const parts: string[] = [];
  for (const [key, value] of Object.entries(counts)) {
    if (value === 0) continue;
    const pct = Math.round((value / total) * 100);
    const label = SOURCE_LABEL[key] ?? key;
    parts.push(`${pct}% ${label}`);
  }
  return parts.join(' · ');
}

function surfaceLabel(mode: string): string {
  return SURFACE_MODES.find((m) => m.value === mode)?.label ?? mode;
}

/** Map popup DOM for a simulated site: parameters + georeferenced export
 * buttons (#64). Built as a DOM element so the export buttons can be wired
 * directly. */
function buildSitePopup(site: Site): HTMLElement {
  const t = site.params.transmitter;
  const s = site.stats;
  const km2 = s.areaKm2 >= 100 ? String(Math.round(s.areaKm2)) : s.areaKm2.toFixed(1);
  const esc = (s: string) => s.replace(/[&<>"]/g, (c) =>
    ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c] as string));
  const el = document.createElement('div');
  el.className = 'mt-popup';
  el.innerHTML = `
    <div class="mt-popup-title">${esc(t.name)}</div>
    <div class="mt-popup-row"><span>Frequency</span><span>${t.tx_freq} MHz</span></div>
    <div class="mt-popup-row"><span>Power</span><span>${t.tx_power} W</span></div>
    <div class="mt-popup-row"><span>Antenna height</span><span>${t.tx_height} m</span></div>
    <div class="mt-popup-row"><span>Plot radius</span><span>${site.params.simulation.simulation_extent} km</span></div>
    <div class="mt-popup-row"><span>Coverage (≥ ${s.thresholdDbm} dBm)</span><span>${km2} km²</span></div>
    <div class="mt-popup-row"><span>Max usable range</span><span>${s.maxRangeKm.toFixed(1)} km</span></div>
    <div class="mt-popup-row"><span>Disk covered</span><span>${Math.round(s.coveredFraction * 100)}%</span></div>${site.ultra ? `<div class="mt-popup-row"><span>Surface</span><span>${esc(surfaceLabel(site.ultra.surfaceMode))}${site.ultra.roughTerrain ? ' + rough terrain' : ''}</span></div><div class="mt-popup-row"><span>Height data</span><span>${formatSourceCounts(site.ultra.sourceCounts)}</span></div>` : ''}
    <div class="mt-popup-export">
      <span>Export</span>
      <button type="button" data-fmt="geojson">GeoJSON</button>
      <button type="button" data-fmt="png">PNG</button>
      <button type="button" data-fmt="kml">KML</button>
      ${canShareFiles() ? '<button type="button" data-fmt="share">Send to App</button>' : ''}
    </div>`;
  el.querySelectorAll<HTMLButtonElement>('button[data-fmt]').forEach((b) =>
    b.addEventListener('click', () => {
      const fmt = b.dataset.fmt;
      if (fmt === 'geojson') exportGeoJSON(site);
      else if (fmt === 'png') void exportPngWorldFile(site);
      else if (fmt === 'kml') void exportKml(site);
      else if (fmt === 'share') void shareGeoJSON(site);
    })
  );
  if (site.ultra) {
    const link = document.createElement('a');
    link.href = ultraExportUrl(site.ultra, site.params.display, site.params.receiver.rx_sensitivity);
    link.textContent = 'Full detail (GIS)';
    link.title = 'Zip with a georeferenced PNG at the original resolution';
    el.querySelector('.mt-popup-export')?.appendChild(link);
  }
  return el;
}

/** The legacy /predict payload shape, now consumed locally. */
function buildCoverageRequest(p: SplatParams): CoverageRequest {
  return {
    lat: p.transmitter.tx_lat,
    lon: p.transmitter.tx_lon,
    tx_height: p.transmitter.tx_height,
    tx_power: 10 * Math.log10(p.transmitter.tx_power) + 30, // W -> dBm
    tx_gain: p.transmitter.tx_gain,
    system_loss: p.receiver.rx_loss,
    frequency_mhz: p.transmitter.tx_freq,
    rx_height: p.receiver.rx_height,
    clutter_height: p.environment.clutter_height,
    ground_dielectric: p.environment.ground_dielectric,
    ground_conductivity: p.environment.ground_conductivity,
    atmosphere_bending: p.environment.atmosphere_bending,
    radio_climate: p.environment.radio_climate,
    polarization: p.environment.polarization,
    radius: p.simulation.simulation_extent * 1000, // km -> m
    situation_fraction: p.simulation.situation_fraction,
    time_fraction: p.simulation.time_fraction,
    high_resolution: p.simulation.high_resolution,
  };
}

/** Fresh factory-default site parameters (new object each call so callers
 * never share nested references; the site name is randomized per call). */
function defaultParams(): SplatParams {
  return {
    transmitter: {
      name: randanimalSync(),
      tx_lat: 40.41696,
      tx_lon: -3.703508,
      tx_power: 0.15,
      tx_freq: 869.525,
      tx_height: 2.0,
      tx_gain: 3.0,
    },
    receiver: { rx_sensitivity: -127.0, rx_height: 1.0, rx_gain: 3.0, rx_loss: 2.0 },
    environment: {
      radio_climate: 'continental_temperate',
      polarization: 'vertical',
      clutter_height: 0.5,
      ground_dielectric: 15.0,
      ground_conductivity: 0.005,
      atmosphere_bending: 301.0,
    },
    simulation: {
      situation_fraction: 95.0,
      time_fraction: 95.0,
      simulation_extent: 30.0,
      high_resolution: true,
      ultra_backend: false,
      ultra_backend_url: defaultUltraBackendUrl(),
      ultra_surface_mode: 'lod_dtm_plus_buildings',
      ultra_rough_terrain: false,
      ultra_calibration_db: 0,
    },
    display: { color_scale: 'plasma', min_dbm: -127.0, max_dbm: -80.0, overlay_transparency: 50 },
  };
}

/** Initial params: a shared permalink (#9) wins over the persisted params
 * (#12), which win over the factory defaults. */
function initialParams(): SplatParams {
  const d = defaultParams();
  const cfg = decodeSharedHash();
  const query = decodeSharedQuery();
  // An explicit deep link — a shared #cfg permalink (#9) or the flat ?lat=&lon=…
  // app hand-off — wins over persisted params (#12); cfg is the base and the
  // query overrides it, so `#cfg=…` and `?lat=…` can be combined.
  if (cfg || query) {
    let p = cfg ? mergeParams(d, cfg) : d;
    if (query) p = mergeParams(p, query);
    return p;
  }
  return loadParams(d);
}

const useStore = defineStore('store', {
  state() {
    return {
      localSites: [] as Site[], //useLocalStorage('localSites', ),
      simulationState: 'idle',
      progress: null as CoverageProgress | null,
      errorMessage: '' as string,
      /** True while "place on map" is armed (drives crosshair + hint). */
      placingMode: false,
      /** Live, global render style for every coverage overlay. */
      overlayStyle: 'heatmap' as 'heatmap' | 'contours',
      /** Point-to-point link mode (#14). */
      linkTarget: null as { lat: number; lon: number } | null,
      linkAnalysis: null as LinkAnalysis | null,
      /** Node the link starts at. */
      linkFrom: null as { lat: number; lon: number; name: string } | null,
      /** The profile comes from the measured surface, buildings included. */
      linkMeasured: false,
      /** Best level under the mouse; null when there is nothing to read. */
      hover: null as { site: Site; dbm: number | null } | null,
      linkState: 'idle' as 'idle' | 'placing' | 'computing' | 'done' | 'error',
      linkError: '' as string,
      /** Find-highpoint (#39) status. */
      highpointBusy: false,
      highpointMessage: '' as string,
      // Restore from a shared link (#9) or the last-used params (#12).
      splatParams: initialParams(),
      /** App hand-off: run coverage as soon as the map is ready (#cfg/?run=1).
       * Captured at store creation, before consumeSharedLink() clears the URL. */
      autoRun: sharedRunRequested(),
      /** Transient "Copied!" feedback for the share button (#9). */
      shareCopied: false,
      /** Measure/ruler tool (#15). */
      measureMode: false,
      measureResult: null as { distanceKm: number; bearingDeg: number } | null,
      /** Joint view of all visible ultra sites; 'off' draws them separately. */
      networkMode: 'off' as NetworkMode,
      /** Real-time elevation probe for the current transmitter position (#Option B). */
      elevationProbe: null as UltraElevationProbe | null,
      elevationProbeLoading: false,
    }
  },
  actions: {
    /** Non-reactive map handle for components (markers, click handlers). */
    getMap(): maplibregl.Map | undefined {
      return map;
    },
    setTxCoords(lat: number, lon: number) {
      this.splatParams.transmitter.tx_lat = lat;
      this.splatParams.transmitter.tx_lon = lon;
      this.fetchElevationProbe(lat, lon);
    },
    updateMarkerTooltip() {
      if (!currentMarker) return;
      const el = currentMarker.getElement();
      const tip = el.querySelector<HTMLElement>('.mt-pin-tooltip');
      if (!tip) return;
      if (this.elevationProbeLoading) {
        tip.style.display = 'block';
        tip.className = 'mt-pin-tooltip mt-pin-tooltip-loading';
        tip.textContent = 'Midiendo cota…';
        return;
      }
      const probe = this.elevationProbe;
      if (!probe || !probe.available) {
        tip.style.display = 'none';
        return;
      }
      tip.style.display = 'block';
      if ((probe.structure_m ?? 0) > 0.5) {
        tip.className = 'mt-pin-tooltip mt-pin-tooltip-structure';
        tip.innerHTML = `🏢 ${probe.surface_m}m <span style="opacity:0.85;font-size:9px">(+${probe.structure_m}m)</span>`;
      } else {
        tip.className = 'mt-pin-tooltip mt-pin-tooltip-ground';
        tip.textContent = `📍 ${probe.surface_m}m s.n.m.`;
      }
    },
    async fetchElevationProbe(lat: number, lon: number) {
      if (probeTimer) {
        clearTimeout(probeTimer);
        probeTimer = undefined;
      }
      if (
        lastProbedCoords &&
        Math.abs(lastProbedCoords.lat - lat) < 1e-6 &&
        Math.abs(lastProbedCoords.lon - lon) < 1e-6 &&
        this.elevationProbe &&
        this.elevationProbe.available
      ) {
        this.elevationProbeLoading = false;
        this.updateMarkerTooltip();
        return;
      }

      if (probeAbort) {
        probeAbort.abort();
        probeAbort = undefined;
      }
      const ac = new AbortController();
      probeAbort = ac;
      this.elevationProbeLoading = true;
      this.updateMarkerTooltip();

      try {
        const res = await probeUltraElevation(ultraBaseUrl(this.splatParams), lat, lon, ac.signal);
        if (ac.signal.aborted) return;
        this.elevationProbe = res;
        if (res.available && firstUltraOffer()) this.splatParams.simulation.ultra_backend = true;
        lastProbedCoords = { lat, lon };
      } catch (err: any) {
        if (ac.signal.aborted) return;
        console.warn('[Elevation probe failed]:', err);
        this.elevationProbe = { available: false, lat, lon, error: err?.message || 'Error al consultar cota' };
      } finally {
        if (!ac.signal.aborted) {
          this.elevationProbeLoading = false;
          this.updateMarkerTooltip();
        }
      }
    },
    fetchElevationProbeDebounced(lat: number, lon: number) {
      if (probeTimer) clearTimeout(probeTimer);
      this.elevationProbeLoading = true;
      this.updateMarkerTooltip();
      probeTimer = setTimeout(() => {
        this.fetchElevationProbe(lat, lon);
      }, 250);
    },
    /** Place or move the draggable draft transmitter marker. */
    setDraftMarker(lat: number, lon: number) {
      if (!map) return;
      if (currentMarker) {
        currentMarker.setLngLat([lon, lat]);
        this.updateMarkerTooltip();
        return;
      }
      currentMarker = new maplibregl.Marker({
        element: draftPinElement(),
        anchor: 'bottom',
        draggable: true,
      })
        .setLngLat([lon, lat])
        .addTo(map);
      // Visual feedback while dragging; probe only fires on dragend
      currentMarker.on('dragstart', () => {
        this.elevationProbeLoading = true;
        this.updateMarkerTooltip();
      });
      currentMarker.on('drag', () => {
        this.elevationProbeLoading = true;
        this.updateMarkerTooltip();
      });
      currentMarker.on('dragend', () => {
        const ll = currentMarker!.getLngLat();
        const lng = wrapLon(ll.lng);
        const newLat = Number(ll.lat.toFixed(6));
        const newLon = Number(lng.toFixed(6));
        this.setTxCoords(newLat, newLon);
      });
      this.updateMarkerTooltip();
    },
    clearDraftMarker() {
      currentMarker?.remove();
      currentMarker = undefined;
    },
    /** Arm (or disarm) click-to-place mode: crosshair + Esc to cancel. */
    beginPlaceOnMap() {
      if (!map) return;
      if (this.placingMode) {
        this.cancelPlaceOnMap();
        return;
      }
      this.placingMode = true;
      map.getCanvas().style.cursor = 'crosshair';
      placeClickHandler = (e: maplibregl.MapMouseEvent) => {
        const lng = ((((e.lngLat.lng + 180) % 360) + 360) % 360) - 180;
        this.setTxCoords(Number(e.lngLat.lat.toFixed(6)), Number(lng.toFixed(6)));
        this.setDraftMarker(e.lngLat.lat, lng);
        this.cancelPlaceOnMap();
      };
      map.on('click', placeClickHandler);
      placeEscHandler = (ev: KeyboardEvent) => {
        if (ev.key === 'Escape') this.cancelPlaceOnMap();
      };
      window.addEventListener('keydown', placeEscHandler);
    },
    cancelPlaceOnMap() {
      this.placingMode = false;
      if (map) map.getCanvas().style.cursor = '';
      if (placeClickHandler) {
        map?.off('click', placeClickHandler);
        placeClickHandler = undefined;
      }
      if (placeEscHandler) {
        window.removeEventListener('keydown', placeEscHandler);
        placeEscHandler = undefined;
      }
    },

    /* ---- Point-to-point link mode (#14) ---- */
    /** Arm click-to-place for the link target (crosshair + Esc to cancel). */
    beginPlaceTarget() {
      if (!map) return;
      if (this.linkState === 'placing') {
        this.cancelPlaceTarget();
        return;
      }
      this.cancelPlaceOnMap(); // never arm both at once
      this.linkState = 'placing';
      map.getCanvas().style.cursor = 'crosshair';
      linkClickHandler = (e: maplibregl.MapMouseEvent) => {
        const lon = wrapLon(e.lngLat.lng);
        this.cancelPlaceTarget();
        this.setLinkTarget(Number(e.lngLat.lat.toFixed(6)), Number(lon.toFixed(6)));
      };
      map.on('click', linkClickHandler);
      linkEscHandler = (ev: KeyboardEvent) => {
        if (ev.key === 'Escape') this.cancelPlaceTarget();
      };
      window.addEventListener('keydown', linkEscHandler);
    },
    cancelPlaceTarget() {
      if (this.linkState === 'placing')
        this.linkState = this.linkAnalysis ? 'done' : 'idle';
      if (map) map.getCanvas().style.cursor = '';
      if (linkClickHandler) {
        map?.off('click', linkClickHandler);
        linkClickHandler = undefined;
      }
      if (linkEscHandler) {
        window.removeEventListener('keydown', linkEscHandler);
        linkEscHandler = undefined;
      }
    },
    /** Level of every visible site at a point (dBm, null = out of its range). */
    async siteLevels(lat: number, lon: number, signal?: AbortSignal): Promise<{ site: Site; dbm: number | null }[]> {
      const sites = this.localSites.filter((s: Site) => s.visible !== false) as Site[];
      const byServer = new Map<string, UltraSite[]>();
      for (const { ultra } of sites) if (ultra) byServer.set(ultra.baseUrl, [...(byServer.get(ultra.baseUrl) ?? []), ultra]);
      const levels: Record<string, number | null> = {};
      await Promise.all(
        [...byServer.values()].map(async (group) => Object.assign(levels, await fetchUltraSignal(group, lat, lon, signal)))
      );
      return sites.map((site) => ({
        site,
        dbm: site.ultra ? (levels[site.ultra.jobId] ?? null) : levelAt(site.result, lat, lon),
      }));
    },
    /** Show the level under the mouse. One request at a time: while one is on
     * its way only the latest position is remembered. */
    async hoverAt(lat: number, lon: number) {
      hoverNext = { lat, lon };
      if (hoverBusy) return;
      hoverBusy = true;
      try {
        while (hoverNext) {
          const at: { lat: number; lon: number } = hoverNext;
          hoverNext = undefined;
          const levels = await this.siteLevels(at.lat, at.lon);
          if (hoverGone) break;
          this.hover = levels.length ? strongest(levels) : null;
        }
      } catch {
        this.hover = null; // the server is away or no longer has the result
      } finally {
        hoverBusy = false;
      }
    },
    /** Set or move the link target, then (re)compute the link. */
    setLinkTarget(lat: number, lon: number) {
      this.linkTarget = { lat, lon };
      void this.computeLink();
    },
    /** Profile and level from the node that is heard best at the target. */
    async computeLink() {
      const to = this.linkTarget;
      if (!to) return;
      linkAbort?.abort();
      linkAbort = new AbortController();
      const signal = linkAbort.signal;
      this.linkState = 'computing';
      this.linkError = '';
      this.linkAnalysis = null;
      try {
        const levels = await this.siteLevels(to.lat, to.lon, signal);
        if (signal.aborted) return;
        // Without any simulation the link starts at the pin being placed.
        const best = levels.length ? strongest(levels, to) : null;
        const params: SplatParams = cloneObject(best ? best.site.params : this.splatParams);
        const { transmitter: tx, receiver: rx } = params;
        const measured = best ? Boolean(best.site.ultra) : params.simulation.ultra_backend;
        this.linkFrom = { lat: tx.tx_lat, lon: tx.tx_lon, name: best ? tx.name : 'New position' };
        this.linkMeasured = measured;
        this.drawLink();

        let profile: LinkProfilePoint[];
        let dbm = best?.dbm ?? NaN;
        if (measured) {
          const radiusKm = best ? Number(params.simulation.simulation_extent) : undefined;
          profile = await fetchUltraProfile(params, to, radiusKm, signal);
          dbm -= rx.rx_gain; // already counted by the server, and again below
        } else {
          const request = buildCoverageRequest(params);
          // The engine region is a disk around the TX; widen the radius so it
          // reaches the target (plus margin), capped at the terrain-data limit.
          const distKm = haversineKm(request.lat, request.lon, to.lat, to.lon);
          request.radius = Math.min(MAX_RADIUS_METERS, (distKm * 1.2 + 2) * 1000);
          request.high_resolution = false; // a single path doesn't need HD pages
          const target = { ...to, altFeet: rx.rx_height / METERS_PER_FOOT };
          const link = await (await getEngine()).runLink(toEngineParams(request), target, { terrain: getTerrain(), signal });
          ({ profile, dbm } = link);
        }
        if (signal.aborted) return;
        this.linkAnalysis = analyzeLink({
          profile,
          txHeightM: tx.tx_height,
          rxHeightM: rx.rx_height,
          frequencyMhz: tx.tx_freq,
          dbm,
          rxGainDbi: rx.rx_gain,
          rxSensitivityDbm: rx.rx_sensitivity,
        });
        this.linkState = 'done';
        this.drawLink(); // recolor the line by viability
      } catch (error) {
        if (signal.aborted) return;
        this.linkError = error instanceof Error ? error.message : String(error);
        this.linkState = 'error';
      }
    },
    /** Mark a place along the link (0 = node, 1 = target) on the map. */
    markOnLink(t: number | null) {
      if (t === null || !map || !this.linkFrom || !this.linkTarget) {
        linkDot?.remove();
        return;
      }
      const { linkFrom: a, linkTarget: b } = this;
      if (!linkDot) {
        const element = document.createElement('div');
        element.className = 'mt-link-dot';
        linkDot = new maplibregl.Marker({ element });
      }
      linkDot.setLngLat([a.lon + (b.lon - a.lon) * t, a.lat + (b.lat - a.lat) * t]).addTo(map);
    },
    clearLink() {
      linkAbort?.abort();
      this.cancelPlaceTarget();
      this.linkTarget = null;
      this.linkFrom = null;
      this.linkAnalysis = null;
      this.markOnLink(null);
      this.linkState = 'idle';
      this.linkError = '';
      targetMarker?.remove();
      targetMarker = undefined;
      if (map?.getLayer(LINK_LINE_ID)) map.removeLayer(LINK_LINE_ID);
      if (map?.getSource(LINK_LINE_ID)) map.removeSource(LINK_LINE_ID);
    },
    /** Draw or update the target marker and the TX->target line. */
    drawLink() {
      if (!map || !this.linkTarget || !this.linkFrom) return;
      const from = this.linkFrom;
      const tgt = this.linkTarget;
      if (targetMarker) {
        targetMarker.setLngLat([tgt.lon, tgt.lat]);
      } else {
        targetMarker = new maplibregl.Marker({ element: targetPinElement(), anchor: 'bottom', draggable: true })
          .setLngLat([tgt.lon, tgt.lat])
          .addTo(map);
        targetMarker.on('dragend', () => {
          const ll = targetMarker!.getLngLat();
          this.setLinkTarget(Number(ll.lat.toFixed(6)), Number(wrapLon(ll.lng).toFixed(6)));
        });
      }
      const a = this.linkAnalysis;
      const color = linkColor(a);
      const geojson = {
        type: 'Feature' as const,
        geometry: {
          type: 'LineString' as const,
          coordinates: [
            [from.lon, from.lat],
            [tgt.lon, tgt.lat],
          ],
        },
        properties: {},
      };
      const draw = () => {
        if (!map) return;
        const src = map.getSource(LINK_LINE_ID) as maplibregl.GeoJSONSource | undefined;
        if (src) {
          src.setData(geojson);
          map.setPaintProperty(LINK_LINE_ID, 'line-color', color);
        } else {
          map.addSource(LINK_LINE_ID, { type: 'geojson', data: geojson });
          map.addLayer({
            id: LINK_LINE_ID,
            type: 'line',
            source: LINK_LINE_ID,
            layout: { 'line-cap': 'round' },
            paint: { 'line-color': color, 'line-width': 2.5, 'line-dasharray': [2, 1.5] },
          });
        }
      };
      // addSource/addLayer succeed once the style spec is parsed (even while
      // tiles stream and isStyleLoaded() is false); only the brief initial
      // load / a basemap switch can throw, so try now and retry on idle.
      try {
        draw();
      } catch {
        map.once('idle', () => {
          try {
            draw();
          } catch {
            /* ignore */
          }
        });
      }
    },

    /* ---- Find highpoint (#39) ---- */
    /** Move the transmitter to the highest terrain within radiusKm of it. */
    async findHighpoint(radiusKm = 1) {
      if (this.highpointBusy) return;
      this.highpointBusy = true;
      this.highpointMessage = '';
      const ac = new AbortController();
      try {
        const request = buildCoverageRequest(this.splatParams);
        const r = Math.max(0.2, Math.min(10, radiusKm));
        request.radius = r * 1000; // search disk = engine region
        request.high_resolution = false;
        const params = toEngineParams(request);
        const hp = await (await getEngine()).findHighpoint(params, r, {
          terrain: getTerrain(),
          signal: ac.signal,
        });
        const movedM = haversineKm(request.lat, request.lon, hp.lat, hp.lon) * 1000;
        if (movedM < 5) {
          this.highpointMessage = `Already at the local high point (${Math.round(hp.elevationM)} m).`;
        } else {
          this.setTxCoords(Number(hp.lat.toFixed(6)), Number(hp.lon.toFixed(6)));
          this.setDraftMarker(hp.lat, hp.lon);
          map?.flyTo({ center: [hp.lon, hp.lat] });
          this.highpointMessage = `Moved ${Math.round(movedM)} m to a ${Math.round(hp.elevationM)} m high point.`;
        }
      } catch (error) {
        this.highpointMessage =
          error instanceof Error ? error.message : String(error);
      } finally {
        this.highpointBusy = false;
      }
    },

    /* ---- Shareable permalink (#9) ---- */
    /** Copy a link encoding the current parameters to the clipboard. */
    async copyShareLink() {
      const url = buildShareUrl(this.splatParams);
      try {
        await navigator.clipboard.writeText(url);
        this.shareCopied = true;
        setTimeout(() => {
          this.shareCopied = false;
        }, 2000);
      } catch {
        // Clipboard unavailable (e.g. insecure context): show the URL instead.
        window.prompt('Copy this link:', url);
      }
      return url;
    },
    /** If the page opened from a shared link, persist those params and drop the
     * hash so later edits aren't overridden by the link on the next reload. */
    consumeSharedLink() {
      if (decodeSharedHash() || decodeSharedQuery()) {
        saveParams(this.splatParams);
        clearSharedHash();
        clearSharedQuery();
      }
    },

    /* ---- Measure / ruler tool (#15) ---- */
    toggleMeasure() {
      if (this.measureMode) {
        this.endMeasure();
        return;
      }
      this.cancelPlaceOnMap();
      this.cancelPlaceTarget();
      this.measureMode = true;
      this.measureResult = null;
      measureA = null;
      measureControl?.setActive(true);
      if (map) map.getCanvas().style.cursor = 'crosshair';
      measureClickHandler = (e: maplibregl.MapMouseEvent) => {
        const lat = e.lngLat.lat;
        const lon = wrapLon(e.lngLat.lng);
        if (!measureA) {
          measureA = { lat, lon };
          this.measureResult = null;
          this.drawMeasure(measureA, null);
        } else {
          const b = { lat, lon };
          this.measureResult = {
            distanceKm: haversineKm(measureA.lat, measureA.lon, b.lat, b.lon),
            bearingDeg: bearingDeg(measureA.lat, measureA.lon, b.lat, b.lon),
          };
          this.drawMeasure(measureA, b);
          measureA = null; // next click starts a new measurement
        }
      };
      map?.on('click', measureClickHandler);
      measureEscHandler = (ev: KeyboardEvent) => {
        if (ev.key === 'Escape') this.endMeasure();
      };
      window.addEventListener('keydown', measureEscHandler);
    },
    endMeasure() {
      this.measureMode = false;
      this.measureResult = null;
      measureA = null;
      measureControl?.setActive(false);
      if (map) map.getCanvas().style.cursor = '';
      if (measureClickHandler) {
        map?.off('click', measureClickHandler);
        measureClickHandler = undefined;
      }
      if (measureEscHandler) {
        window.removeEventListener('keydown', measureEscHandler);
        measureEscHandler = undefined;
      }
      if (map?.getLayer(`${MEASURE_SRC}-line`)) map.removeLayer(`${MEASURE_SRC}-line`);
      if (map?.getLayer(`${MEASURE_SRC}-pts`)) map.removeLayer(`${MEASURE_SRC}-pts`);
      if (map?.getSource(MEASURE_SRC)) map.removeSource(MEASURE_SRC);
    },
    drawMeasure(a: { lat: number; lon: number } | null, b: { lat: number; lon: number } | null) {
      if (!map) return;
      const features: GeoJSON.Feature[] = [];
      if (a) features.push({ type: 'Feature', geometry: { type: 'Point', coordinates: [a.lon, a.lat] }, properties: {} });
      if (b) features.push({ type: 'Feature', geometry: { type: 'Point', coordinates: [b.lon, b.lat] }, properties: {} });
      if (a && b)
        features.push({
          type: 'Feature',
          geometry: { type: 'LineString', coordinates: [[a.lon, a.lat], [b.lon, b.lat]] },
          properties: {},
        });
      const fc: GeoJSON.FeatureCollection = { type: 'FeatureCollection', features };
      const draw = () => {
        if (!map) return;
        const src = map.getSource(MEASURE_SRC) as maplibregl.GeoJSONSource | undefined;
        if (src) {
          src.setData(fc);
          return;
        }
        map.addSource(MEASURE_SRC, { type: 'geojson', data: fc });
        map.addLayer({
          id: `${MEASURE_SRC}-line`,
          type: 'line',
          source: MEASURE_SRC,
          filter: ['==', ['geometry-type'], 'LineString'],
          layout: { 'line-cap': 'round' },
          paint: { 'line-color': '#67ea94', 'line-width': 2.5, 'line-dasharray': [2, 1.5] },
        });
        map.addLayer({
          id: `${MEASURE_SRC}-pts`,
          type: 'circle',
          source: MEASURE_SRC,
          filter: ['==', ['geometry-type'], 'Point'],
          paint: {
            'circle-radius': 4,
            'circle-color': '#67ea94',
            'circle-stroke-color': '#0f1017',
            'circle-stroke-width': 2,
          },
        });
      };
      // addSource/addLayer succeed once the style spec is parsed (even while
      // tiles stream and isStyleLoaded() is false); only the brief initial
      // load / a basemap switch can throw, so try now and retry on idle.
      try {
        draw();
      } catch {
        map.once('idle', () => {
          try {
            draw();
          } catch {
            /* ignore */
          }
        });
      }
    },

    removeSite(index: number) {
      const [removed] = this.localSites.splice(index, 1)
      if (removed) {
        siteMarkers.get(removed.id)?.remove();
        siteMarkers.delete(removed.id);
        this.hover = null;
        if (this.linkTarget) this.clearLink();
        this.syncOverlays();
        // Identical runs share one result on the server.
        const { ultra } = removed;
        if (ultra && !this.localSites.some((s: Site) => s.ultra?.jobId === ultra.jobId)) deleteUltraJob(ultra);
      }
    },
    /** Show/hide one site's overlay + marker (#61). */
    toggleSiteVisibility(index: number) {
      const site = this.localSites[index];
      if (!site) return;
      site.visible = !site.visible;
      const el = siteMarkers.get(site.id)?.getElement();
      if (el) el.style.display = site.visible ? '' : 'none';
      this.syncOverlays();
    },
    /** Remove every coverage layer and source. */
    removeOverlays() {
      if (!map) return;
      const style = map.getStyle();
      for (const layer of style.layers) if (layer.id.startsWith('coverage-')) map.removeLayer(layer.id);
      for (const id of Object.keys(style.sources)) if (id.startsWith('coverage-')) map.removeSource(id);
    },
    /** Switch all overlays between the raster heatmap and vector contours. */
    setOverlayStyle(style: 'heatmap' | 'contours') {
      if (this.overlayStyle === style) return;
      this.overlayStyle = style;
      this.syncOverlays();
    },
    /** Live-apply the Display panel to every existing overlay without
     * recomputing (#1). The engine output is cached per site, so re-coloring
     * (and re-thresholding/opacity) is a pure re-render — instant even after a
     * slow HD run. Mirrors the panel onto each site so the list swatches and
     * the on-map legend stay in sync. */
    applyDisplayLive() {
      const d = this.splatParams.display;
      for (const site of this.localSites) Object.assign(site.params.display, d);
      this.syncOverlays();
    },
    /** (Re-)adds every site's overlay in the current style; safe after
     * style switches and idempotent. */
    syncOverlays() {
      if (!map) return;
      // addSource/addLayer throw if the style is mid-load (initial load, or
      // a basemap switch still settling). Defer until the map is idle.
      if (!map.isStyleLoaded()) {
        map.once('idle', () => this.syncOverlays());
        return;
      }
      this.removeOverlays();
      const addRaster = (id: string, source: maplibregl.SourceSpecification, opacity: number) => {
        map!.addSource(id, source);
        map!.addLayer({
          id,
          type: 'raster',
          source: id,
          paint: { 'raster-opacity': opacity, 'raster-resampling': 'nearest', 'raster-fade-duration': 0 },
        });
      };

      const visible = this.localSites.filter((s: Site) => s.visible !== false);
      const network = this.networkMode === 'off' ? [] : visible.flatMap((s: Site) => (s.ultra ? [s.ultra] : []));
      if (this.networkMode !== 'off' && network.length) {
        const d = this.splatParams.display;
        const source = ultraTileSource(network, d, this.splatParams.receiver.rx_sensitivity, this.networkMode);
        addRaster(NETWORK_ID, source, 1 - d.overlay_transparency / 100);
      }

      for (const site of visible) {
        if (site.ultra && network.length) continue;
        const id = `coverage-${site.id}`;
        const { display } = site.params;
        const sensitivity = site.params.receiver.rx_sensitivity;
        const opacity = 1 - display.overlay_transparency / 100;
        if (this.overlayStyle === 'contours') {
          const geojson = coverageContours(site.result, {
            colorScale: display.color_scale,
            minDbm: display.min_dbm,
            maxDbm: display.max_dbm,
            sensitivityDbm: sensitivity,
          });
          map.addSource(id, { type: 'geojson', data: geojson });
          // Features are ordered weakest→strongest, so the stronger bands
          // paint on top and the visible color is the highest level reached.
          map.addLayer({
            id,
            type: 'fill',
            source: id,
            paint: { 'fill-color': ['get', 'color'], 'fill-opacity': opacity },
          });
          map.addLayer({
            id: `${id}-line`,
            type: 'line',
            source: id,
            paint: { 'line-color': ['get', 'color'], 'line-width': 0.6, 'line-opacity': Math.min(1, opacity + 0.25) },
          });
        } else if (site.ultra) {
          addRaster(id, ultraTileSource([site.ultra], display, sensitivity), opacity);
        } else {
          const image = coverageImage(site.result, display, sensitivity);
          addRaster(id, { type: 'image', url: image.url, coordinates: image.coordinates }, 1);
        }
      }
      // Measured points stay readable above the coverage.
      if (map.getLayer(SURVEY_ID)) map.moveLayer(SURVEY_ID);
    },
    /** Draw measured points coloured by how far they are from the prediction. */
    showMeasurements(points: MeasurementComparison['points']) {
      if (!map) return;
      const data: GeoJSON.FeatureCollection = {
        type: 'FeatureCollection',
        features: points.map((p) => ({
          type: 'Feature',
          geometry: { type: 'Point', coordinates: [p.lon, p.lat] },
          properties: { error: p.error_db },
        })),
      };
      const source = map.getSource<maplibregl.GeoJSONSource>(SURVEY_ID);
      if (source) {
        source.setData(data);
        return;
      }
      if (!points.length) return;
      map.addSource(SURVEY_ID, { type: 'geojson', data });
      map.addLayer({
        id: SURVEY_ID,
        type: 'circle',
        source: SURVEY_ID,
        paint: {
          'circle-radius': 5,
          'circle-stroke-width': 1,
          'circle-stroke-color': '#ffffff',
          'circle-color': ['interpolate', ['linear'], ['get', 'error'], -20, '#c0392b', 0, '#f4f4f4', 20, '#2471a3'],
        },
      });
    },
    /** Move the transmitter pin (and the view, if it is out of sight). */
    placeTransmitter(lat: number, lon: number) {
      this.setTxCoords(lat, lon);
      this.setDraftMarker(lat, lon);
      if (map && !map.getBounds().contains([lon, lat])) map.easeTo({ center: [lon, lat] });
    },
    initMap() {
      map = new maplibregl.Map({
        container: 'map',
        // Start from an empty style and add the basemap in place (see
        // src/map/styles.ts for why setStyle-based switching is avoided).
        style: emptyStyle(),
        center: [this.splatParams.transmitter.tx_lon, this.splatParams.transmitter.tx_lat],
        zoom: 9,
        // Needed so the export control can read the WebGL canvas.
        canvasContextAttributes: { preserveDrawingBuffer: true },
        // Default attribution disabled; added explicitly below at bottom-left
        // (the right sidebar would otherwise cover a bottom-right control).
        attributionControl: false,
      });

      map.addControl(new SearchControl(), 'top-left');
      map.addControl(new maplibregl.NavigationControl({ showCompass: false }), 'bottom-left');
      map.addControl(new maplibregl.ScaleControl({ unit: 'metric' }), 'bottom-left');
      map.addControl(
        new maplibregl.GeolocateControl({
          positionOptions: { enableHighAccuracy: true },
          showUserLocation: true,
        }),
        'bottom-left'
      );
      map.addControl(new ExportControl(), 'bottom-left');
      measureControl = new MeasureControl(() => this.toggleMeasure());
      map.addControl(measureControl, 'bottom-left');
      map.addControl(
        new BasemapControl(Object.keys(BASEMAPS), DEFAULT_BASEMAP, (name) => {
          // Swap the basemap raster source/layers in place (keeps overlays,
          // markers, and the GL context intact).
          if (map) applyBasemap(map, name);
        }),
        'bottom-left'
      );
      // Compact (collapsed to an "i" that expands on click) so the required
      // per-basemap credits — e.g. Stamen Terrain needs four — don't crowd the
      // map. Bottom-left keeps it in the map's always-visible area, clear of
      // the right sidebar. Credits are already per-selected-basemap.
      map.addControl(new maplibregl.AttributionControl({ compact: true }), 'bottom-left');

      // Apply the default basemap and (re-)add overlays once the empty
      // style is ready.
      map.on('load', () => {
        if (!map) return;
        applyBasemap(map, DEFAULT_BASEMAP);
        this.syncOverlays();
        // App hand-off (#cfg/?run=1): compute coverage once the map is ready, so
        // the resulting overlay and site marker have somewhere to attach.
        if (this.autoRun) {
          this.autoRun = false;
          void this.runSimulation();
        }
      });

      // The level under the mouse is shown in the legend.
      map.on('mousemove', (e: maplibregl.MapMouseEvent) => {
        hoverGone = false;
        if (this.localSites.length) void this.hoverAt(e.lngLat.lat, wrapLon(e.lngLat.lng));
      });
      map.on('mouseout', () => {
        hoverGone = true;
        hoverNext = undefined;
        this.hover = null;
      });
      // A click draws the profile from the node to that point. It waits a
      // moment, because a double click is a zoom.
      map.on('click', (e: maplibregl.MapMouseEvent) => {
        clearTimeout(mapClickTimer);
        if (this.placingMode || this.measureMode || this.linkState === 'placing') return;
        if ((e.originalEvent.target as Element).closest('.maplibregl-marker, .maplibregl-popup')) return;
        const { lat, lng } = e.lngLat;
        mapClickTimer = setTimeout(
          () => this.setLinkTarget(Number(lat.toFixed(6)), Number(wrapLon(lng).toFixed(6))),
          250
        );
      });
      map.on('dblclick', () => clearTimeout(mapClickTimer));

      // The map can construct before the page has its final layout
      // (embedded webviews size the window late), leaving the GL canvas at
      // its pre-layout size. Track the container explicitly and fall back
      // to window resize for environments where ResizeObserver is quiet.
      const container = document.getElementById('map');
      if (container && typeof ResizeObserver !== 'undefined') {
        new ResizeObserver(() => map?.resize()).observe(container);
      }
      window.addEventListener('resize', () => map?.resize());
      map.once('load', () => map?.resize());

      this.setDraftMarker(
        this.splatParams.transmitter.tx_lat,
        this.splatParams.transmitter.tx_lon
      );
      this.fetchElevationProbe(
        this.splatParams.transmitter.tx_lat,
        this.splatParams.transmitter.tx_lon
      );
      // Site markers survive in-session navigation.
      for (const marker of siteMarkers.values()) marker.addTo(map);
    },
    focusSite(index: number) {
      const site = this.localSites[index];
      if (!site || !map) return;
      const { tx_lat, tx_lon } = site.params.transmitter;
      this.setTxCoords(tx_lat, tx_lon);
      this.setDraftMarker(tx_lat, tx_lon);
      map.flyTo({ center: [tx_lon, tx_lat], zoom: Math.max(map.getZoom(), 9) });
      const marker = siteMarkers.get(site.id);
      if (marker && !marker.getPopup()?.isOpen()) marker.togglePopup();
    },
    cancelSimulation() {
      abortController?.abort();
    },
    async runSimulation() {
      if (this.simulationState === 'running') {
        return;
      }
      console.log('Simulation running...');
      this.simulationState = 'running';
      this.errorMessage = '';
      this.progress = { phase: 'terrain', completed: 0, total: 1, fraction: 0 };
      abortController = new AbortController();

      try {
        const request = buildCoverageRequest(this.splatParams);
        // Correct meters -> feet conversion for the transmitter height.
        // (The legacy backend passed it through unconverted, so SPLAT!
        // consumed meters as feet; toEngineParams can replicate that with
        // legacyTxHeightAsFeet for comparisons.)
        const params = toEngineParams(request);
        console.log('Coverage request:', request);

        const siteParams = cloneObject(this.splatParams);
        const id = generateUUID();
        const options = {
          signal: abortController.signal,
          onProgress: (p: CoverageProgress) => {
            this.progress = p;
          },
        };
        let site: Site;
        if (siteParams.simulation.ultra_backend) {
          site = { id, params: siteParams, visible: true, ...(await runUltraBackend(siteParams, options)) };
        } else {
          const result = await (await getEngine()).run(params, { terrain: getTerrain(), ...options });
          console.log(
            `Computed ${result.stats.radials} radials over ${result.stats.pages} pages ` +
              `in ${(result.stats.elapsedMs / 1000).toFixed(1)}s using ${result.stats.workers} workers`
          );
          const cropped = cropToRadius(result, request.lat, request.lon, request.radius);
          const stats = coverageStats(cropped, request.lat, request.lon, siteParams.receiver.rx_sensitivity);
          site = { id, params: siteParams, visible: true, result: cropped, stats };
        }
        this.localSites.push(site);

        // The draft pin becomes a persistent, labeled site marker.
        this.cancelPlaceOnMap();
        this.clearDraftMarker();
        if (map) {
          const elevText = this.elevationProbe?.available
            ? ((this.elevationProbe.structure_m ?? 0) > 0.5
                ? `🏢 ${this.elevationProbe.surface_m}m`
                : `📍 ${this.elevationProbe.surface_m}m`)
            : undefined;
          const popup = new maplibregl.Popup({ closeButton: true, offset: 46 })
            .setDOMContent(buildSitePopup(site));
          const marker = new maplibregl.Marker({ element: sitePinElement(elevText), anchor: 'bottom', draggable: true })
            .setLngLat([request.lon, request.lat])
            .setPopup(popup)
            .addTo(map);
          // Dragging it picks a new position: the pin of this result goes back to
          // where it was computed and a new one stays where it was dropped.
          marker.on('dragend', () => {
            const { lat, lng } = marker.getLngLat();
            marker.setLngLat([request.lon, request.lat]);
            this.placeTransmitter(Number(lat.toFixed(6)), Number(wrapLon(lng).toFixed(6)));
          });
          siteMarkers.set(id, marker);
        }

        this.syncOverlays();
        this.simulationState = 'completed';
        // Headless/native hand-off (Android WebView): push the styled GeoJSON to
        // the injected bridge, before the name is randomized below, so it carries
        // the source site's name. No-op in a normal browser.
        postCoverageToBridge(site);
        this.splatParams.transmitter.name = randanimalSync();
      } catch (error) {
        if (error instanceof DOMException && error.name === 'AbortError') {
          console.log('Simulation cancelled');
          this.simulationState = 'idle';
        } else {
          console.error('Simulation error:', error);
          this.errorMessage = error instanceof Error ? error.message : String(error);
          this.simulationState = 'failed';
        }
      } finally {
        this.progress = null;
        abortController = undefined;
      }
    }
  }
});

export { useStore };
