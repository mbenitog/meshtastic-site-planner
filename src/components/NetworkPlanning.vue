<template>
  <div>
    <p v-if="!store.splatParams.simulation.ultra_backend && !sites.length" class="mt-hint">
      Turn on the 2.5 m backend under Simulation Options to combine nodes, search for repeater sites and compare with
      measurements.
    </p>
    <template v-else>
      <h4 class="mt-label">Joint coverage</h4>
      <p v-if="!sites.length" class="mt-hint">Simulate one or more nodes first.</p>
      <template v-else>
        <select v-model="store.networkMode" class="mt-input" aria-label="Joint coverage view" @change="store.syncOverlays()">
          <option value="off">Each node on its own</option>
          <option value="signal">Strongest signal of all nodes</option>
          <option value="count">How many nodes reach each point</option>
          <option value="gaps">Gaps: within range but not covered</option>
        </select>
        <div v-if="store.networkMode === 'count'" class="mt-2 flex flex-wrap gap-3 text-xs text-ink-muted">
          <span v-for="(c, i) in COUNT_COLORS" :key="c" class="flex items-center gap-1">
            <span class="size-3 rounded-sm" :style="{ background: c }"></span>{{ i + 1 }}{{ i === 4 ? '+' : '' }}
          </span>
        </div>
        <dl v-if="stats" class="mt-link-stats mt-2">
          <div><dt>Covered</dt><dd>{{ km2(stats.covered_km2) }}</dd></div>
          <div><dt>By 2 or more nodes</dt><dd>{{ km2(stats.redundant_km2) }}</dd></div>
          <div><dt>Gaps</dt><dd>{{ km2(stats.gap_km2) }}</dd></div>
          <div v-for="(n, i) in stats.nodes" :key="i">
            <dt>Only {{ names[i] }}</dt><dd>{{ km2(n.exclusive_km2) }}</dd>
          </div>
        </dl>
        <p v-if="statsError" class="mt-hint mt-2" role="alert">{{ statsError }}</p>
      </template>

      <h4 class="mt-label mt-5">Best site for a node</h4>
      <p class="mt-hint mb-2">
        Searches around the transmitter pin for the spot that adds the most coverage to the visible nodes, using the
        current radio settings and maximum range.
      </p>
      <div class="flex items-end gap-2">
        <div class="flex-1">
          <label for="search_radius" class="mt-label">Search within (km)</label>
          <input id="search_radius" v-model.number="searchRadius" type="number" min="0.1" max="15" step="0.1" class="mt-input" />
        </div>
        <button v-if="searchAbort" type="button" class="mt-btn mt-btn-secondary mt-btn-sm" @click="searchAbort.abort()">
          Cancel {{ searchPercent }}%
        </button>
        <button v-else type="button" class="mt-btn mt-btn-primary mt-btn-sm" @click="search">Search</button>
      </div>
      <p v-if="searchError" class="mt-hint mt-2" role="alert">{{ searchError }}</p>
      <ol v-if="found.length" class="mt-2 space-y-1.5">
        <li v-for="(s, i) in found" :key="`${s.lat},${s.lon}`">
          <button
            type="button"
            class="flex w-full items-center gap-2 rounded-lg border border-line bg-surface px-3 py-2 text-left text-sm text-ink hover:text-primary"
            title="Move the transmitter here"
            @click="store.placeTransmitter(s.lat, s.lon)"
          >
            <span class="font-semibold">{{ i + 1 }}</span>
            <span class="min-w-0 flex-1">
              +{{ km2(s.added_km2) }}
              <span class="block text-xs text-ink-muted">{{ km2(s.covered_km2) }} in total · {{ s.elevation_m }} m a.s.l.</span>
            </span>
          </button>
        </li>
      </ol>

      <template v-if="sites.length">
        <h4 class="mt-label mt-5">Compare with measurements</h4>
        <p class="mt-hint mb-2">
          CSV with latitude, longitude and RSSI or SNR, such as the app's range test export. Use only packets received
          directly from the node.
        </p>
        <select v-model="measuredId" class="mt-input" aria-label="Measured node">
          <option v-for="s in sites" :key="s.id" :value="s.id">{{ s.params.transmitter.name }}</option>
        </select>
        <input type="file" accept=".csv,text/csv,text/plain" class="mt-input mt-2" aria-label="Measurements file" @change="loadFile" />
        <p v-if="measureError" class="mt-hint mt-2" role="alert">{{ measureError }}</p>
        <template v-if="comparison">
          <dl class="mt-link-stats mt-2">
            <div><dt>Readings used</dt><dd>{{ comparison.used }} of {{ comparison.used + comparison.ignored }}</dd></div>
            <template v-if="comparison.used">
              <div><dt>Measured vs. predicted</dt><dd>{{ signed(comparison.bias_db) }} dB</dd></div>
              <div><dt>Typical error</dt><dd>{{ comparison.rmse_db }} dB</dd></div>
              <div><dt>Error once calibrated</dt><dd>{{ comparison.rmse_calibrated_db }} dB</dd></div>
            </template>
          </dl>
          <p v-if="comparison.used" class="mt-hint mt-2">On the map: blue is stronger than predicted, red weaker.</p>
          <div class="mt-2 flex gap-2">
            <button v-if="comparison.used" type="button" class="mt-btn mt-btn-primary mt-btn-sm flex-1" @click="calibrate">
              Use {{ signed(comparison.suggested_calibration_db) }} dB calibration
            </button>
            <button type="button" class="mt-btn mt-btn-secondary mt-btn-sm" @click="clearComparison">Clear</button>
          </div>
        </template>
      </template>
    </template>
  </div>
</template>

<script setup lang="ts">
import { computed, ref, shallowRef, watch } from 'vue';
import { useStore } from '../store.ts';
import { parseMeasurementsCsv } from '../measurements.ts';
import {
  compareMeasurements,
  fetchNetworkStats,
  findBestSites,
  type BestSite,
  type MeasurementComparison,
  type NetworkStats,
} from '../ultraBackend.ts';

/* Same order as COUNT_COLORS in backend/ultra/render.py. */
const COUNT_COLORS = ['#e69f00', '#56b4e9', '#009e73', '#0072b2', '#4b0082'];

const store = useStore();
const sites = computed(() => store.localSites.filter((s) => s.ultra));
const visible = computed(() => sites.value.filter((s) => s.visible));
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));
const km2 = (v: number) => `${v >= 100 ? Math.round(v) : v.toFixed(2)} km²`;
const signed = (v = 0) => `${v > 0 ? '+' : ''}${v}`;

const stats = ref<NetworkStats | null>(null);
const names = ref<string[]>([]);
const statsError = ref('');
watch(
  () => [visible.value.map((s) => s.id).join(), store.splatParams.receiver.rx_sensitivity] as const,
  async ([, sensitivity], _old, onCleanup) => {
    const abort = new AbortController();
    onCleanup(() => abort.abort());
    const nodes = visible.value;
    stats.value = null;
    statsError.value = '';
    if (!nodes.length) return;
    try {
      const s = await fetchNetworkStats(nodes.map((n) => n.ultra!), sensitivity, abort.signal);
      names.value = nodes.map((n) => n.params.transmitter.name);
      stats.value = s;
    } catch (e) {
      if (!abort.signal.aborted) statsError.value = message(e);
    }
  },
  { immediate: true }
);

const searchRadius = ref(2);
const searchAbort = shallowRef<AbortController | null>(null);
const searchPercent = ref(0);
const searchError = ref('');
const found = ref<BestSite[]>([]);
async function search() {
  const abort = new AbortController();
  searchAbort.value = abort;
  searchPercent.value = 0;
  searchError.value = '';
  found.value = [];
  try {
    found.value = await findBestSites(store.splatParams, searchRadius.value, visible.value.map((s) => s.ultra!), {
      signal: abort.signal,
      onProgress: (p) => (searchPercent.value = Math.round(p.fraction * 100)),
    });
    if (!found.value.length) searchError.value = 'No suitable spot found in that area.';
  } catch (e) {
    if (!abort.signal.aborted) searchError.value = message(e);
  } finally {
    searchAbort.value = null;
  }
}

const measuredId = ref('');
const comparison = ref<MeasurementComparison | null>(null);
const measureError = ref('');
watch(
  sites,
  (list) => {
    if (!list.some((s) => s.id === measuredId.value)) measuredId.value = list[list.length - 1]?.id ?? '';
  },
  { immediate: true }
);
function clearComparison() {
  comparison.value = null;
  store.showMeasurements([]);
}
watch(measuredId, clearComparison);
async function loadFile(event: Event) {
  const input = event.target as HTMLInputElement;
  const file = input.files?.[0];
  const site = sites.value.find((s) => s.id === measuredId.value);
  if (!file || !site?.ultra) return;
  measureError.value = '';
  clearComparison();
  try {
    comparison.value = await compareMeasurements(site.ultra, parseMeasurementsCsv(await file.text()));
    store.showMeasurements(comparison.value.points);
  } catch (e) {
    measureError.value = message(e);
  } finally {
    input.value = ''; // so the same file can be chosen again
  }
}
function calibrate() {
  store.splatParams.simulation.ultra_calibration_db = comparison.value!.suggested_calibration_db!;
}
</script>
