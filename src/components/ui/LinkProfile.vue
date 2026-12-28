<!-- Terrain profile from the node to the point clicked on the map. -->
<template>
  <section
    v-if="store.linkTarget && store.linkState !== 'idle'"
    class="mt-link-panel fixed right-3 bottom-36 left-3 z-[600] rounded-xl border border-line bg-canvas/95 px-3 py-2 shadow-2xl backdrop-blur-sm lg:bottom-3 lg:left-[284px]"
    :class="{ 'lg:right-[392px]': drawerOpen }"
    aria-label="Terrain profile"
  >
    <header class="flex items-center gap-3 text-sm">
      <span class="min-w-0 truncate font-semibold text-ink">{{ store.linkFrom?.name ?? 'Profile' }} → point</span>
      <span v-if="a" class="hidden truncate text-xs font-semibold sm:inline" :style="{ color }">{{ verdict }}</span>
      <button type="button" class="ml-auto shrink-0 text-ink-muted hover:text-ink" aria-label="Close profile" @click="store.clearLink()">
        <svg viewBox="0 0 24 24" class="size-4" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round"><path d="m6 6 12 12M18 6 6 18" /></svg>
      </button>
    </header>

    <p v-if="store.linkState === 'computing'" class="flex h-40 items-center justify-center gap-2 text-sm text-ink-muted">
      <span class="mt-spinner" aria-hidden="true"></span>Reading the terrain…
    </p>
    <p v-else-if="store.linkState === 'error'" class="py-4 text-sm text-danger" role="alert">{{ store.linkError }}</p>

    <template v-else-if="a && chart">
      <div class="mt-1 flex flex-wrap gap-x-4 text-xs text-ink-muted tabular-nums">
        <span>Distance <b class="text-ink">{{ distance(a.distanceKm) }}</b></span>
        <span v-if="Number.isFinite(a.rxDbm)">Signal <b class="text-ink">{{ a.rxDbm <= -160 ? '< -160' : a.rxDbm.toFixed(1) }} dBm</b></span>
        <span v-if="Number.isFinite(a.marginDb)">Margin <b :class="a.marginDb >= 0 ? 'mt-pos' : 'mt-neg'">{{ a.marginDb >= 0 ? '+' : '' }}{{ a.marginDb.toFixed(0) }} dB</b></span>
        <span>Line of sight <b :class="a.losClear ? 'mt-pos' : 'mt-neg'">{{ a.losClear ? 'clear' : `blocked by ${(-a.worstClearanceM).toFixed(0)} m` }}</b></span>
        <span>{{ store.linkMeasured ? 'Measured surface' : 'Basic terrain, no buildings' }}</span>
      </div>
      <div ref="box" class="relative mt-1 h-36" @mousemove="move" @mouseleave="leave">
        <svg class="absolute inset-0 size-full" :viewBox="`0 0 ${W} ${H}`" preserveAspectRatio="none" role="img" aria-label="Heights along the path, line of sight and Fresnel zone">
          <line v-for="t in chart.ticks" :key="t.y" x1="0" :x2="W" :y1="t.y" :y2="t.y" stroke="#ffffff" stroke-opacity="0.1" vector-effect="non-scaling-stroke" />
          <polygon v-if="store.linkMeasured" :points="chart.surface" fill="#b98a5a" />
          <polygon :points="chart.ground" fill="#4b5a52" />
          <polyline :points="chart.fresnel" fill="none" :stroke="color" stroke-dasharray="4 3" stroke-opacity="0.7" vector-effect="non-scaling-stroke" />
          <polyline :points="chart.ray" fill="none" :stroke="color" stroke-width="2" vector-effect="non-scaling-stroke" />
          <line v-if="cursor" :x1="cursor.x" :x2="cursor.x" y1="0" :y2="H" stroke="#ffffff" stroke-opacity="0.7" vector-effect="non-scaling-stroke" />
        </svg>
        <span v-for="t in chart.ticks" :key="t.y" class="mt-link-tick" :style="{ top: `${(t.y / H) * 100}%` }">{{ t.label }} m</span>
      </div>
      <div class="mt-link-axis tabular-nums">
        <span>Node</span>
        <span v-if="cursor" class="text-ink">{{ cursor.text }}</span>
        <span v-else-if="store.linkMeasured"><i class="mt-link-key" style="background: #4b5a52"></i>ground <i class="mt-link-key ml-2" style="background: #b98a5a"></i>buildings and other obstacles</span>
        <span>{{ distance(a.distanceKm) }}</span>
      </div>
    </template>
  </section>
</template>

<script setup lang="ts">
import { computed, onBeforeUnmount, onMounted, ref, watch } from 'vue';
import { linkColor } from '../../engine/link.ts';
import { useStore } from '../../store.ts';

defineProps<{ drawerOpen: boolean }>();
const store = useStore();
const W = 1000;
const H = 200;
const box = ref<HTMLElement>();
const at = ref<number | null>(null); // place under the mouse, 0 = node, 1 = point

const a = computed(() => store.linkAnalysis);
const color = computed(() => linkColor(a.value));
const distance = (km: number) => (km < 1 ? `${Math.round(km * 1000)} m` : `${km.toFixed(2)} km`);

const verdict = computed(() => {
  const l = a.value;
  if (!l) return '';
  if (!Number.isFinite(l.marginDb)) {
    return store.localSites.length ? 'Outside the simulated range' : 'Run a simulation to know the signal';
  }
  if (l.marginDb < 0) return 'Signal too weak';
  if (!l.losClear) return 'Should work, with obstacles in between';
  return l.fresnelClear ? 'Clear path' : 'Should work, path partly obstructed';
});

const chart = computed(() => {
  const s = a.value?.samples ?? [];
  if (s.length < 2) return null;
  const end = s[s.length - 1].distanceKm || 1;
  let low = Infinity;
  let high = -Infinity;
  for (const p of s) {
    low = Math.min(low, p.curvedBareM);
    high = Math.max(high, p.curvedGroundM, p.rayM);
  }
  const span = Math.max(high - low, 10);
  low -= span * 0.05;
  high = low + span * 1.15;
  const X = (km: number) => ((km / end) * W).toFixed(1);
  const Y = (m: number) => (1 - (m - low) / (high - low)) * H;
  const line = (f: (p: (typeof s)[number]) => number) => s.map((p) => `${X(p.distanceKm)},${Y(f(p)).toFixed(1)}`).join(' ');
  const area = (f: (p: (typeof s)[number]) => number) => `0,${H} ${line(f)} ${W},${H}`;
  const step = [5, 10, 20, 50, 100, 200, 500, 1000].find((v) => span / v <= 4) ?? 2000;
  const ticks: { y: number; label: number }[] = [];
  for (let m = Math.ceil(low / step) * step; m < high - step * 0.2; m += step) ticks.push({ y: Y(m), label: m });
  return {
    ticks,
    surface: area((p) => p.curvedGroundM),
    ground: area((p) => p.curvedBareM),
    fresnel: line((p) => p.fresnelBottomM),
    ray: line((p) => p.rayM),
  };
});

const cursor = computed(() => {
  const s = a.value?.samples;
  if (at.value === null || !s?.length) return null;
  const km = at.value * s[s.length - 1].distanceKm;
  const p = s.reduce((m, q) => (Math.abs(q.distanceKm - km) < Math.abs(m.distanceKm - km) ? q : m));
  const obstacle = p.curvedGroundM - p.curvedBareM;
  const ground = p.groundM - obstacle;
  const gap = p.rayM - p.curvedGroundM;
  return {
    x: at.value * W,
    text:
      `${distance(p.distanceKm)} · ground ${ground.toFixed(0)} m` +
      (obstacle >= 1 ? ` + obstacle ${obstacle.toFixed(0)} m` : '') +
      ` · line ${Math.abs(gap).toFixed(0)} m ${gap >= 0 ? 'above' : 'below the top'}`,
  };
});

function move(e: MouseEvent) {
  const r = box.value!.getBoundingClientRect();
  at.value = Math.min(1, Math.max(0, (e.clientX - r.left) / r.width));
  store.markOnLink(at.value);
}
function leave() {
  at.value = null;
  store.markOnLink(null);
}
watch(a, () => (at.value = null));

const escape = (e: KeyboardEvent) => {
  if (e.key === 'Escape' && store.linkState !== 'placing') store.clearLink();
};
onMounted(() => window.addEventListener('keydown', escape));
onBeforeUnmount(() => window.removeEventListener('keydown', escape));
</script>
