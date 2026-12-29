<template>
  <div>
    <p class="mt-hint mb-3">Statistical confidence and the maximum range to compute. Longer ranges take longer.</p>
    <div class="grid grid-cols-2 gap-2">
      <div>
        <label for="situation_fraction" class="mt-label">Situation Fraction (%)</label>
        <input v-model="simulation.situation_fraction" type="number" class="mt-input" id="situation_fraction" min="1" max="100" step="0.1" />
      </div>
      <div>
        <label for="time_fraction" class="mt-label">Time Fraction (%)</label>
        <input v-model="simulation.time_fraction" type="number" class="mt-input" id="time_fraction" min="1" max="100" step="0.1" />
      </div>
      <div class="col-span-2">
        <label for="simulation_extent" class="mt-label">Max Range (km)</label>
        <input v-model="simulation.simulation_extent" type="number" class="mt-input" id="simulation_extent" :min="simulation.ultra_backend ? 0.02 : 1" :max="!simulation.ultra_backend && simulation.high_resolution ? 70 : 150" :step="simulation.ultra_backend ? 0.01 : 1" />
        <div class="mt-2 grid grid-cols-5 gap-1" role="group" aria-label="Range presets">
          <button
            v-for="r in RANGES"
            :key="r.km"
            type="button"
            class="mt-btn mt-btn-sm whitespace-nowrap px-1"
            :class="Number(simulation.simulation_extent) === r.km ? 'mt-btn-primary' : 'mt-btn-secondary'"
            :aria-pressed="Number(simulation.simulation_extent) === r.km"
            @click="setRange(r.km)"
          >
            {{ r.km }} km
          </button>
        </div>
        <p class="mt-hint mt-1">{{ detail }}</p>
      </div>
    </div>

    <label class="mt-3 flex cursor-pointer items-center gap-3">
      <span class="relative inline-flex shrink-0">
        <input v-model="simulation.high_resolution" type="checkbox" class="peer sr-only" id="high_resolution" />
        <span class="block h-5 w-9 rounded-full bg-surface-3 transition-colors peer-checked:bg-primary"></span>
        <span class="absolute top-0.5 left-0.5 size-4 rounded-full bg-ink transition-transform peer-checked:translate-x-4"></span>
      </span>
      <span class="text-sm font-medium text-ink">High resolution terrain (30 m)</span>
    </label>
    <p class="mt-hint mt-1">9x more detail than the default 90 m grid. Slower and limited to a 70 km range.</p>

    <label class="mt-3 flex cursor-pointer items-center gap-3">
      <span class="relative inline-flex shrink-0">
        <input v-model="simulation.ultra_backend" type="checkbox" class="peer sr-only" id="ultra_backend" />
        <span class="block h-5 w-9 rounded-full bg-surface-3 transition-colors peer-checked:bg-primary"></span>
        <span class="absolute top-0.5 left-0.5 size-4 rounded-full bg-ink transition-transform peer-checked:translate-x-4"></span>
      </span>
      <span class="text-sm font-medium text-ink">Measured surface, up to 2.5 m (Spain)</span>
    </label>
    <p class="mt-hint mt-1">Computed on your server from IGN LiDAR heights with real buildings: mainland Spain, the Balearic and the Canary Islands. Beyond the border it uses 30 m terrain without buildings.</p>

    <div v-if="simulation.ultra_backend" class="mt-3 grid grid-cols-2 gap-2">
      <div>
        <label for="ultra_surface_mode" class="mt-label">Obstacles</label>
        <select v-model="simulation.ultra_surface_mode" class="mt-input" id="ultra_surface_mode">
          <option v-for="m in SURFACE_MODES" :key="m.value" :value="m.value">{{ m.label }}</option>
        </select>
      </div>
      <div>
        <label for="ultra_calibration_db" class="mt-label">Calibration (dB)</label>
        <input v-model.number="simulation.ultra_calibration_db" type="number" class="mt-input" id="ultra_calibration_db" min="-60" max="60" step="0.1" />
      </div>
      <div class="col-span-2">
        <label class="flex cursor-pointer items-center gap-3">
          <span class="relative inline-flex shrink-0">
            <input v-model="simulation.ultra_rough_terrain" type="checkbox" class="peer sr-only" id="ultra_rough_terrain" />
            <span class="block h-5 w-9 rounded-full bg-surface-3 transition-colors peer-checked:bg-primary"></span>
            <span class="absolute top-0.5 left-0.5 size-4 rounded-full bg-ink transition-transform peer-checked:translate-x-4"></span>
          </span>
          <span class="text-sm font-medium text-ink">Rough terrain (experimental)</span>
        </label>
        <p class="mt-hint mt-1">For mountains: counts every ridge on the way, and the signal that slopes scatter into the valleys. Needs a GPU.</p>
      </div>
      <div class="col-span-2">
      <label for="ultra_backend_url" class="mt-label">Ultra backend URL</label>
      <input v-model="simulation.ultra_backend_url" type="url" class="mt-input" id="ultra_backend_url" :placeholder="defaultUrl" />
      </div>
    </div>
  </div>
</template>

<script setup lang="ts">
import { computed, watch } from 'vue';
import { useStore } from '../store.ts';
import { detailM, RANGES, SURFACE_MODES } from '../ultraBackend.ts';
import { defaultUltraBackendUrl } from '../utils.ts';
const simulation = useStore().splatParams.simulation;
const defaultUrl = defaultUltraBackendUrl();

const detail = computed(() => {
  const cell = detailM(simulation);
  return cell ? `Detail at this range: ${cell} m.` : 'The maximum range is 150 km.';
});

function setRange(km: number) {
  simulation.simulation_extent = km;
  // The browser engine only reaches 70 km with 30 m terrain.
  if (!simulation.ultra_backend && km > 70) simulation.high_resolution = false;
}

watch(
  () => simulation.ultra_backend,
  (enabled) => {
    if (!enabled && simulation.simulation_extent < 1) simulation.simulation_extent = 1;
  }
);
</script>
