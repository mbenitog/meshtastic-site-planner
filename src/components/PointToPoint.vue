<template>
  <div>
    <p class="mt-hint mb-3">
      Click any point on the map to see the terrain profile from the node to it,
      or type its coordinates here.
    </p>

    <div class="flex gap-2">
      <button
        type="button"
        class="mt-btn mt-btn-sm flex-1"
        :class="store.linkState === 'placing' ? 'mt-btn-secondary' : 'mt-btn-primary'"
        @click="store.beginPlaceTarget()"
      >
        {{ store.linkState === 'placing' ? 'Click the map…' : store.linkTarget ? 'Move target' : 'Pick target on map' }}
      </button>
      <button v-if="store.linkTarget" type="button" class="mt-btn mt-btn-secondary mt-btn-sm" @click="store.clearLink()">
        Clear
      </button>
    </div>

    <div v-if="store.linkTarget" class="mt-2 grid grid-cols-2 gap-2">
      <div>
        <label for="tgt_lat" class="mt-label">Target lat</label>
        <input id="tgt_lat" v-model.number="tLat" @change="applyCoords" type="number" step="0.000001" min="-90" max="90" class="mt-input" />
      </div>
      <div>
        <label for="tgt_lon" class="mt-label">Target lon</label>
        <input id="tgt_lon" v-model.number="tLon" @change="applyCoords" type="number" step="0.000001" min="-180" max="180" class="mt-input" />
      </div>
    </div>

    <p v-if="!store.linkTarget && store.linkState !== 'placing'" class="mt-hint mt-2">
      Drag the blue pin to move the point.
    </p>
  </div>
</template>

<script setup lang="ts">
import { ref, watch } from 'vue';
import { useStore } from '../store.ts';

const store = useStore();

const tLat = ref<number | null>(null);
const tLon = ref<number | null>(null);
watch(
  () => store.linkTarget,
  (t) => {
    tLat.value = t?.lat ?? null;
    tLon.value = t?.lon ?? null;
  },
  { immediate: true, deep: true }
);

function applyCoords() {
  if (tLat.value == null || tLon.value == null) return;
  const lat = Number(tLat.value);
  const lon = Number(tLon.value);
  if (!Number.isFinite(lat) || !Number.isFinite(lon)) return;
  if (lat < -90 || lat > 90 || lon < -180 || lon > 180) return;
  store.setLinkTarget(lat, lon);
}
</script>
