import type { CoverageResult } from './engine/CoverageEngine';
import type { CoverageStats } from './coverageStats';

export type UltraSurfaceMode = 'lod_dtm_plus_buildings' | 'lod_dtm_plus_surface' | 'dtm_only';

/** Where the full-resolution result of an ultra run lives. */
export interface UltraSite {
    baseUrl: string;
    jobId: string;
    bounds: CoverageResult['bounds'];
    surfaceMode: string;
    roughTerrain?: boolean;
    sourceCounts: Record<string, number>;
}

export interface Site {
    params: SplatParams;
    /** Unique id for list rendering (was the backend task id). */
    id: string;
    /** Cropped engine output; rendered via src/map/overlay.ts. */
    result: CoverageResult;
    /** Whether this site's overlay + marker are shown (#61). */
    visible: boolean;
    /** Coverage area / range / fraction, computed once at simulation time. */
    stats: CoverageStats;
    /** Set for runs of the ultra backend; `result` is then only a preview. */
    ultra?: UltraSite;
}
export interface SplatParams {
    transmitter: {
        name: string;
        tx_lat: number;
        tx_lon: number;
        tx_power: number;
        tx_freq: number;
        tx_height: number;
        tx_gain: number;
    };
    receiver: {
        rx_sensitivity: number;
        rx_height: number;
        rx_gain: number;
        rx_loss: number;
    };
    environment: {
        radio_climate: string;
        polarization: string;
        clutter_height: number;
        ground_dielectric: number;
        ground_conductivity: number;
        atmosphere_bending: number;
    };
    simulation: {
        situation_fraction: number;
        time_fraction: number;
        simulation_extent: number;
        high_resolution: boolean;
        ultra_backend: boolean;
        /** Backend URL is intentionally not persisted: see `src/persist.ts`.
         * Optional so callers can rely on the in-memory default being set on
         * load without round-tripping a stale value through localStorage. */
        ultra_backend_url?: string;
        ultra_surface_mode: UltraSurfaceMode;
        /** Added to every level the ultra backend predicts, dB. */
        ultra_calibration_db: number;
        /** Count middle ridges and what mountain slopes scatter. */
        ultra_rough_terrain: boolean;
    };
    display: {
        color_scale: string;
        min_dbm: number;
        max_dbm: number;
        overlay_transparency: number;
    };
}
