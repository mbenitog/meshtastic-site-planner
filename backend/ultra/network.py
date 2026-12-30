"""Planning on top of finished coverages: joint figures for several nodes, the
best place for another one, and comparison with field measurements."""

from __future__ import annotations

import math
import threading
from pathlib import Path
from typing import Callable

import numpy as np

from .artifacts import SurfaceArtifact
from .coverage import Coverage, attenuate_canopy
from .engine import NO_SIGNAL, Engine, Tile, run_work, runner_args
from .geo import to_latlon, to_xy


def combined_stats(covs: list[Coverage], threshold_dbm: float, max_dim: int = 1600) -> dict:
    """Areas (km2) reached by any node, by two or more, by none within range,
    and what each node contributes on its own."""
    crs = covs[0].meta["crs"]
    boxes = []
    for c in covs:
        x, y = to_xy(c.lat, c.lon, crs)
        boxes.append((x - c.radius_m, y - c.radius_m, x + c.radius_m, y + c.radius_m))
    x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
    x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
    step = max(2.5, max(x1 - x0, y1 - y0) / max_dim)
    gx, gy = np.meshgrid(np.arange(x0 + step / 2, x1, step), np.arange(y0 + step / 2, y1, step))
    count = np.zeros(gx.shape, dtype=np.uint8)
    inside = np.zeros(gx.shape, dtype=bool)
    hits = []
    for c in covs:
        same = c.meta["crs"] == crs
        px, py = (gx, gy) if same else to_xy(*to_latlon(gx, gy, crs), c.meta["crs"])
        s = c.sample(px, py, c.meta["resolution_m"])  # overviews would bias the areas
        hits.append(s >= threshold_dbm * 10)
        count += hits[-1]
        inside |= s != NO_SIGNAL
    km2 = step * step / 1e6

    def area(mask: np.ndarray) -> float:
        return round(float(mask.sum()) * km2, 3)

    return {
        "covered_km2": area(count > 0),
        "redundant_km2": area(count > 1),
        "gap_km2": area(inside & (count == 0)),
        "nodes": [{"covered_km2": area(h), "exclusive_km2": area(h & (count == 1))} for h in hits],
    }


# Noise floor of a LoRa receiver at 250 kHz (LongFast) with a 6 dB noise figure.
NOISE_FLOOR_DBM = -174.0 + 10 * math.log10(250e3) + 6.0
SNR_SATURATION_DB = 8.0


def measured_dbm(rssi: float | None, snr: float | None) -> float | None:
    """Signal strength behind a LoRa reading. Below the noise floor RSSI reads
    the noise, and the signal is RSSI + SNR. Without RSSI the SNR alone gives
    it, except near the top where the reported SNR stops growing."""
    if rssi is not None and rssi < 0:
        return rssi + min(snr or 0.0, 0.0)
    if snr is not None and snr < SNR_SATURATION_DB:
        return NOISE_FLOOR_DBM + snr
    return None


def compare_measurements(cov: Coverage, points: list[dict], calibration_db: float) -> dict:
    """Measured against predicted signal at each point. ``bias_db`` is the
    median difference and ``suggested_calibration_db`` the job setting that
    would cancel it."""
    out = []
    for p in points:
        x, y = to_xy(p["lat"], p["lon"], cov.meta["crs"])
        predicted = int(cov.sample(np.array([x]), np.array([y]), 5.0)[0])
        measured = measured_dbm(p.get("rssi"), p.get("snr"))
        if measured is None or predicted == NO_SIGNAL:
            continue
        out.append(
            {
                "lat": p["lat"],
                "lon": p["lon"],
                "measured_dbm": round(measured, 1),
                "predicted_dbm": predicted / 10,
                "error_db": round(measured - predicted / 10, 1),
            }
        )
    result: dict = {"used": len(out), "ignored": len(points) - len(out), "points": out}
    if out:
        err = np.array([p["error_db"] for p in out])
        bias = float(np.median(err))
        result |= {
            "bias_db": round(bias, 1),
            "rmse_db": round(float(np.sqrt(np.mean(err**2))), 1),
            "rmse_calibrated_db": round(float(np.sqrt(np.mean((err - bias) ** 2))), 1),
            "suggested_calibration_db": round(calibration_db + bias, 1),
        }
    return result


SEARCH_CELLS = 240
SAMPLES_PER_SIDE = 400


def find_best_sites(
    engine: Engine,
    artifact: SurfaceArtifact,
    request: dict,
    existing: list[Coverage],
    out: Path,
    *,
    cancel: threading.Event,
    progress: Callable[[int, int], None],
) -> list[dict]:
    """Rank places for a node inside ``search_radius_km`` of the given point by
    the area they add to what ``existing`` nodes already cover.

    The search area is divided into cells; the highest spot of each one is
    simulated on a coarse grid, and the surroundings of the best are examined
    again more closely."""
    res = artifact.resolution_m
    surface = np.memmap(artifact.path, dtype="<i2", mode="r", shape=(artifact.height, artifact.width))
    canopy = None
    if artifact.vegetation_path:
        canopy = np.memmap(artifact.vegetation_path, dtype=np.uint8, mode="r", shape=surface.shape)
    centre_col, centre_row = artifact.cell_of(*to_xy(request["lat"], request["lon"], artifact.crs))
    search = request["search_radius_km"] * 1000.0 / res
    reach = int(request["radius_km"] * 1000.0 / res)
    step = max(2, round(2 * reach / SAMPLES_PER_SIDE))

    # What is already covered, on the lattice of cells that are multiples of step.
    lat_cols, lat_rows = np.arange(0, artifact.width, step), np.arange(0, artifact.height, step)
    covered = np.zeros((lat_rows.size, lat_cols.size), dtype=bool)
    if existing:
        gx, gy = np.meshgrid(artifact.min_x + lat_cols * res, artifact.max_y - lat_rows * res)
        for c in existing:
            px, py = (gx, gy) if c.meta["crs"] == artifact.crs else to_xy(*to_latlon(gx, gy, artifact.crs), c.meta["crs"])
            covered |= c.sample(px, py, res) >= request["rx_sensitivity_dbm"] * 10

    def highest(col: float, row: float, side: float) -> tuple[int, int] | None:
        """Highest open spot of a square that lies in the search circle."""
        c0, c1 = max(0, int(col - side / 2)), min(artifact.width, int(col + side / 2) + 1)
        r0, r1 = max(0, int(row - side / 2)), min(artifact.height, int(row + side / 2) + 1)
        if c0 >= c1 or r0 >= r1:
            return None
        rr, cc = np.ogrid[r0:r1, c0:c1]
        ok = (rr - centre_row) ** 2 + (cc - centre_col) ** 2 <= search * search
        if canopy is not None:
            ok = ok & (canopy[r0:r1, c0:c1] == 0)
        if not ok.any():
            return None
        r, c = np.unravel_index(np.argmax(np.where(ok, surface[r0:r1, c0:c1], -32768)), ok.shape)
        return c0 + int(c), r0 + int(r)

    results: dict[tuple[int, int], dict] = {}
    lock = threading.Lock()
    done = 0
    side = max(2.0, search * math.sqrt(math.pi / SEARCH_CELLS))
    refine_total = 6 * 9
    total = 0

    def handle(worker, spot: tuple[int, int]) -> None:
        nonlocal done
        col, row = spot
        x0, y0 = -(-max(0, col - reach) // step), -(-max(0, row - reach) // step)
        x1, y1 = min(artifact.width - 1, col + reach) // step, min(artifact.height - 1, row + reach) // step
        worker.move_tx(col, row, request["tx_height_m"])
        tile = Tile(x0 * step, y0 * step, x1 - x0 + 1, y1 - y0 + 1, step)
        prefix = out / f"site_{col}_{row}"
        worker.run(tile, prefix)
        raw = prefix.with_name(prefix.name + ".signal_i16le.bin")
        signal = np.fromfile(raw, dtype="<i2").reshape(tile.height, tile.width)
        raw.unlink()
        if canopy is not None:
            rows, cols = np.arange(y0, y1 + 1) * step, np.arange(x0, x1 + 1) * step
            attenuate_canopy(signal, canopy[rows[:, None], cols])
        hit = signal >= request["rx_sensitivity_dbm"] * 10
        km2 = (step * res) ** 2 / 1e6
        gain = hit & ~covered[y0 : y1 + 1, x0 : x1 + 1]
        with lock:
            results[spot] = {"covered_km2": float(hit.sum()) * km2, "added_km2": float(gain.sum()) * km2}
            done += 1
            progress(done, total + refine_total)

    def ranking() -> list[tuple[int, int]]:
        """Best first, dropping spots next to a better one."""
        kept: list[tuple[int, int]] = []
        for s in sorted(results, key=lambda s: -results[s]["added_km2"]):
            if all(math.dist(s, k) >= side for k in kept):
                kept.append(s)
        return kept

    n = math.ceil(search / side)
    grid = [(centre_col + i * side, centre_row + j * side) for j in range(-n, n + 1) for i in range(-n, n + 1)]
    spots = {s for s in (highest(c, r, side) for c, r in grid) if s}
    total = len(spots)
    args = runner_args(artifact, request)
    run_work(engine, args, spots, handle, cancel)
    third = side / 3
    finer = {
        s
        for c, r in ranking()[:6]
        for s in (highest(c + i * third, r + j * third, third) for i in (-1, 0, 1) for j in (-1, 0, 1))
        if s and s not in results
    }
    run_work(engine, args, finer, handle, cancel)

    sites = []
    for col, row in ranking()[: request["max_results"]]:
        lat, lon = to_latlon(artifact.min_x + col * res, artifact.max_y - row * res, artifact.crs)
        r = results[(col, row)]
        sites.append(
            {
                "lat": round(lat, 6),
                "lon": round(lon, 6),
                "elevation_m": int(surface[row, col]),
                "covered_km2": round(r["covered_km2"], 2),
                "added_km2": round(r["added_km2"], 2),
            }
        )
    return sites
