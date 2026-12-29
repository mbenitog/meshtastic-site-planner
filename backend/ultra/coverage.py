"""Coverage grids: computing them, and reading them back at any scale.

A finished job keeps the grid (dBm x 10, int16, NO_SIGNAL outside the radius)
plus overviews, each half the size of the previous one, in a compressed file
(signalfile.py). Everything the browser shows is read from the level that
matches the zoom, so nobody ever has to load the full grid."""

from __future__ import annotations

import json
import math
import shutil
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

from .artifacts import SurfaceArtifact, write_json
from .engine import NO_SIGNAL, Engine, EngineError, Tile, run_work, runner_args
from .geo import to_xy
from .scatter import ScatterGrid
from .signalfile import SignalReader, SignalWriter, open_signal, write_index


def plan_tiles(width: int, height: int) -> list[Tile]:
    """Split the grid into tiles whose side is a power of two (so overviews can
    be built tile by tile). A narrow remainder joins its neighbour."""
    side = 2048 if max(width, height) > 8192 else 1024

    def cuts(n: int) -> list[tuple[int, int]]:
        starts = list(range(0, n, side))
        if len(starts) > 1 and n - starts[-1] < side // 4:
            starts.pop()
        return [(a, b - a) for a, b in zip(starts, starts[1:] + [n])]

    return [Tile(x0, y0, w, h) for y0, h in cuts(height) for x0, w in cuts(width)]


def level_count(width: int, height: int) -> int:
    n = 1
    while max(width, height) >> (n - 1) > 512 and n < 11:
        n += 1
    return n


def level_shapes(width: int, height: int) -> tuple[tuple[int, int], ...]:
    return tuple((-(-height >> k), -(-width >> k)) for k in range(level_count(width, height)))


# Overviews made tile by tile; coarser ones are made from the last of these.
TILE_LEVELS = 3


def halve(a: np.ndarray) -> np.ndarray:
    """Second highest of each 2x2 group: a coarse cell counts as covered when
    at least half of it is. (A mean would erase scattered coverage, because
    shadowed cells are tens of dB down.)"""
    h, w = a.shape
    a = np.pad(a, ((0, h % 2), (0, w % 2)), constant_values=NO_SIGNAL)
    nw, ne, sw, se = a[0::2, 0::2], a[0::2, 1::2], a[1::2, 0::2], a[1::2, 1::2]
    highest = np.minimum(np.maximum(nw, ne), np.maximum(sw, se))
    return np.maximum(highest, np.maximum(np.minimum(nw, ne), np.minimum(sw, se)))


def canopy_loss_x10(height_m: np.ndarray) -> np.ndarray:
    """Extra loss (dB x 10) of a receiver standing under trees of this height.

    The grid value of such a cell is the signal at the treetops. ITU-R P.833:
    A = Am (1 - exp(-d g / Am)), with Am = 30 dB and g = 0.2 dB/m around
    868 MHz, and a path of 4 canopy heights (arrival at about 15 degrees)."""
    lut = np.rint(300.0 * (1.0 - np.exp(-np.arange(256) * 4 * 0.2 / 30.0))).astype(np.int16)
    return lut[height_m]


def attenuate_canopy(signal: np.ndarray, canopy: np.ndarray) -> None:
    hit = (canopy > 0) & (signal != NO_SIGNAL)
    signal[hit] = np.maximum(signal[hit].astype(np.int32) - canopy_loss_x10(canopy[hit]), NO_SIGNAL + 1)


def _outside_radius(t: Tile, col: int, row: int, radius_cells: float) -> bool:
    dx = max(t.x0 - col, 0, col - (t.x0 + t.width - 1))
    dy = max(t.y0 - row, 0, row - (t.y0 + t.height - 1))
    return math.hypot(dx, dy) > radius_cells


def compute_coverage(
    engine: Engine,
    artifact: SurfaceArtifact,
    request: dict,
    out: Path,
    *,
    cancel: threading.Event,
    progress: Callable[[int, int], None],
) -> dict:
    """Compute every tile into the signal file. Finished tiles leave a marker, so
    an interrupted job carries on where it stopped.

    With ``rough_terrain`` the runner also counts the ridges between the first and
    the last, and what the slopes scatter is added (scatter.py). For that, a
    sparse sample of the levels is computed before the tiles."""
    rough = request.get("rough_terrain", False)
    if rough and not engine.devices:
        raise EngineError("The rough terrain option needs a GPU.")
    w, h = artifact.width, artifact.height
    col, row = artifact.cell_of(*to_xy(request["lat"], request["lon"], artifact.crs))
    radius_cells = request["radius_km"] * 1000.0 / artifact.resolution_m
    threshold = request["rx_sensitivity_dbm"] * 10.0
    marks = out / "tiles_done"
    marks.mkdir(exist_ok=True)

    shapes = level_shapes(w, h)
    writer = SignalWriter(out / "signal.bin")
    if not writer.path.exists():
        for m in marks.iterdir():
            m.unlink()
    canopy = None
    if artifact.vegetation_path:
        canopy = np.memmap(artifact.vegetation_path, dtype=np.uint8, mode="r", shape=(h, w))

    tiles = plan_tiles(w, h)
    # Nearest first: those are quick, so progress starts moving at once.
    tiles.sort(key=lambda t: math.hypot(t.x0 + t.width / 2 - col, t.y0 + t.height / 2 - row))
    lock = threading.Lock()
    done = 0

    def store(tile: Tile, data: np.ndarray, errors: list[int]) -> None:
        nonlocal done
        rows, cols = np.nonzero(data >= threshold)
        far = 0
        if rows.size:
            far = int(((cols + tile.x0 - col).astype(np.int64) ** 2 + (rows + tile.y0 - row).astype(np.int64) ** 2).max())
        stats = {
            "covered": int(rows.size),
            "computed": int((data != NO_SIGNAL).sum()),
            "far2": far,
            "errors": errors,
            "chunks": [],
        }
        for k in range(min(TILE_LEVELS, len(shapes))):
            if k:
                data = halve(data)
            stats["chunks"] += writer.write(k, tile.y0 >> k, tile.x0 >> k, data)
        write_json(marks / f"{tile.name}.json", stats)
        with lock:
            done += 1
            progress(done, len(tiles))

    grid = ScatterGrid(artifact, col, row) if rough else None
    samples = set(grid.tiles()) if grid else set()
    unsampled = set(samples)
    scattered: Future = Future()

    def scatter() -> None:
        try:
            grid.compute(engine, request, out, cancel)
            scattered.set_result(None)
        except BaseException as exc:  # noqa: BLE001 - raised where it is awaited
            scattered.set_exception(exc)

    def handle(worker, tile: Tile) -> None:
        if tile in samples:
            prefix = out / f"sample_{tile.name}"
            worker.run(tile, prefix)
            raw = prefix.with_name(prefix.name + ".signal_i16le.bin")
            grid.put(tile, np.fromfile(raw, dtype="<i2").reshape(tile.height, tile.width))
            raw.unlink()
            with lock:
                unsampled.discard(tile)
                last = not unsampled
            if last:  # alongside the first tiles
                threading.Thread(target=scatter, daemon=True).start()
            return
        prefix = out / f"tile_{tile.name}"
        raw = prefix.with_name(prefix.name + ".signal_i16le.bin")
        errors = worker.run(tile, prefix)
        storing.append(pool.submit(finish, tile, raw, errors))

    def finish(tile: Tile, raw: Path, errors: list[int]) -> None:
        data = np.fromfile(raw, dtype="<i2").reshape(tile.height, tile.width)
        raw.unlink()
        if grid:
            scattered.result()
            grid.add_to(data, tile)
        if canopy is not None:
            attenuate_canopy(data, canopy[tile.y0 : tile.y0 + tile.height, tile.x0 : tile.x0 + tile.width])
        store(tile, data, errors)

    storing: list[Future] = []
    pending = []
    for t in tiles:
        if (marks / f"{t.name}.json").exists():
            done += 1
        elif _outside_radius(t, col, row, radius_cells):
            store(t, np.full((t.height, t.width), NO_SIGNAL, dtype="<i2"), [0] * 6)
        else:
            pending.append(t)
    # The device goes on with the next tile while the last ones are stored.
    args = runner_args(artifact, request)
    if grid and pending:
        args.append("--rough")
        pending = [*grid.tiles(), *pending]
    with ThreadPoolExecutor(4) as pool:
        try:
            run_work(engine, args, pending, handle, cancel, cpu_fallback=not rough)
        except BaseException as exc:
            if unsampled and not scattered.done():
                scattered.set_exception(exc)  # nobody else will: do not wait for it
            raise
    for f in storing:
        f.result()

    parts = [json.loads(p.read_text()) for p in marks.glob("*.json")]
    chunks = [c for p in parts for c in p["chunks"]]
    index = out / "signal_index.npz"
    write_index(index, list(shapes), chunks)
    if len(shapes) > TILE_LEVELS:
        data = SignalReader(out, list(shapes)).read_level(TILE_LEVELS - 1)
        for k in range(TILE_LEVELS, len(shapes)):
            data = halve(data)
            chunks += writer.write(k, 0, 0, data)
        write_index(index, list(shapes), chunks)
    covered, computed = sum(p["covered"] for p in parts), sum(p["computed"] for p in parts)
    cell = artifact.resolution_m
    meta = {
        "model": "itm_projected_grid",
        "engine": engine.label,
        "width": w,
        "height": h,
        "levels": len(shapes),
        "resolution_m": cell,
        "crs": artifact.crs,
        "min_x": artifact.min_x,
        "max_y": artifact.max_y,
        "bounds_wgs84": artifact.bounds_wgs84,
        "signal_scale": "dbm_x10_i16",
        "no_signal": NO_SIGNAL,
        "surface_mode": artifact.mode,
        "rough_terrain": rough,
        "source_counts": artifact.source_counts,
        "itm_errnums": [sum(p["errors"][i] for p in parts) for i in range(6)],
        "stats": {
            "thresholdDbm": request["rx_sensitivity_dbm"],
            "areaKm2": covered * cell * cell / 1e6,
            "maxRangeKm": math.sqrt(max((p["far2"] for p in parts), default=0)) * cell / 1000.0,
            "coveredFraction": covered / computed if computed else 0.0,
        },
    }
    write_json(out / "coverage.meta.json", meta)
    shutil.rmtree(marks)
    return meta


@dataclass(frozen=True)
class Coverage:
    """Read access to a finished job's grid."""

    dir: Path
    meta: dict
    lat: float
    lon: float
    radius_m: float

    @classmethod
    def open(cls, job_dir: Path, request: dict) -> "Coverage":
        meta = json.loads((job_dir / "coverage.meta.json").read_text(encoding="utf-8"))
        return cls(job_dir, meta, request["lat"], request["lon"], request["radius_km"] * 1000.0)

    @property
    def signal(self) -> SignalReader:
        return open_signal(self.dir, level_shapes(self.meta["width"], self.meta["height"]))

    def sample(self, x: np.ndarray, y: np.ndarray, spacing_m: float) -> np.ndarray:
        """Signal (dBm x 10, int16) at projected points spaced about
        ``spacing_m`` apart; NO_SIGNAL outside the grid."""
        res = self.meta["resolution_m"]
        k = min(self.meta["levels"] - 1, max(0, int(math.log2(max(spacing_m / res, 1.0)) + 0.25)))
        height, width = self.signal.shapes[k]
        size = res * (1 << k)
        col = np.floor((x - (self.meta["min_x"] - res / 2)) / size).astype(np.int64)
        row = np.floor(((self.meta["max_y"] + res / 2) - y) / size).astype(np.int64)
        ok = (col >= 0) & (row >= 0) & (col < width) & (row < height)
        out = np.full(x.shape, NO_SIGNAL, dtype=np.int16)
        out[ok] = self.signal.take(k, row[ok], col[ok])
        return out


def write_preview(cov: Coverage, out: Path, max_dim: int = 1200) -> dict:
    """Small north-up lat/lon grid for what the browser does itself: contours,
    GeoJSON, KML and PNG export."""
    b = cov.meta["bounds_wgs84"]
    dpp = max(b["north"] - b["south"], b["east"] - b["west"]) / max_dim
    dpp = max(dpp, cov.meta["resolution_m"] / 111320.0)
    w, h = math.ceil((b["east"] - b["west"]) / dpp), math.ceil((b["north"] - b["south"]) / dpp)
    lons = b["west"] + (np.arange(w) + 0.5) * dpp
    lats = b["north"] - (np.arange(h) + 0.5) * dpp
    lon, lat = np.meshgrid(lons, lats)
    x, y = to_xy(lat, lon, cov.meta["crs"])
    cov.sample(x, y, dpp * 111320.0 * math.cos(math.radians(cov.lat))).astype("<i2").tofile(out)
    return {
        "width": w,
        "height": h,
        "pixelDegrees": dpp,
        "bounds": {"north": b["north"], "west": b["west"], "south": b["north"] - h * dpp, "east": b["west"] + w * dpp},
    }
