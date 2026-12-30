"""What mountain slopes scatter into the places the direct path does not reach.

The model of the runners only follows the vertical cut between the node and each
cell. Here every slope the node lights up becomes a weak source of its own, and
the ones in sight of each cell are added up (engine/opencl/scatter.cl). It works
on a coarse grid, since power from many directions changes slowly, and is then
interpolated and added to every tile. Powers are in mW."""

from __future__ import annotations

import math
import os
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from .artifacts import SurfaceArtifact
from .engine import NO_SIGNAL, Engine, EngineError, Tile, device_env
from .surface import Cancelled

# Measured at 900 MHz on slopes covered with evergreens, +-2.9 dB: P. F. Driessen,
# "Prediction of multipath delay profiles in mountainous terrain", IEEE JSAC 18-3.
GAMMA_DB = -21.1
CELL_M = 40.0  # of the coarse grid; 80 where the surface has 5 m cells
PATCH_M = 160.0  # side of the pieces of slope
REACH_M = 10_000.0  # from a slope to the cells it serves
EARTH_RADIUS_M = 6_371_000.0 * 4 / 3


class ScatterGrid:
    """Coarse grid over a surface: which cells to sample, and the power found."""

    def __init__(self, artifact: SurfaceArtifact, tx_col: int, tx_row: int) -> None:
        self.artifact, self.tx_col, self.tx_row = artifact, tx_col, tx_row
        self.n = max(1, round(CELL_M / artifact.resolution_m) * (2 if artifact.resolution_m > 2.5 else 1))
        self.cell_m = self.n * artifact.resolution_m
        self.width, self.height = -(-artifact.width // self.n), -(-artifact.height // self.n)
        self.per = max(1, round(PATCH_M / self.cell_m))
        self.level = np.full((self.height, self.width), NO_SIGNAL, dtype=np.int16)
        self.power: np.ndarray | None = None

    def tiles(self) -> list[Tile]:
        """Samples at the centre of each coarse cell, cut at the transmitter: the
        runner may keep each quadrant of the surface apart."""

        def cuts(size: int, tx: int) -> list[tuple[int, int]]:
            count = (size - 1 - self.n // 2) // self.n + 1 if size > self.n // 2 else 0
            k = min(count, max(0, -(-(tx - self.n // 2) // self.n)))
            return [(a, b - a) for a, b in ((0, k), (k, count)) if b > a]

        n, a = self.n, self.artifact
        return [
            Tile(x * n + n // 2, y * n + n // 2, w, h, n)
            for y, h in cuts(a.height, self.tx_row)
            for x, w in cuts(a.width, self.tx_col)
        ]

    def put(self, tile: Tile, data: np.ndarray) -> None:
        r, c = tile.y0 // self.n, tile.x0 // self.n
        self.level[r : r + tile.height, c : c + tile.width] = data

    def ground(self) -> np.ndarray:
        """Mean height of each coarse cell."""
        a, n = self.artifact, self.n
        surface = np.memmap(a.path, dtype="<i2", mode="r", shape=(a.height, a.width))
        out = np.empty((self.height, self.width), dtype=np.float32)
        count = np.minimum(n, a.width - np.arange(self.width) * n)

        def strip(r: int) -> None:
            rows = surface[r * n : (r + 1) * n]
            sums = np.add.reduceat(rows.sum(axis=0, dtype=np.int32), np.arange(0, a.width, n))
            out[r] = sums / (count * rows.shape[0])

        with ThreadPoolExecutor(8) as pool:
            list(pool.map(strip, range(self.height)))
        return out

    def patches(self, ground: np.ndarray, direct: np.ndarray, tx_height_m: float) -> np.ndarray:
        """Per patch: height, normal (east, south) and gamma cos(incidence) area
        times the power received there, over 4 pi."""
        per = self.per
        h, w = -(-self.height // per), -(-self.width // per)
        rows, cols = np.arange(0, self.height, per), np.arange(0, self.width, per)
        here = (
            np.minimum(per, self.height - rows)[:, None] * np.minimum(per, self.width - cols)[None, :]
        ).astype(np.float32)

        def mean(a: np.ndarray) -> np.ndarray:
            return np.add.reduceat(np.add.reduceat(a, rows, axis=0), cols, axis=1) / here

        size = per * self.cell_m
        z = mean(ground)
        south = np.gradient(z, size, axis=0) if h > 1 else np.zeros_like(z)
        east = np.gradient(z, size, axis=1) if w > 1 else np.zeros_like(z)
        nz = 1.0 / np.sqrt(1.0 + east**2 + south**2)
        nx, ny = -east * nz, -south * nz
        # Towards the transmitter.
        dx = (self.tx_col / self.n - 0.5) * self.cell_m - (np.arange(w) * size + (per - 1) / 2 * self.cell_m)
        dy = (self.tx_row / self.n - 0.5) * self.cell_m - (np.arange(h) * size + (per - 1) / 2 * self.cell_m)
        dx, dy = np.meshgrid(dx, dy)
        tz = ground[min(self.height - 1, self.tx_row // self.n), min(self.width - 1, self.tx_col // self.n)] + tx_height_m
        d2 = dx**2 + dy**2
        dz = tz - z - d2 / (2 * EARTH_RADIUS_M)
        incidence = np.maximum(0.0, nx * dx + ny * dy + nz * dz) / np.sqrt(d2 + dz**2 + 1.0)
        strength = mean(np.maximum(direct, 0)) * 10 ** (GAMMA_DB / 10) * incidence * size * size / nz / (4 * math.pi)
        return np.stack([z, nx, ny, strength], axis=-1).astype("<f4")

    def compute(self, engine: Engine, request: dict, out: Path, cancel: threading.Event) -> None:
        """Fill in ``power`` once every tile has been put."""
        direct = np.where(self.level == NO_SIGNAL, -1.0, 10.0 ** (self.level / 100.0)).astype("<f4")
        ground = self.ground()
        files = {
            "ground": ground,
            "direct": direct,
            "patches": self.patches(ground, direct, request["tx_height_m"]),
        }
        paths = {name: out / f"scatter_{name}.bin" for name in (*files, "out")}
        try:
            for name, data in files.items():
                data.tofile(paths[name])
            args = {
                **paths,
                "kernel": engine.kernel.with_name("scatter.cl"),
                "width": self.width,
                "height": self.height,
                "per": self.per,
                "cell-m": self.cell_m,
                "rx-height-m": request["rx_height_m"],
                "wavelength-m": 299.792458 / request["frequency_mhz"],
                "curvature": 0.5 / EARTH_RADIUS_M,
                "reach-m": REACH_M,
                "floor-mw": 10 ** ((request["rx_sensitivity_dbm"] - 10) / 10),
            }
            cmd = [str(engine.binary), "--scatter", *(p for k, v in args.items() for p in (f"--{k}", str(v)))]
            log = out / "scatter.log"
            with log.open("wb") as err:
                proc = subprocess.Popen(cmd, env=os.environ | device_env(engine.devices[0]), stderr=err)
                try:
                    while proc.poll() is None:
                        if cancel.is_set():
                            raise Cancelled()
                        time.sleep(0.05)
                finally:
                    proc.kill()
                    proc.wait()
            if proc.returncode:
                raise EngineError(f"scatter runner exited ({proc.returncode}): {log.read_text(errors='replace').strip()}")
            log.unlink()
            self.power = np.fromfile(paths["out"], dtype="<f4").reshape(self.height, self.width)
        finally:
            for p in paths.values():
                p.unlink(missing_ok=True)

    def add_to(self, signal: np.ndarray, tile: Tile) -> None:
        """Add the scattered power to a tile of levels (dBm x 10), in place."""

        def around(start: int, count: int, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
            at = np.clip((np.arange(start, start + count) - self.n // 2) / self.n, 0, size - 1)
            low = np.minimum(at.astype(np.int64), max(0, size - 2))
            return low, np.minimum(low + 1, size - 1), (at - low).astype(np.float32)

        r0, r1, fr = around(tile.y0, tile.height, self.height)
        c0, c1, fc = around(tile.x0, tile.width, self.width)
        rows = self.power[r0] * (1 - fr)[:, None] + self.power[r1] * fr[:, None]
        extra = rows[:, c0] * (1 - fc) + rows[:, c1] * fc
        hit = (signal != NO_SIGNAL) & (extra > 0)
        # Deep shadow goes down to -3276.7 dBm: in this form it underflows to zero
        # power, where the inverse would overflow.
        level = signal[hit].astype(np.float64)
        total = 100.0 * np.log10(10.0 ** (level / 100.0) + extra[hit])
        signal[hit] = np.clip(np.rint(total), NO_SIGNAL + 1, 32767).astype(np.int16)
