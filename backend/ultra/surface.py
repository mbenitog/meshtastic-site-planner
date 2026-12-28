"""RF obstruction surface on IGN's national 2.5 m grid.

Cells are addressed by integer indices ``floor(x / 2.5)`` of the projected CRS,
so surfaces of different sites line up cell for cell. The grid is composed block
by block straight into the destination arrays (a memmap for full jobs), keeping
memory flat regardless of the radius.
"""

from __future__ import annotations

import concurrent.futures
import math
from dataclasses import dataclass, field
from typing import Callable, Literal

import numpy as np

from .geo import PENINSULA, crs_for, to_xy
from .ign import BLOCK_M, IgnClient

RESOLUTION_M = 2.5
BLOCK_CELLS = int(BLOCK_M / RESOLUTION_M)

SurfaceMode = Literal[
    "lod_dtm_plus_buildings",
    "lod_dtm_plus_surface",
    "dtm_plus_buildings_2_5m",
    "dtm_plus_surface_2_5m",
    "dtm_only",
]
_VEGETATION = {"lod_dtm_plus_surface", "dtm_plus_surface_2_5m"}
_STRICT = {"dtm_plus_buildings_2_5m", "dtm_plus_surface_2_5m"}

# Per-cell origin codes.
SRC_DTM, SRC_BUILDINGS, SRC_VEGETATION, SRC_MDS05 = 0, 1, 2, 3


# A mast in woodland is assumed to stand in a clearing of this radius.
CLEARING_M = 10.0


class Cancelled(Exception):
    pass


@dataclass
class SurfaceGrid:
    width: int
    height: int
    min_x: float  # centre of the west column
    min_y: float  # centre of the south row
    resolution_m: float
    mode: SurfaceMode
    values: np.ndarray
    crs: str = PENINSULA
    sources: np.ndarray | None = None
    terrain: np.ndarray | None = None
    vegetation: np.ndarray | None = None  # canopy height included in values, uint8 m
    source_counts: dict[int, int] = field(default_factory=dict)

    @property
    def max_x(self) -> float:
        return self.min_x + (self.width - 1) * self.resolution_m

    @property
    def max_y(self) -> float:
        return self.min_y + (self.height - 1) * self.resolution_m


class SurfaceBuilder:
    def __init__(self, client: IgnClient | None = None) -> None:
        self.client = client or IgnClient()

    def compose_block(
        self, crs: str, bx: int, by: int, mode: SurfaceMode
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """(surface, source codes, bare ground, canopy part of the surface)."""
        shape = (BLOCK_CELLS, BLOCK_CELLS)
        dtm = self.client.block("dtm", crs, bx, by)
        ground = dtm if dtm.size else np.zeros(shape, dtype=np.float32)
        sources = np.zeros(shape, dtype=np.uint8)
        if mode == "dtm_only":
            return ground, sources, ground, None

        buildings = self.client.block("mdsn_e025", crs, bx, by)
        # The service reports zero both for flat ground and for places that were
        # never surveyed. No buildings is plausible, no vegetation either is not:
        # only then is the block treated as unmeasured.
        vegetation = np.zeros((0, 0), dtype=np.float32)
        if mode in _VEGETATION or not buildings.size:
            vegetation = self.client.block("mdsn_v025", crs, bx, by)
        if buildings.size or vegetation.size:
            obstacle = np.zeros(shape, dtype=np.float32)
            canopy = None
            sources[:] = SRC_BUILDINGS
            if buildings.size:
                np.maximum(obstacle, buildings, out=obstacle)
            if vegetation.size and mode in _VEGETATION:
                sources[vegetation > obstacle] = SRC_VEGETATION
                canopy = np.maximum(vegetation - obstacle, 0.0)
                np.maximum(obstacle, vegetation, out=obstacle)
            return ground + obstacle, sources, ground, canopy

        if mode in _STRICT:
            return ground, sources, ground, None
        mds05 = self.client.block("mds05", crs, bx, by)
        if not mds05.size:
            return ground, sources, ground, None
        sources[:] = SRC_MDS05
        return np.maximum(ground, mds05.repeat(2, axis=0).repeat(2, axis=1)), sources, ground, None

    def build(
        self,
        *,
        lat: float,
        lon: float,
        radius_m: float,
        mode: SurfaceMode = "lod_dtm_plus_buildings",
        allocate: Callable[[tuple[int, int], str], np.ndarray] | None = None,
        progress: Callable[[int, int], None] | None = None,
        cancelled: Callable[[], bool] = lambda: False,
    ) -> SurfaceGrid:
        """Build the square surface around a point. By default the result keeps
        decimals plus per-cell sources and bare ground; with ``allocate`` it is
        written, rounded to metres, into the array ``allocate(shape, dtype)`` returns."""
        crs = crs_for(lat, lon)
        x, y = to_xy(lat, lon, crs)
        c0, c1 = math.floor((x - radius_m) / RESOLUTION_M), math.floor((x + radius_m) / RESOLUTION_M)
        r0, r1 = math.floor((y - radius_m) / RESOLUTION_M), math.floor((y + radius_m) / RESOLUTION_M)
        shape = (r1 - r0 + 1, c1 - c0 + 1)
        full = allocate is None
        values = np.zeros(shape, dtype=np.float32) if full else allocate(shape, "<i2")
        sources = np.zeros(shape, dtype=np.uint8) if full else None
        terrain = np.zeros(shape, dtype=np.float32) if full else None
        canopy = None
        if mode in _VEGETATION:
            canopy = np.zeros(shape, dtype=np.uint8) if full else allocate(shape, "u1")
        counts = np.zeros(4, dtype=np.int64)
        n = BLOCK_CELLS

        def one(bx: int, by: int) -> np.ndarray:
            if cancelled():
                raise Cancelled()
            surf, src, ground, veg = self.compose_block(crs, bx, by, mode)
            # Overlap of the block with the window; rows run north to south.
            cl, ch = max(c0, bx * n), min(c1, bx * n + n - 1)
            rl, rh = max(r0, by * n), min(r1, by * n + n - 1)
            dst = np.s_[r1 - rh : r1 - rl + 1, cl - c0 : ch - c0 + 1]
            top = by * n + n - 1
            part = np.s_[top - rh : top - rl + 1, cl - bx * n : ch - bx * n + 1]
            if full:
                values[dst], sources[dst], terrain[dst] = surf[part], src[part], ground[part]
            else:
                values[dst] = np.rint(surf[part]).astype(np.int16)
            if canopy is not None and veg is not None:
                canopy[dst] = np.clip(np.rint(veg[part]), 0, 255).astype(np.uint8)
            return np.bincount(src[part].ravel(), minlength=4)

        blocks = [(bx, by) for by in range(r0 // n, r1 // n + 1) for bx in range(c0 // n, c1 // n + 1)]
        pool = concurrent.futures.ThreadPoolExecutor(max_workers=min(self.client.concurrency, len(blocks)))
        try:
            futures = [pool.submit(one, bx, by) for bx, by in blocks]
            for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
                counts += fut.result()
                if progress:
                    progress(i, len(blocks))
        finally:
            pool.shutdown(wait=True, cancel_futures=True)

        if mode in _STRICT and not counts[SRC_BUILDINGS] + counts[SRC_VEGETATION]:
            raise RuntimeError(
                "IGN has no 2.5 m surface data here. Use one of the modes with 5 m fallback instead."
            )
        if canopy is not None:
            k = int(CLEARING_M / RESOLUTION_M)
            tr, tc = r1 - math.floor(y / RESOLUTION_M), math.floor(x / RESOLUTION_M) - c0
            near = np.s_[max(0, tr - k) : tr + k + 1, max(0, tc - k) : tc + k + 1]
            values[near] -= canopy[near].astype(values.dtype)
            canopy[near] = 0
        return SurfaceGrid(
            width=shape[1],
            height=shape[0],
            min_x=(c0 + 0.5) * RESOLUTION_M,
            min_y=(r0 + 0.5) * RESOLUTION_M,
            resolution_m=RESOLUTION_M,
            mode=mode,
            values=values,
            crs=crs,
            sources=sources,
            terrain=terrain,
            vegetation=canopy,
            source_counts={i: int(c) for i, c in enumerate(counts)},
        )
