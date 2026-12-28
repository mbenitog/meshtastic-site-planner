"""Height profile between two points, on the same surface coverage runs use."""

from __future__ import annotations

import math
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from .geo import crs_for, to_xy
from .ign import BLOCK_CELLS
from .surface import CLEARING_M, SurfaceBuilder, SurfaceMode

MAX_POINTS = 1200


def terrain_profile(
    builder: SurfaceBuilder,
    start: tuple[float, float],
    end: tuple[float, float],
    mode: SurfaceMode,
    resolution: float,
) -> dict:
    """Surface and bare ground from ``start`` to ``end`` (lat, lon). The path is
    read cell by cell; when that gives more than MAX_POINTS, each point returned
    is the highest of its stretch, so no obstacle is lost."""
    crs = crs_for(*start)
    (x0, y0), (x1, y1) = to_xy(*start, crs), to_xy(*end, crs)
    length = math.hypot(x1 - x0, y1 - y0)
    n = max(2, math.ceil(length / resolution) + 1)
    t = np.linspace(0.0, 1.0, n)
    col = np.floor((x0 + (x1 - x0) * t) / resolution).astype(np.int64)
    row = np.floor((y0 + (y1 - y0) * t) / resolution).astype(np.int64)
    blocks, which = np.unique(np.stack([col // BLOCK_CELLS, row // BLOCK_CELLS]), axis=1, return_inverse=True)
    which = which.ravel()
    surface, ground = np.zeros(n), np.zeros(n)

    def read(i: int) -> None:
        bx, by = (int(v) for v in blocks[:, i])
        here = np.nonzero(which == i)[0]
        # Rows of a block run north to south.
        cell = BLOCK_CELLS - 1 - (row[here] - by * BLOCK_CELLS), col[here] - bx * BLOCK_CELLS
        surf, _, bare, canopy = builder.compose_block(crs, bx, by, mode, resolution)
        surface[here], ground[here] = surf[cell], bare[cell]
        if canopy is not None:  # coverage runs clear the trees around the mast
            surface[here] -= np.where(t[here] * length <= CLEARING_M, canopy[cell], 0)

    with ThreadPoolExecutor(8) as pool:
        list(pool.map(read, range(blocks.shape[1])))

    keep = np.arange(n)
    if n > MAX_POINTS:
        # Both ends stay as they are: the antennas stand on them.
        inner = np.array_split(np.arange(1, n - 1), MAX_POINTS - 2)
        keep = np.array([0, *(part[np.argmax(surface[part])] for part in inner), n - 1])
    return {
        "resolution_m": resolution,
        "distance_m": np.round(t[keep] * length, 1).tolist(),
        "surface_m": np.round(surface[keep], 1).tolist(),
        "ground_m": np.round(ground[keep], 1).tolist(),
    }
