"""Images from coverage grids: map tiles, their combination across nodes, and
the georeferenced download."""

from __future__ import annotations

import json
import math
import struct
import zipfile
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
from pyproj import CRS

from .coverage import Coverage
from .engine import NO_SIGNAL
from .geo import to_xy

TILE_PX = 512
MERCATOR_M = 40075016.685578488

COLORMAPS: dict[str, np.ndarray] = {
    name: np.frombuffer(bytes.fromhex(lut), dtype=np.uint8).reshape(256, 3)
    for name, lut in json.loads(Path(__file__).with_name("colormaps.json").read_text()).items()
}

# Overlapping nodes: 1, 2, 3, 4 and 5 or more.
COUNT_COLORS = np.array([[230, 159, 0], [86, 180, 233], [0, 158, 115], [0, 114, 178], [75, 0, 130]], dtype=np.uint8)
GAP_COLOR = np.array([[213, 40, 40]], dtype=np.uint8)


@dataclass(frozen=True)
class Style:
    colormap: str = "plasma"
    min_dbm: float = -130.0
    max_dbm: float = -80.0
    threshold_dbm: float = -130.0


def _chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))


def encode_png(index: np.ndarray, palette: np.ndarray) -> bytes:
    """8-bit palette PNG; index 0 is transparent, index i is palette[i - 1]."""
    h, w = index.shape
    raw = np.zeros((h, w + 1), dtype=np.uint8)
    raw[:, 1:] = index
    return (
        b"\x89PNG\r\n\x1a\n"
        + _chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 3, 0, 0, 0))
        + _chunk(b"PLTE", b"\0\0\0" + palette.tobytes())
        + _chunk(b"tRNS", b"\0")
        + _chunk(b"IDAT", zlib.compress(raw, 1))
        + _chunk(b"IEND", b"")
    )


EMPTY_TILE = encode_png(np.zeros((TILE_PX, TILE_PX), dtype=np.uint8), GAP_COLOR)


@lru_cache(maxsize=32)
def _index_lut(style: Style) -> np.ndarray:
    """uint16(dBm x 10) -> palette index 1..255, 0 below the threshold."""
    dbm = np.arange(-32768, 32768) / 10.0
    t = np.clip((dbm - style.min_dbm) / max(style.max_dbm - style.min_dbm, 0.1), 0.0, 1.0)
    index = 1 + np.rint(t * 254).astype(np.uint8)
    index[dbm < style.threshold_dbm] = 0
    index[0] = 0
    return np.roll(index, -32768)


def colorize(signal: np.ndarray, style: Style) -> bytes:
    lut = COLORMAPS.get(style.colormap, COLORMAPS["plasma"])
    index = _index_lut(style)[signal.view(np.uint16)]
    return encode_png(index, lut[np.rint(np.arange(255) * 255 / 254).astype(int)])


def _tile_points(z: int, x: int, y: int, crs: str) -> tuple[np.ndarray, np.ndarray]:
    """Projected coordinates of a map tile's pixel centres. The transform is
    smooth, so it is evaluated on a coarse lattice and interpolated."""
    n = 32
    f = np.linspace(0.0, 1.0, n + 1)
    lon = (x + f) / (1 << z) * 360.0 - 180.0
    lat = np.degrees(np.arctan(np.sinh(math.pi * (1 - 2 * (y + f) / (1 << z)))))
    lon2, lat2 = np.meshgrid(lon, lat)
    px, py = to_xy(lat2, lon2, crs)
    pos = (np.arange(TILE_PX) + 0.5) / TILE_PX * n
    i = pos.astype(int)
    t = pos - i

    def expand(a: np.ndarray) -> np.ndarray:
        rows = a[i] * (1 - t)[:, None] + a[i + 1] * t[:, None]
        return rows[:, i] * (1 - t) + rows[:, i + 1] * t

    return expand(px), expand(py)


def tile_signals(covs: list[Coverage], z: int, x: int, y: int) -> list[np.ndarray]:
    """Each coverage's signal on a map tile's pixels (those that touch it)."""
    n = 1 << z
    west, east = x / n * 360.0 - 180.0, (x + 1) / n * 360.0 - 180.0
    north, south = (math.degrees(math.atan(math.sinh(math.pi * (1 - 2 * v / n)))) for v in (y, y + 1))
    spacing = MERCATOR_M / n / TILE_PX * math.cos(math.radians((north + south) / 2))
    points: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    out = []
    for c in covs:
        b = c.meta["bounds_wgs84"]
        if b["west"] >= east or b["east"] <= west or b["south"] >= north or b["north"] <= south:
            continue
        crs = c.meta["crs"]
        if crs not in points:
            points[crs] = _tile_points(z, x, y, crs)
        out.append(c.sample(*points[crs], spacing))
    return out


def render_tile(covs: list[Coverage], z: int, x: int, y: int, style: Style, mode: str = "signal") -> bytes:
    """mode ``signal``: strongest node; ``count``: how many nodes reach each
    point; ``gaps``: points within some node's radius that none reaches."""
    signals = tile_signals(covs, z, x, y)
    if not signals:
        return EMPTY_TILE
    if mode == "signal":
        return colorize(np.maximum.reduce(signals), style)
    limit = style.threshold_dbm * 10
    count = sum((s >= limit).astype(np.uint8) for s in signals)
    if mode == "count":
        return encode_png(np.minimum(count, len(COUNT_COLORS)), COUNT_COLORS)
    computed = np.maximum.reduce(signals) != NO_SIGNAL
    return encode_png((computed & (count == 0)).astype(np.uint8), GAP_COLOR)


def write_export(cov: Coverage, out: Path, style: Style, max_dim: int = 8000) -> None:
    """Zip with a PNG of the grid in its own projection, a world file and a GDAL
    sidecar naming the CRS, so GIS software places it exactly."""
    k = 0
    while max(cov.meta["width"], cov.meta["height"]) >> k > max_dim:
        k += 1
    grid = cov.signal.read_level(k)
    res = cov.meta["resolution_m"]
    size = res * (1 << k)
    left, top = cov.meta["min_x"] - res / 2, cov.meta["max_y"] + res / 2
    world = "".join(f"{v:.6f}\n" for v in (size, 0, 0, -size, left + size / 2, top - size / 2))
    srs = CRS.from_user_input(cov.meta["crs"]).to_wkt("WKT1_GDAL").replace('"', "&quot;")
    tmp = out.with_name(out.name + ".tmp")
    with zipfile.ZipFile(tmp, "w") as z:
        z.writestr("coverage.png", colorize(grid, style))
        z.writestr("coverage.pgw", world)
        z.writestr("coverage.png.aux.xml", f"<PAMDataset><SRS>{srs}</SRS></PAMDataset>\n")
    tmp.replace(out)


