"""IGN elevation layers, downloaded and cached in fixed blocks of 1000 x 1000
cells: 2.5 km at full detail, larger for coarser grids (the server then picks
the nearest original cell, which leaves heights unbiased).

Every request covers a block whose corners are multiples of its size and asks the
server for an exact cell size. That matters for two reasons:

* Blocks do not depend on where the transmitter is, so moving it (or planning a
  neighbouring site) reuses what is already on disk.
* Without ``scalesize`` the WCS stretches cells to fit the box (2.5024 m...) and
  for non-square boxes answers with ``dx``/``dy`` instead of ``cellsize``.

A failed download is an error, never "no data": treating the two alike is how
buildings used to vanish from a surface without anyone noticing.
"""

from __future__ import annotations

import gzip
import logging
import math
import os
import struct
import threading
import time
import zlib
from pathlib import Path

import httpx
import numpy as np

logger = logging.getLogger("uvicorn.error")

BLOCK_CELLS = 1000
NATIVE_M = 2.5
MDS_URL = "https://wcs-mds.idee.es/mds"
MDT_URL = "https://servicios.idee.es/wcs-inspire/mdt"
WORLD_URL = "https://elevation-tiles-prod.s3.amazonaws.com/skadi"
EPSG_URI = "http://www.opengis.net/def/crs/EPSG/0/"

# Finest useful cell of each layer, metres.
#   dtm: bare-earth height, 5 m source interpolated to 2.5 m by the server
#   mdsn_e025 / mdsn_v025: building / vegetation height above ground, 2.5 m
#   mds05: absolute surface height, 5 m
LAYERS = {"dtm": 2.5, "mdsn_e025": 2.5, "mdsn_v025": 2.5, "mds05": 5.0}


def block_cells(layer: str, res: float) -> int:
    """Cells per side of a layer's block in a grid of ``res`` metres."""
    return round(BLOCK_CELLS * res / max(res, LAYERS[layer]))

RETRIES = 5


class IgnError(RuntimeError):
    pass


def parse_tiff(data: bytes, cells: int) -> np.ndarray:
    """Read the plain TIFF the WCS returns (one uncompressed int16 band, whole
    metres) as a square float32 array, row 0 = north. The service also offers
    text with decimals, but takes about five times longer to produce it."""
    if data[:4] != b"II*\0":
        raise ValueError(f"not a TIFF: {data[:200]!r}")
    try:
        (at,) = struct.unpack_from("<I", data, 4)
        (count,) = struct.unpack_from("<H", data, at)
        tags = {}
        for i in range(count):
            tag, kind, n, value = struct.unpack_from("<HHII", data, at + 2 + 12 * i)
            tags[tag] = (n, value & 0xFFFF if kind == 3 and n == 1 else value)
        layout = [tags[t][1] for t in (256, 257, 258, 259, 277, 339)]
        if layout != [cells, cells, 16, 1, 1, 2]:
            raise ValueError(f"expected {cells}x{cells} plain int16, got {layout}")

        def numbers(tag: int) -> list[int]:
            n, value = tags[tag]
            return [value] if n == 1 else np.frombuffer(data, "<u4", n, value).tolist()

        strips = zip(numbers(273), numbers(279))
        arr = np.frombuffer(b"".join(data[o : o + size] for o, size in strips), "<i2")
    except (struct.error, KeyError) as exc:
        raise ValueError(f"damaged TIFF: {exc!r}") from exc
    rps = tags.get(278, (1, cells))[1]
    if rps <= 0:
        raise ValueError(f"invalid RowsPerStrip: {rps}")
    padded = -(-cells // rps) * rps * cells
    if not (cells * cells <= arr.size <= padded):
        raise ValueError(f"expected {cells * cells} values, got {arr.size}")
    arr = arr[: cells * cells]
    # Fill values are far below any real height.
    return np.where(arr > -1000, arr, 0).astype(np.float32).reshape(cells, cells)


class IgnClient:
    def __init__(self, cache_dir: str | Path = ".cache/ign-blocks") -> None:
        self.cache_dir = Path(cache_dir)
        self.concurrency = int(os.environ.get("IGN_DOWNLOAD_CONCURRENCY", "32"))
        self._http: httpx.Client | None = None
        self._lock = threading.Lock()
        self._world: dict[tuple[int, int], np.ndarray | None] = {}
        self._world_lock = threading.Lock()

    def _client(self) -> httpx.Client:
        with self._lock:
            if self._http is None:
                self._http = httpx.Client(
                    headers={"User-Agent": "Mozilla/5.0"},
                    timeout=httpx.Timeout(60.0, pool=None),
                    limits=httpx.Limits(max_connections=self.concurrency),
                    follow_redirects=True,
                )
            return self._http

    def block(self, layer: str, crs: str, bx: int, by: int, res: float = NATIVE_M) -> np.ndarray:
        """Block (bx, by) of a layer: a float32 array, row 0 = north. Blocks
        that are entirely zero (sea, or never surveyed) come back empty.

        On disk: zlib-compressed int16 in steps of 0.2 m (reaches 6500 m)."""
        path = self.cache_dir / crs.replace(":", "") / (layer if res == NATIVE_M else f"{layer}_{res:g}m") / f"{bx}_{by}.z"
        n = block_cells(layer, res)
        try:
            raw = zlib.decompress(path.read_bytes())
            if not raw:
                return np.zeros((0, 0), dtype=np.float32)
            return np.frombuffer(raw, dtype="<i2").reshape(n, n) * np.float32(0.2)
        except FileNotFoundError:
            pass
        except (ValueError, zlib.error) as exc:
            logger.warning("Discarding unreadable IGN cache block %s: %s", path, exc)
        arr = self._download(layer, crs, bx, by, res)
        packed = np.rint(arr * 5.0).astype("<i2")
        if not packed.any():
            packed = packed[:0]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_bytes(zlib.compress(packed.tobytes(), 1))
        tmp.replace(path)
        return packed * np.float32(0.2) if packed.size else np.zeros((0, 0), dtype=np.float32)

    def _download(self, layer: str, crs: str, bx: int, by: int, res: float) -> np.ndarray:
        size = round(BLOCK_CELLS * res)
        x0, y0 = bx * size, by * size
        epsg = crs.split(":")[1]
        base, coverage = (MDT_URL, f"Elevacion{epsg}_5") if layer == "dtm" else (MDS_URL, layer)
        n = block_cells(layer, res)
        url = (
            f"{base}?service=WCS&version=2.0.1&request=GetCoverage&coverageId={coverage}"
            f"&subset=x({x0},{x0 + size})&subset=y({y0},{y0 + size})"
            f"&subsettingcrs={EPSG_URI}{epsg}&outputcrs={EPSG_URI}{epsg}"
            f"&scalesize=x({n}),y({n})&format=image/tiff"
        )
        arr = self._fetch(url, f"IGN {layer} block {bx},{by}", lambda r: parse_tiff(r.content, n))
        return np.zeros((0, 0), dtype=np.float32) if arr is None else arr

    def _fetch(self, url: str, what: str, parse):
        """GET with retries; None where the service has nothing."""
        error: Exception | None = None
        for attempt in range(RETRIES):
            if attempt:
                time.sleep(min(8.0, 2.0 ** (attempt - 1)))
            try:
                r = self._client().get(url)
                if r.status_code == 404 or (r.status_code >= 400 and _is_out_of_extent(r.text)):
                    return None
                r.raise_for_status()
                return parse(r)
            except (httpx.HTTPError, ValueError, OSError, EOFError) as exc:
                error = exc
        raise IgnError(
            f"Could not download {what} after {RETRIES} attempts: {error}. "
            "What was already downloaded is cached; run the job again to continue."
        )

    def world_heights(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """Bare-earth height from the global 30 m model (SRTM and others), for
        land outside Spain. Sea and unknown places are 0."""
        out = np.zeros(lat.shape, dtype=np.float32)
        la, lo = np.floor(lat).astype(int), np.floor(lon).astype(int)
        for a, b in {*zip(la.ravel().tolist(), lo.ravel().tolist())}:
            here = (la == a) & (lo == b)
            tile = self._world_tile(a, b)
            if tile is None:
                continue
            n = tile.shape[0] - 1
            row = np.rint((a + 1 - lat[here]) * n).astype(int)
            col = np.rint((lon[here] - b) * n).astype(int)
            out[here] = np.maximum(tile[row, col], 0)
        return out

    def _world_tile(self, lat: int, lon: int) -> np.ndarray | None:
        with self._world_lock:  # several blocks need the same tile at once
            return self._load_world_tile(lat, lon)

    def _load_world_tile(self, lat: int, lon: int) -> np.ndarray | None:
        if (lat, lon) in self._world:
            return self._world[lat, lon]
        row = f"{'N' if lat >= 0 else 'S'}{abs(lat):02d}"
        name = f"{row}{'E' if lon >= 0 else 'W'}{abs(lon):03d}"
        path = self.cache_dir / "world" / f"{name}.hgt.gz"
        if not path.exists():
            def check(r: httpx.Response) -> bytes:
                gzip.decompress(r.content)
                return r.content

            data = self._fetch(f"{WORLD_URL}/{row}/{name}.hgt.gz", f"terrain tile {name}", check)
            path.parent.mkdir(parents=True, exist_ok=True)
            tmp = path.with_suffix(".tmp")
            tmp.write_bytes(data or b"")
            tmp.replace(path)
        raw = path.read_bytes()
        tile = None
        if raw:
            tile = np.frombuffer(gzip.decompress(raw), dtype=">i2")
            tile = tile.reshape(math.isqrt(tile.size), -1)
        self._world[lat, lon] = tile
        while len(self._world) > 12:
            self._world.pop(next(iter(self._world)))
        return tile


def _is_out_of_extent(body: str) -> bool:
    return "ExtentError" in body or "does not intersect" in body
