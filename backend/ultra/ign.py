"""IGN elevation layers, downloaded and cached in fixed 2.5 km blocks.

Every request covers a block whose corners are multiples of 2500 m and asks the
server for an exact cell size. That matters for two reasons:

* Blocks do not depend on where the transmitter is, so moving it (or planning a
  neighbouring site) reuses what is already on disk.
* Without ``scalesize`` the WCS stretches cells to fit the box (2.5024 m...) and
  for non-square boxes answers with ``dx``/``dy`` instead of ``cellsize``.

A failed download is an error, never "no data": treating the two alike is how
buildings used to vanish from a surface without anyone noticing.
"""

from __future__ import annotations

import logging
import os
import re
import threading
import time
import zlib
from pathlib import Path

import httpx
import numpy as np

logger = logging.getLogger("uvicorn.error")

BLOCK_M = 2500
MDS_URL = "https://wcs-mds.idee.es/mds"
MDT_URL = "https://servicios.idee.es/wcs-inspire/mdt"
EPSG_URI = "http://www.opengis.net/def/crs/EPSG/0/"

# Cells per block side of each layer.
#   dtm: bare-earth height, 5 m source interpolated to 2.5 m by the server
#   mdsn_e025 / mdsn_v025: building / vegetation height above ground, 2.5 m
#   mds05: absolute surface height, 5 m
LAYERS = {"dtm": 1000, "mdsn_e025": 1000, "mdsn_v025": 1000, "mds05": 500}

RETRIES = 5


class IgnError(RuntimeError):
    pass


def parse_arcgrid(text: str, cells: int) -> np.ndarray:
    """Parse a WCS ArcGrid answer (optionally multipart) into a square array,
    row 0 = north."""
    m = re.search(r"^ncols\s", text, re.MULTILINE | re.IGNORECASE)
    if not m:
        raise ValueError(f"not an ArcGrid: {text[:200]!r}")
    header: dict[str, float] = {}
    pos = m.start()
    while True:
        nl = text.find("\n", pos)
        if nl == -1:
            break
        parts = text[pos:nl].split()
        if len(parts) != 2 or not parts[0][0].isalpha():
            break
        header[parts[0].lower()] = float(parts[1])
        pos = nl + 1
    if (header.get("ncols"), header.get("nrows")) != (cells, cells):
        raise ValueError(f"expected a {cells}x{cells} grid, got header {header}")
    end = text.find("\n--", pos)
    arr = np.array(text[pos : end if end != -1 else None].split(), dtype=np.float32)
    if arr.size != cells * cells:
        raise ValueError(f"expected {cells * cells} values, got {arr.size}")
    if "nodata_value" in header:
        arr[arr == np.float32(header["nodata_value"])] = 0.0
    arr[~(arr > -1000.0)] = 0.0  # undeclared fill values and NaN
    return arr.reshape(cells, cells)


class IgnClient:
    def __init__(self, cache_dir: str | Path = ".cache/ign-blocks") -> None:
        self.cache_dir = Path(cache_dir)
        self.concurrency = int(os.environ.get("IGN_DOWNLOAD_CONCURRENCY", "16"))
        self._http: httpx.Client | None = None
        self._lock = threading.Lock()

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

    def block(self, layer: str, crs: str, bx: int, by: int) -> np.ndarray:
        """Block (bx, by) of a layer: a float32 array, row 0 = north. Blocks
        that are entirely zero (sea, or never surveyed) come back empty.

        On disk: zlib-compressed int16 in steps of 0.2 m (reaches 6500 m)."""
        path = self.cache_dir / crs.replace(":", "") / layer / f"{bx}_{by}.z"
        n = LAYERS[layer]
        try:
            raw = zlib.decompress(path.read_bytes())
            if not raw:
                return np.zeros((0, 0), dtype=np.float32)
            return np.frombuffer(raw, dtype="<i2").reshape(n, n) * np.float32(0.2)
        except FileNotFoundError:
            pass
        except (ValueError, zlib.error) as exc:
            logger.warning("Discarding unreadable IGN cache block %s: %s", path, exc)
        arr = self._download(layer, crs, bx, by)
        packed = np.rint(arr * 5.0).astype("<i2")
        if not packed.any():
            packed = packed[:0]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.stem}.{os.getpid()}.{threading.get_ident()}.tmp")
        tmp.write_bytes(zlib.compress(packed.tobytes(), 1))
        tmp.replace(path)
        return packed * np.float32(0.2) if packed.size else np.zeros((0, 0), dtype=np.float32)

    def _download(self, layer: str, crs: str, bx: int, by: int) -> np.ndarray:
        x0, y0 = bx * BLOCK_M, by * BLOCK_M
        epsg = crs.split(":")[1]
        base, coverage = (MDT_URL, f"Elevacion{epsg}_5") if layer == "dtm" else (MDS_URL, layer)
        n = LAYERS[layer]
        url = (
            f"{base}?service=WCS&version=2.0.1&request=GetCoverage&coverageId={coverage}"
            f"&subset=x({x0},{x0 + BLOCK_M})&subset=y({y0},{y0 + BLOCK_M})"
            f"&subsettingcrs={EPSG_URI}{epsg}&outputcrs={EPSG_URI}{epsg}"
            f"&scalesize=x({n}),y({n})&format=application/asc"
        )
        error: Exception | None = None
        for attempt in range(RETRIES):
            if attempt:
                time.sleep(min(8.0, 2.0 ** (attempt - 1)))
            try:
                r = self._client().get(url)
                if r.status_code >= 400 and _is_out_of_extent(r.text):
                    return np.zeros((0, 0), dtype=np.float32)
                r.raise_for_status()
                return parse_arcgrid(r.text, n)
            except (httpx.HTTPError, ValueError) as exc:
                error = exc
        raise IgnError(
            f"IGN did not deliver {layer} block {bx},{by} after {RETRIES} attempts: {error}. "
            "Blocks already downloaded are cached; run the job again to continue."
        )


def _is_out_of_extent(body: str) -> bool:
    return "ExtentError" in body or "does not intersect" in body
