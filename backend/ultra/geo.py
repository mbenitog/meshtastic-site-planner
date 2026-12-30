from __future__ import annotations

from functools import lru_cache

import numpy as np
from pyproj import Transformer

PENINSULA = "EPSG:25830"  # ETRS89 / UTM 30N: mainland, Balearics, Ceuta, Melilla
CANARIAS = "EPSG:4083"  # REGCAN95 / UTM 28N


def crs_for(lat: float, lon: float) -> str:
    """Projected CRS IGN publishes its elevation grids in for this location."""
    return CANARIAS if lon < -12.0 and lat < 31.0 else PENINSULA


@lru_cache(maxsize=None)
def _transformers(crs: str) -> tuple[Transformer, Transformer]:
    return (
        Transformer.from_crs("EPSG:4326", crs, always_xy=True),
        Transformer.from_crs(crs, "EPSG:4326", always_xy=True),
    )


def to_xy(lat, lon, crs: str = PENINSULA):
    """WGS84 lat/lon -> projected metres. Accepts scalars or arrays."""
    x, y = _transformers(crs)[0].transform(lon, lat)
    return (x, y) if isinstance(x, np.ndarray) else (float(x), float(y))


def to_latlon(x, y, crs: str = PENINSULA):
    """Projected metres -> WGS84 (lat, lon). Accepts scalars or arrays."""
    lon, lat = _transformers(crs)[1].transform(x, y)
    return (lat, lon) if isinstance(lat, np.ndarray) else (float(lat), float(lon))
