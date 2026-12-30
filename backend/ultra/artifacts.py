from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .geo import PENINSULA, to_latlon
from .surface import SRC_BUILDINGS, SRC_DTM, SRC_MDS05, SRC_VEGETATION, SRC_WORLD, SurfaceBuilder, SurfaceGrid, SurfaceMode


def sanitize_for_json(data: Any) -> Any:
    """Recursively convert NaN and Infinity floats to None (JSON null)."""
    if isinstance(data, (float, np.floating)):
        return float(data) if math.isfinite(data) else None
    if isinstance(data, np.integer):
        return int(data)
    if isinstance(data, dict):
        return {k: sanitize_for_json(v) for k, v in data.items()}
    if isinstance(data, (list, tuple)):
        return [sanitize_for_json(v) for v in data]
    return data


def write_json(path: Path, data: Any) -> None:
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(sanitize_for_json(data), indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


SOURCE_LABELS = {
    SRC_DTM: "dtm_only",
    SRC_BUILDINGS: "dtm_plus_mdsn_e025",
    SRC_VEGETATION: "dtm_plus_mdsn_v025",
    SRC_MDS05: "dtm_plus_mds05",
    SRC_WORLD: "world_30m",
}


@dataclass(frozen=True)
class SurfaceArtifact:
    """Projected int16 (metres) surface on disk, row 0 = north."""

    path: str
    width: int
    height: int
    resolution_m: float
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    bounds_wgs84: dict[str, float]
    corners_wgs84: list[list[float]]  # NW, NE, SE, SW as [lon, lat]
    mode: str
    crs: str = PENINSULA
    source_counts: dict[str, int] = field(default_factory=dict)
    vegetation_path: str | None = None  # uint8 canopy height, same grid

    def cell_of(self, x: float, y: float) -> tuple[int, int]:
        """(col, row) of the cell containing a projected point, clamped."""
        col = int(round((x - self.min_x) / self.resolution_m))
        row = int(round((self.max_y - y) / self.resolution_m))
        return max(0, min(self.width - 1, col)), max(0, min(self.height - 1, row))


def load_surface_artifact(out_dir: Path) -> SurfaceArtifact | None:
    """Reuse a finished surface; the metadata is written last."""
    meta, data = out_dir / "surface_meta.json", out_dir / "surface_i16le.bin"
    try:
        art = SurfaceArtifact(**{**json.loads(meta.read_text(encoding="utf-8")), "path": str(data)})
        return art if data.stat().st_size == art.width * art.height * 2 else None
    except (OSError, ValueError, TypeError):
        return None


def build_surface_artifact(
    builder: SurfaceBuilder,
    out_dir: Path,
    *,
    lat: float,
    lon: float,
    radius_m: float,
    mode: SurfaceMode,
    resolution: float | None = None,
    progress=None,
    cancelled=lambda: False,
) -> SurfaceArtifact:
    out_dir.mkdir(parents=True, exist_ok=True)
    data = out_dir / "surface_i16le.bin"
    veg = out_dir / "vegetation_u8.bin"

    def allocate(shape: tuple[int, int], dtype: str) -> np.ndarray:
        return np.memmap(veg if dtype == "u1" else data, dtype=dtype, mode="w+", shape=shape)

    grid = builder.build(
        lat=lat, lon=lon, radius_m=radius_m, mode=mode, resolution=resolution,
        allocate=allocate, progress=progress, cancelled=cancelled,
    )
    return describe_surface(grid, data, out_dir / "surface_meta.json", veg if grid.vegetation is not None else None)


def describe_surface(grid: SurfaceGrid, data: Path, meta: Path, veg: Path | None = None) -> SurfaceArtifact:
    # Grid coordinates are cell centres; overlays need the outer pixel edges.
    half = grid.resolution_m / 2.0
    w, e, s, n = grid.min_x - half, grid.max_x + half, grid.min_y - half, grid.max_y + half
    corners = [to_latlon(x, y, grid.crs) for x, y in ((w, n), (e, n), (e, s), (w, s))]
    lats, lons = [c[0] for c in corners], [c[1] for c in corners]
    artifact = SurfaceArtifact(
        path=str(data),
        width=grid.width,
        height=grid.height,
        resolution_m=grid.resolution_m,
        min_x=grid.min_x,
        min_y=grid.min_y,
        max_x=grid.max_x,
        max_y=grid.max_y,
        bounds_wgs84={"north": max(lats), "south": min(lats), "east": max(lons), "west": min(lons)},
        corners_wgs84=[[lon, lat] for lat, lon in corners],
        mode=grid.mode,
        crs=grid.crs,
        source_counts={SOURCE_LABELS[k]: v for k, v in grid.source_counts.items()},
        vegetation_path=str(veg) if veg else None,
    )
    write_json(meta, asdict(artifact))
    return artifact
