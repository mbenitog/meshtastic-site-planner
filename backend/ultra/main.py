from __future__ import annotations

import logging
import os
from contextlib import asynccontextmanager
from typing import Literal

import numpy as np
from fastapi import APIRouter, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, Field

from . import jobs as store
from .coverage import Coverage
from .engine import NO_SIGNAL
from .geo import crs_for, to_latlon, to_xy
from .network import combined_stats, compare_measurements
from .profile import terrain_profile
from .render import Style, render_tile, write_export
from .ign import IgnError
from .surface import (
    MAX_RADIUS_KM, SRC_BUILDINGS, SRC_MDS05, SRC_VEGETATION, SRC_WORLD, SurfaceMode, resolution_for,
)  # fmt: skip

ULTRA_API_PREFIX = os.environ.get("ULTRA_API_PREFIX", "/ultra-api").rstrip("/")

router = APIRouter()


class Point(BaseModel):
    lat: float = Field(..., ge=-85, le=85)
    lon: float = Field(..., ge=-180, le=180)


class UltraJobRequest(Point):
    radius_km: float = Field(..., gt=0, le=MAX_RADIUS_KM)
    frequency_mhz: float = Field(..., gt=20, le=20000)
    tx_height_m: float = Field(..., ge=0)
    rx_height_m: float = Field(..., ge=0)
    tx_power_w: float = Field(..., gt=0)
    tx_gain_dbi: float = 0.0
    rx_gain_dbi: float = 0.0
    system_loss_db: float = Field(0.0, ge=0)
    calibration_db: float = Field(0.0, ge=-60, le=60)  # added to every predicted level
    rx_sensitivity_dbm: float = -130.0
    ground_dielectric: float = 15.0
    ground_conductivity: float = 0.005
    atmosphere_bending: float = 301.0
    radio_climate: int = Field(5, ge=1, le=7)
    polarization: int = Field(1, ge=0, le=1)
    confidence: float = Field(0.95, gt=0, le=1)
    reliability: float = Field(0.95, gt=0, le=1)
    surface_mode: SurfaceMode = "lod_dtm_plus_buildings"
    # Ridges between the first and the last, and scattering on slopes. Slower,
    # needs a GPU; the search for sites ignores it.
    rough_terrain: bool = False


class BestSiteRequest(UltraJobRequest):
    """``lat``/``lon`` is the centre of the area where the node may go."""

    search_radius_km: float = Field(..., gt=0, le=15)
    existing_jobs: list[str] = Field(default_factory=list, max_length=50)
    max_results: int = Field(5, ge=1, le=20)


class Measurement(Point):
    rssi: float | None = None
    snr: float | None = None


class MeasurementsRequest(BaseModel):
    points: list[Measurement] = Field(..., min_length=1, max_length=50_000)


class ProfileRequest(Point):
    to: Point
    surface_mode: SurfaceMode = "lod_dtm_plus_buildings"
    radius_km: float | None = Field(None, gt=0, le=MAX_RADIUS_KM)  # of the run to match in detail


def _job(job_id: str) -> dict:
    job = store.jobs.get(job_id)
    if not job:
        raise HTTPException(404, "job not found")
    return job


def _coverage(job_id: str) -> Coverage:
    try:
        return store.open_coverage(job_id)
    except (KeyError, OSError):
        raise HTTPException(404, f"no finished coverage {job_id}") from None


def _coverages(ids: str) -> list[Coverage]:
    return [_coverage(i) for i in dict.fromkeys(ids.split(",")) if i]


def _public(job_id: str) -> dict:
    return {"job_id": job_id, **_job(job_id)}


@router.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@router.post("/elevation/probe")
def elevation_probe(p: Point) -> dict:
    """Ground and surface height at a point, and the tallest thing nearby."""
    try:
        grid = store.surface_builder.build(lat=p.lat, lon=p.lon, radius_m=35.0)
    except Exception as exc:  # noqa: BLE001 - shown next to the marker
        return {"available": False, "lat": p.lat, "lon": p.lon, "error": str(exc)}
    x, y = to_xy(p.lat, p.lon, grid.crs)
    col, row = round((x - grid.min_x) / grid.resolution_m), round((grid.max_y - y) / grid.resolution_m)
    surface, ground = float(grid.values[row, col]), float(grid.terrain[row, col])
    names = {
        SRC_BUILDINGS: "2.5 m LiDAR (mdsn_e025)",
        SRC_VEGETATION: "2.5 m vegetation (mdsn_v025)",
        SRC_MDS05: "5 m surface (mds05)",
        SRC_WORLD: "30 m world terrain",
    }
    nearby = None
    r, c = np.unravel_index(np.argmax(grid.values), grid.values.shape)
    top = float(grid.values[r, c])
    tx, ty = grid.min_x + c * grid.resolution_m, grid.max_y - r * grid.resolution_m
    distance = float(np.hypot(tx - x, ty - y))
    if top - surface >= 3.0 and distance >= 2.0:
        lat, lon = to_latlon(tx, ty, grid.crs)
        nearby = {
            "elevation_m": round(top, 1),
            "distance_m": round(distance, 1),
            "height_above_point_m": round(top - surface, 1),
            "lat": round(lat, 6),
            "lon": round(lon, 6),
        }
    return {
        "available": True,
        "lat": p.lat,
        "lon": p.lon,
        "ground_m": round(ground, 1),
        "surface_m": round(surface, 1),
        "structure_m": round(max(0.0, surface - ground), 1),
        "source": names.get(int(grid.sources[row, col]), "Bare ground"),
        "nearby_structure": nearby,
    }


@router.post("/ultra/profile")
def profile(p: ProfileRequest) -> dict:
    crs = crs_for(p.lat, p.lon)
    (x0, y0), (x1, y1) = to_xy(p.lat, p.lon, crs), to_xy(p.to.lat, p.to.lon, crs)
    distance = float(np.hypot(x1 - x0, y1 - y0))
    if not distance <= MAX_RADIUS_KM * 1000 * 1.01:
        raise HTTPException(400, f"The point is more than {MAX_RADIUS_KM:.0f} km away.")
    resolution = resolution_for(p.radius_km * 1000 if p.radius_km else distance)
    try:
        return terrain_profile(store.surface_builder, (p.lat, p.lon), (p.to.lat, p.to.lon), p.surface_mode, resolution)
    except IgnError as exc:
        raise HTTPException(502, str(exc)) from None


@router.get("/ultra/signal")
def signal_at(
    jobs: str,
    lat: float = Query(..., ge=-85, le=85),
    lon: float = Query(..., ge=-180, le=180),
) -> dict:
    """Level (dBm) of each finished job at a point; null outside its radius."""
    levels = {}
    for job_id in dict.fromkeys(filter(None, jobs.split(","))):
        cov = _coverage(job_id)
        x, y = to_xy(np.array([lat]), np.array([lon]), cov.meta["crs"])
        value = int(cov.sample(x, y, cov.meta["resolution_m"])[0])
        levels[job_id] = None if value == NO_SIGNAL else value / 10
    return {"dbm": levels}


@router.post("/ultra/jobs")
def create_job(payload: UltraJobRequest) -> dict:
    return _public(store.submit("coverage", payload.model_dump()))


@router.post("/ultra/best-site")
def create_best_site_job(payload: BestSiteRequest) -> dict:
    for job_id in payload.existing_jobs:
        _coverage(job_id)
    return _public(store.submit("best_site", payload.model_dump()))


@router.get("/ultra/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    return _public(job_id)


@router.delete("/ultra/jobs/{job_id}", status_code=204)
def delete_job(job_id: str) -> None:
    _job(job_id)
    store.delete(job_id)


@router.post("/ultra/jobs/{job_id}/cancel")
def cancel_job(job_id: str) -> dict:
    _job(job_id)
    store.cancel(job_id)
    return _public(job_id)


@router.get("/ultra/jobs/{job_id}/preview")
def get_preview(job_id: str) -> Response:
    """int16 dBm x 10 lat/lon grid described by ``coverage.preview``."""
    return FileResponse(_coverage(job_id).dir / "preview.bin", media_type="application/octet-stream")


def _style(cmap: str, min_dbm: float, max_dbm: float, threshold: float) -> Style:
    return Style(cmap, min_dbm, max_dbm, threshold)


@router.get("/ultra/jobs/{job_id}/export.zip")
def export_zip(
    job_id: str,
    cmap: str = "plasma",
    min_dbm: float = Query(-130.0, alias="min"),
    max_dbm: float = Query(-80.0, alias="max"),
    threshold: float = -130.0,
) -> Response:
    cov = _coverage(job_id)
    out = cov.dir / "export.zip"
    write_export(cov, out, _style(cmap, min_dbm, max_dbm, threshold))
    return FileResponse(out, media_type="application/zip", filename="coverage.zip")


@router.post("/ultra/jobs/{job_id}/measurements")
def measurements(job_id: str, payload: MeasurementsRequest) -> dict:
    cov = _coverage(job_id)
    points = [p.model_dump() for p in payload.points]
    return compare_measurements(cov, points, _job(job_id)["request"]["calibration_db"])


@router.get("/ultra/tiles/{z}/{x}/{y}.png")
def map_tile(
    z: int,
    x: int,
    y: int,
    jobs: str,
    mode: Literal["signal", "count", "gaps"] = "signal",
    cmap: str = "plasma",
    min_dbm: float = Query(-130.0, alias="min"),
    max_dbm: float = Query(-80.0, alias="max"),
    threshold: float = -130.0,
) -> Response:
    """512 px web-mercator tile of one or several coverages (comma-separated)."""
    if not (0 <= z <= 22 and 0 <= x < 1 << z and 0 <= y < 1 << z):
        raise HTTPException(404, "no such tile")
    png = render_tile(_coverages(jobs), z, x, y, _style(cmap, min_dbm, max_dbm, threshold), mode)
    return Response(png, media_type="image/png", headers={"Cache-Control": "public, max-age=86400"})


@router.get("/ultra/combined/stats")
def get_combined_stats(jobs: str, threshold: float = -130.0) -> dict:
    covs = _coverages(jobs)
    if not covs:
        raise HTTPException(422, "no jobs given")
    return combined_stats(covs, threshold)


class PollingLogFilter(logging.Filter):
    """Keep progress polling and map tiles out of the access log."""

    def filter(self, record: logging.LogRecord) -> bool:
        msg = record.getMessage()
        return not ("GET " in msg and "/ultra/" in msg and " 200" in msg)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logging.getLogger("uvicorn.access").addFilter(PollingLogFilter())
    store.load_all()
    yield


app = FastAPI(title="Meshtastic Site Planner Ultra DSM Backend", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])
app.include_router(router, prefix=ULTRA_API_PREFIX)
if ULTRA_API_PREFIX:
    app.include_router(router)
