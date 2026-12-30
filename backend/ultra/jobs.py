"""Job store and execution. Jobs run one at a time, in order: each one already
uses every GPU and the full download allowance."""

from __future__ import annotations

import json
import logging
import os
import queue
import shutil
import threading
import time
from pathlib import Path
from uuid import uuid4

from .artifacts import build_surface_artifact, load_surface_artifact, write_json
from .coverage import Coverage, compute_coverage, write_preview
from .engine import find_engine
from .network import find_best_sites
from .signalfile import forget_signals
from .surface import VEGETATION_MODES, Cancelled, SurfaceBuilder, resolution_for

logger = logging.getLogger("uvicorn.error")

JOB_ROOT = Path(os.environ.get("ULTRA_JOB_DIR", ".cache/ultra-jobs"))
# Bump when results stop being comparable with earlier ones.
RESULT_VERSION = 3
ACTIVE = {"queued", "building_surface", "running_native"}
READY = "coverage_ready"

surface_builder = SurfaceBuilder()
jobs: dict[str, dict] = {}
_cancels: dict[str, threading.Event] = {}
_queue: queue.SimpleQueue = queue.SimpleQueue()
_lock = threading.RLock()
_thread: threading.Thread | None = None


def job_dir(job_id: str) -> Path:
    return JOB_ROOT / job_id


def persist(job_id: str) -> None:
    job_dir(job_id).mkdir(parents=True, exist_ok=True)
    write_json(job_dir(job_id) / "job.json", jobs[job_id])


def load_all() -> None:
    """Read jobs left by an earlier run of the server."""
    for path in JOB_ROOT.glob("*/job.json"):
        try:
            job = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if path.parent.name in jobs:
            continue
        if job.get("version") != RESULT_VERSION:
            shutil.rmtree(path.parent, ignore_errors=True)  # unusable now, and large
            continue
        if job["status"] in ACTIVE:
            job |= {"status": "failed", "error": "The server stopped while this job was running."}
        job["request"].setdefault("rough_terrain", False)  # older than the option
        jobs[path.parent.name] = job


def submit(kind: str, request: dict) -> str:
    """Queue a job and return its id. An identical one is reused: as is when it
    finished, or continued from where it stopped when it did not."""
    with _lock:
        for job_id, job in jobs.items():
            if job["kind"] == kind and job["request"] == request:
                complete = job["status"] == READY and (
                    kind != "coverage" or (job_dir(job_id) / "coverage.meta.json").exists()
                )
                if complete or (job["status"] in ACTIVE and not job["cancel_requested"]):
                    return job_id
                if job["status"] not in ACTIVE:
                    break
        else:
            job_id = str(uuid4())
        jobs[job_id] = {
            "version": RESULT_VERSION,
            "kind": kind,
            "status": "queued",
            "request": request,
            "message": "Waiting for its turn.",
            "cancel_requested": False,
            "created": time.time(),
            "progress": {"phase": "terrain", "fraction": 0.0},
        }
        _cancels[job_id] = threading.Event()
        persist(job_id)
        _queue.put(job_id)
        _ensure_thread()
        return job_id


def cancel(job_id: str) -> None:
    with _lock:
        job = jobs[job_id]
        if job["status"] not in ACTIVE:
            return
        job["cancel_requested"] = True
        if job["status"] == "queued":
            job |= {"status": "cancelled", "message": "Cancelled."}
        persist(job_id)
        _cancels[job_id].set()


def delete(job_id: str) -> None:
    """Forget a job and free its disk space; a running one is cancelled."""
    cancel(job_id)
    with _lock:
        if jobs[job_id]["status"] in ACTIVE:
            jobs[job_id]["delete"] = True  # run() does it once the work stops
        else:
            _remove(job_id)


def _remove(job_id: str) -> None:
    with _lock:
        jobs.pop(job_id, None)
        _cancels.pop(job_id, None)
    shutil.rmtree(job_dir(job_id), ignore_errors=True)
    forget_signals()


def _ensure_thread() -> None:
    global _thread
    if _thread is None or not _thread.is_alive():
        _thread = threading.Thread(target=_loop, name="ultra-jobs", daemon=True)
        _thread.start()


def _loop() -> None:
    while True:
        job_id = _queue.get()
        if jobs.get(job_id, {}).get("status") == "queued":
            run(job_id)


def run(job_id: str) -> None:
    job = jobs[job_id]
    try:
        _execute(job_id, job, _cancels[job_id])
        job |= {"status": READY, "message": "Done.", "progress": {"phase": "finalize", "fraction": 1.0}}
        job.pop("error", None)
    except Cancelled:
        _drop_surface(job_dir(job_id))
        job |= {"status": "cancelled", "message": "Cancelled."}
    except Exception as exc:  # noqa: BLE001 - reported to the user
        logger.exception("Job %s failed", job_id)
        job |= {"status": "failed", "error": str(exc), "message": str(exc)}
    if job.get("delete"):
        _remove(job_id)
    else:
        persist(job_id)


def _drop_surface(out: Path) -> None:
    """Free gigabytes: it can be composed again from the block cache in seconds."""
    for name in ("surface_i16le.bin", "vegetation_u8.bin", "surface_meta.json"):
        (out / name).unlink(missing_ok=True)


def _execute(job_id: str, job: dict, cancelled: threading.Event) -> None:
    request, out = job["request"], job_dir(job_id)
    best_site = job["kind"] == "best_site"
    radius_km = request["radius_km"] + (request["search_radius_km"] if best_site else 0.0)
    resolution = resolution_for(radius_km * 1000.0, search=best_site)
    cells = (radius_km * 2000.0 / resolution + 1) ** 2
    # Surface (2 bytes a cell), canopy (1), and the compressed result.
    canopy = request["surface_mode"] in VEGETATION_MODES
    make_room(job_id, int(cells * (3.5 if canopy else 2.5)))
    forget_signals()  # this id may be computed again
    engine = find_engine()
    started = time.perf_counter()

    def report(phase: str, start: float, share: float, message: str):
        last = 0.0

        def update(done: int, total: int) -> None:
            nonlocal last
            job["progress"] = {"phase": phase, "fraction": start + share * min(1.0, done / total)}
            job["message"] = message
            if time.monotonic() - last > 1.0:
                last = time.monotonic()
                persist(job_id)

        return update

    job["status"] = "building_surface"
    artifact = load_surface_artifact(out) or build_surface_artifact(
        surface_builder,
        out,
        lat=request["lat"],
        lon=request["lon"],
        radius_m=radius_km * 1000.0,
        mode=request["surface_mode"],
        resolution=resolution,
        progress=report("terrain", 0.0, 0.4, "Preparing the measured surface."),
        cancelled=cancelled.is_set,
    )
    surface_s = time.perf_counter() - started
    job["status"] = "running_native"
    compute = report("compute", 0.4, 0.55, f"Computing on {engine.label}.")
    if best_site:
        existing = [open_coverage(j) for j in request["existing_jobs"]]
        job["result"] = {
            "sites": find_best_sites(engine, artifact, request, existing, out, cancel=cancelled, progress=compute)
        }
    else:
        meta = compute_coverage(engine, artifact, request, out, cancel=cancelled, progress=compute)
        preview = write_preview(open_coverage(job_id, finished=False), out / "preview.bin")
        job["coverage"] = meta | {"preview": preview}
    _drop_surface(out)
    job["timing_s"] = {"surface": round(surface_s, 2), "total": round(time.perf_counter() - started, 2)}
    logger.info("Job %s (%s) finished: %s", job_id, job["kind"], job["timing_s"])


def open_coverage(job_id: str, finished: bool = True) -> Coverage:
    job = jobs.get(job_id)
    if not job or job["kind"] != "coverage" or (finished and job["status"] != READY):
        raise KeyError(job_id)
    return Coverage.open(job_dir(job_id), job["request"])


def make_room(job_id: str, needed: int) -> None:
    """Drop the oldest finished results once they exceed ULTRA_KEEP_GB, and
    refuse to start a job the disk cannot hold."""
    keep = float(os.environ.get("ULTRA_KEEP_GB", "15")) * 1e9
    in_use = set(jobs[job_id]["request"].get("existing_jobs", [])) | {job_id}

    def size(j: str) -> int:
        return sum(f.stat().st_size for f in job_dir(j).glob("*") if f.is_file())

    old = sorted((j for j in jobs if j not in in_use and jobs[j]["status"] not in ACTIVE), key=lambda j: jobs[j]["created"])
    sizes = {j: size(j) for j in old}
    total = sum(sizes.values())
    for j in old:
        if total + needed <= keep:
            break
        logger.info("Removing old result %s to make room", j)
        _remove(j)
        total -= sizes[j]
    free = shutil.disk_usage(job_dir(job_id)).free
    if free < needed + 2e9:
        raise RuntimeError(f"Not enough disk space: this job needs {needed / 1e9:.1f} GB and {free / 1e9:.1f} GB are free.")
