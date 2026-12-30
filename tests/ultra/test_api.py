import io
import time
import zipfile

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.ultra.geo import to_latlon
from backend.ultra.main import app
from backend.ultra.profile import MAX_POINTS, terrain_profile
from backend.ultra.render import EMPTY_TILE
from backend.ultra.surface import SurfaceBuilder

client = TestClient(app)
LAT, LON = to_latlon(441250.0, 4476250.0)  # middle of a block, open ground
BASE = {
    "lat": LAT, "lon": LON, "radius_km": 0.5, "frequency_mhz": 869.525, "tx_height_m": 10, "rx_height_m": 1.5,
    "tx_power_w": 0.15, "tx_gain_dbi": 3, "rx_gain_dbi": 3, "rx_sensitivity_dbm": -127,
}  # fmt: skip


def run(path="/ultra-api/ultra/jobs", **changes):
    r = client.post(path, json=BASE | changes)
    assert r.status_code == 200, r.text
    job = r.json()
    deadline = time.monotonic() + 30
    while job["status"] not in ("coverage_ready", "failed", "cancelled"):
        assert time.monotonic() < deadline
        time.sleep(0.02)
        job = client.get(f"/ultra-api/ultra/jobs/{job['job_id']}").json()
    return job


def tile_of(lat, lon, z):
    n = 1 << z
    return int((lon + 180) / 360 * n), int((1 - np.arcsinh(np.tan(np.radians(lat))) / np.pi) / 2 * n)


def test_prefix_and_root():
    assert client.get("/ultra-api/health").json() == {"status": "ok"}
    assert client.get("/health").json() == {"status": "ok"}


@pytest.mark.parametrize("bad", [{"radius_km": 0}, {"radius_km": 151}, {"lat": 95}, {"surface_mode": "x"}])
def test_rejects_bad_requests(bad):
    assert client.post("/ultra-api/ultra/jobs", json=BASE | bad).status_code == 422


def test_unknown_job_is_404(service):
    for path in ("ultra/jobs/x", "ultra/jobs/x/preview", "ultra/tiles/1/0/0.png?jobs=x", "ultra/combined/stats?jobs=../x"):
        assert client.get(f"/ultra-api/{path}").status_code == 404


def test_coverage_end_to_end(service):
    job = run()
    assert job["status"] == "coverage_ready", job
    cov, jid = job["coverage"], job["job_id"]
    # Flat ground and a strong node: the whole disk is covered.
    assert cov["stats"]["coveredFraction"] > 0.99
    assert abs(cov["stats"]["areaKm2"] - np.pi * 0.25) < 0.01
    assert abs(cov["stats"]["maxRangeKm"] - 0.5) < 0.005

    p = cov["preview"]
    raw = np.frombuffer(client.get(f"/ultra-api/ultra/jobs/{jid}/preview").content, "<i2").reshape(p["height"], p["width"])
    assert raw[p["height"] // 2, p["width"] // 2] > raw[p["height"] // 2, 5]
    assert raw[0, 0] == cov["no_signal"]

    z = 15
    x, y = tile_of(LAT, LON, z)
    for mode in ("signal", "count"):
        r = client.get(f"/ultra-api/ultra/tiles/{z}/{x}/{y}.png", params={"jobs": jid, "mode": mode})
        assert r.content[:4] == b"\x89PNG" and r.content != EMPTY_TILE
    assert client.get(f"/ultra-api/ultra/tiles/{z}/0/0.png", params={"jobs": jid}).content == EMPTY_TILE

    with zipfile.ZipFile(io.BytesIO(client.get(f"/ultra-api/ultra/jobs/{jid}/export.zip").content)) as f:
        world = [float(v) for v in f.read("coverage.pgw").split()]
        assert "25830" in f.read("coverage.png.aux.xml").decode()
    assert world[:4] == [2.5, 0, 0, -2.5]
    assert abs(world[4] - (441250 - 500)) < 5 and abs(world[5] - (4476250 + 500)) < 5


def test_loss_and_calibration_shift_the_level(service):
    def centre(**changes):
        job = run(**changes)
        p = job["coverage"]["preview"]
        raw = np.frombuffer(client.get(f"/ultra-api/ultra/jobs/{job['job_id']}/preview").content, "<i2")
        return raw.reshape(p["height"], p["width"])[p["height"] // 2, p["width"] // 2 + 40]

    base = centre()
    assert base - centre(system_loss_db=5) == 50
    assert centre(calibration_db=-7) - base == -70


def test_identical_request_is_reused_and_survives_a_restart(service):
    a = run()
    assert client.post("/ultra-api/ultra/jobs", json=BASE).json()["job_id"] == a["job_id"]
    service.jobs.clear()
    service.load_all()
    again = client.post("/ultra-api/ultra/jobs", json=BASE).json()
    assert again["job_id"] == a["job_id"] and again["status"] == "coverage_ready"


def test_interrupted_job_can_be_run_again(service):
    a = run()
    service.jobs[a["job_id"]]["status"] = "running_native"
    service.persist(a["job_id"])
    service.jobs.clear()
    service.load_all()
    assert service.jobs[a["job_id"]]["status"] == "failed"
    b = run()
    assert b["job_id"] == a["job_id"] and b["status"] == "coverage_ready"
    assert b["coverage"]["stats"] == a["coverage"]["stats"]


def test_download_failure_reaches_the_user(service, fake_ign, monkeypatch):
    def fail(*a):
        raise RuntimeError("IGN is down")

    monkeypatch.setattr(fake_ign, "_download", fail)
    job = run()
    assert job["status"] == "failed" and "IGN is down" in job["error"]


def test_joint_coverage(service):
    lat, lon = to_latlon(442050.0, 4476250.0)  # 800 m east: the disks overlap
    ids = [run()["job_id"], run(lat=lat, lon=lon)["job_id"]]
    s = client.get("/ultra-api/ultra/combined/stats", params={"jobs": ",".join(ids), "threshold": -127}).json()
    disk = np.pi * 0.25
    lens = 2 * 0.25 * np.arccos(0.8) - 0.4 * np.sqrt(1 - 0.64) * 1.0
    assert abs(s["redundant_km2"] - lens) < 0.02
    assert abs(s["covered_km2"] - (2 * disk - lens)) < 0.03
    assert s["gap_km2"] < 0.02
    deaf = client.get("/ultra-api/ultra/combined/stats", params={"jobs": ids[0], "threshold": 0}).json()
    assert deaf["covered_km2"] == 0 and abs(deaf["gap_km2"] - disk) < 0.02


def test_measurements(service):
    job = run(calibration_db=1)
    points = []
    p = job["coverage"]["preview"]
    raw = np.frombuffer(client.get(f"/ultra-api/ultra/jobs/{job['job_id']}/preview").content, "<i2").reshape(p["height"], p["width"])
    row = p["height"] // 2
    for col in range(p["width"] // 2 + 20, p["width"] - 10, 10):
        lat = p["bounds"]["north"] - (row + 0.5) * p["pixelDegrees"]
        lon = p["bounds"]["west"] + (col + 0.5) * p["pixelDegrees"]
        points.append({"lat": lat, "lon": lon, "rssi": raw[row, col] / 10 - 6})
    points.append({"lat": 41.0, "lon": -3.0, "rssi": -100})
    r = client.post(f"/ultra-api/ultra/jobs/{job['job_id']}/measurements", json={"points": points}).json()
    assert r["ignored"] == 1 and r["used"] == len(points) - 1
    assert abs(r["bias_db"] + 6) < 0.5
    assert abs(r["suggested_calibration_db"] + 5) < 0.5


def test_best_site_prefers_high_ground_away_from_existing(service):
    first = run()
    job = run(
        "/ultra-api/ultra/best-site", radius_km=0.4, search_radius_km=1.2, existing_jobs=[first["job_id"]], max_results=3
    )
    assert job["status"] == "coverage_ready", job
    sites = job["result"]["sites"]
    assert 1 <= len(sites) <= 3
    assert sites == sorted(sites, key=lambda s: -s["added_km2"])
    assert sites[0]["added_km2"] > 0.4  # nearly a full, new disk of 0.5 km2


def test_elevation_probe(service):
    r = client.post("/ultra-api/elevation/probe", json={"lat": LAT, "lon": LON}).json()
    assert r["available"] and r["ground_m"] == r["surface_m"] == 100
    lat, lon = to_latlon(442450.0, 4477450.0)
    assert client.post("/ultra-api/elevation/probe", json={"lat": lat, "lon": lon}).json()["structure_m"] == 20


def test_deleting_a_result_frees_its_space(service):
    job = run()
    url = f"/ultra-api/ultra/jobs/{job['job_id']}"
    tile = "/ultra-api/ultra/tiles/{}/{}/{}.png".format(15, *tile_of(LAT, LON, 15))
    assert client.get(tile, params={"jobs": job["job_id"]}).status_code == 200
    assert client.delete(url).status_code == 204
    assert not service.job_dir(job["job_id"]).exists()
    assert client.get(url).status_code == client.delete(url).status_code == 404
    assert run()["status"] == "coverage_ready"


def test_results_of_older_versions_are_removed(service):
    job = run()
    service.jobs[job["job_id"]]["version"] = 1
    service.persist(job["job_id"])
    service.jobs.clear()
    service.load_all()
    assert not service.jobs and not service.job_dir(job["job_id"]).exists()


def test_signal_at_a_point(service):
    job = run()
    ask = {"jobs": job["job_id"], "lat": LAT + 0.0003, "lon": LON}
    level = client.get("/ultra-api/ultra/signal", params=ask).json()["dbm"][job["job_id"]]
    assert -130 < level < 0
    assert client.get("/ultra-api/ultra/signal", params=ask | {"lat": LAT + 1}).json()["dbm"] == {job["job_id"]: None}
    assert client.get("/ultra-api/ultra/signal", params=ask | {"jobs": "nope"}).status_code == 404


def test_profile_crosses_the_building(service):
    # Along the building at the north-east corner of a block, 2.5 km per block.
    start, end = to_latlon(439000, 4474900), to_latlon(441000, 4474900)
    body = {"lat": start[0], "lon": start[1], "to": {"lat": end[0], "lon": end[1]}}
    p = client.post("/ultra-api/ultra/profile", json=body).json()
    d, surface = np.array(p["distance_m"]), np.array(p["surface_m"])
    assert d[0] == 0 and abs(d[-1] - 2000) < 1 and set(p["ground_m"]) == {100}
    assert surface[0] == surface[-1] == 100
    inside = d[surface == 120]
    assert abs(inside.min() - 750) < 5 and abs(inside.max() - 1000) < 5
    far = client.post("/ultra-api/ultra/profile", json=body | {"to": {"lat": 43.5, "lon": -8.0}})
    assert far.status_code == 400


def test_long_profile_keeps_narrow_obstacles(fake_ign):
    start, end = to_latlon(430000 + 5, 4474900), to_latlon(449000, 4474900)
    p = terrain_profile(SurfaceBuilder(fake_ign), start, end, "lod_dtm_plus_surface", 2.5)
    assert len(p["surface_m"]) == MAX_POINTS
    assert p["surface_m"][0] == 100  # trees cleared around the mast
    assert {100, 110, 120} == set(p["surface_m"])


def test_cancelled_job_frees_its_surface(service, monkeypatch):
    seen = []

    def cancelled_while_computing(engine, artifact, request, out, **_):
        seen.append((out / "surface_i16le.bin").exists())
        raise service.Cancelled()

    monkeypatch.setattr(service, "compute_coverage", cancelled_while_computing)
    job = run()
    job_id = job["job_id"]
    assert seen == [True]
    assert job["status"] == "cancelled"
    assert [p.name for p in service.job_dir(job_id).iterdir()] == ["job.json"]
