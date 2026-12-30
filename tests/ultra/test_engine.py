import threading

import numpy as np
import pytest

from backend.ultra import engine as eng
from backend.ultra.artifacts import SurfaceArtifact, build_surface_artifact
from backend.ultra.coverage import Coverage, attenuate_canopy, compute_coverage, halve, plan_tiles
from backend.ultra.engine import NO_SIGNAL, Engine, EngineError, Tile, find_engine, run_work, select_devices
from backend.ultra.scatter import GAMMA_DB, REACH_M, ScatterGrid
from backend.ultra.geo import PENINSULA, to_xy
from backend.ultra.surface import Cancelled, SurfaceBuilder

PROBE = {
    "devices": [
        {"platform": 0, "device": 0, "name": "NVIDIA GeForce RTX 4080", "type": "GPU"},
        {"platform": 0, "device": 1, "name": "NVIDIA GeForce RTX 3060", "type": "GPU"},
        {"platform": 1, "device": 0, "name": "Intel(R) UHD Graphics 770", "type": "GPU"},
        {"platform": 2, "device": 0, "name": "pthread-cpu", "type": "CPU"},
    ]
}


@pytest.fixture(autouse=True)
def no_device_env(monkeypatch):
    for v in ("ULTRA_OPENCL_DEVICES", "ULTRA_OPENCL_DEVICE"):
        monkeypatch.delenv(v, raising=False)


@pytest.mark.parametrize(
    "wanted, names",
    [
        ("", ["4080", "3060"]),
        ("all_gpu", ["4080", "3060", "770"]),
        ("all_devices", ["4080", "3060", "770", "cpu"]),
        ("1", ["3060"]),
        ("3060, uhd", ["3060", "770"]),
        ("nonsense", ["4080", "3060"]),
    ],
)
def test_select_devices(monkeypatch, wanted, names):
    monkeypatch.setenv("ULTRA_OPENCL_DEVICES", wanted)
    got = [d.name for d in select_devices(PROBE)]
    assert len(got) == len(names) and all(n in g for n, g in zip(names, got))


def test_no_gpu_means_cpu(monkeypatch):
    assert select_devices(None) == []
    monkeypatch.setattr(eng, "probe_gpu", lambda b: None)
    assert find_engine().binary.name == "ultra_cli"


@pytest.mark.parametrize("w, h", [(1, 1), (4001, 4001), (24001, 24001), (9000, 700)])
def test_plan_tiles_covers_everything_once(w, h):
    tiles = plan_tiles(w, h)
    assert sum(t.width * t.height for t in tiles) == w * h
    side = 2048 if max(w, h) > 8192 else 1024
    assert all(t.x0 % side == 0 and t.y0 % side == 0 for t in tiles)
    if w >= side // 4:
        assert min(t.width for t in tiles) >= side // 4  # no slivers


def test_halve_keeps_half_covered_cells():
    n = NO_SIGNAL
    a = np.array([[-900, -1500, n, n], [-1000, -1600, n, -800], [-900, -900, -900, -900]], dtype="<i2")
    assert halve(a).tolist() == [[-1000, n], [-900, -900]]


def test_attenuate_canopy():
    s = np.array([-900, -900, NO_SIGNAL], dtype="<i2")
    attenuate_canopy(s, np.array([0, 15, 15], dtype=np.uint8))
    assert s[0] == -900 and s[2] == NO_SIGNAL
    assert -1020 < s[1] < -980  # about 10 dB under 15 m trees


def _artifact(tmp_path, fake_ign, radius_m=300):
    return build_surface_artifact(
        SurfaceBuilder(fake_ign), tmp_path / "s", lat=40.41, lon=-3.71, radius_m=radius_m, mode="dtm_only"
    )


def test_worker_failure_is_reported(tmp_path, fake_ign):
    broken = tmp_path / "broken"
    broken.write_text("#!/bin/sh\necho out of memory >&2\nexit 3\n")
    broken.chmod(0o755)
    with pytest.raises(EngineError, match="out of memory"):
        run_work(Engine(broken), [], [1], lambda w, i: None, threading.Event())


def test_cancel_stops_the_run(tmp_path, fake_ign):
    slow = tmp_path / "slow"
    slow.write_text("#!/bin/sh\necho ready\nexec sleep 60\n")
    slow.chmod(0o755)
    cancel = threading.Event()
    threading.Timer(0.3, cancel.set).start()
    with pytest.raises(Cancelled):
        run_work(Engine(slow), [], [1], lambda w, i: w.run(eng.Tile(0, 0, 1, 1), tmp_path / "t"), cancel)


def _request(lat, lon, radius_km):
    return dict(
        lat=lat, lon=lon, radius_km=radius_km, tx_height_m=10, rx_height_m=1.5, frequency_mhz=869.5, tx_power_w=0.15,
        tx_gain_dbi=3, rx_gain_dbi=3, system_loss_db=2, calibration_db=0, rx_sensitivity_dbm=-127, ground_dielectric=15,
        ground_conductivity=0.005, atmosphere_bending=301, radio_climate=5, polarization=1, confidence=0.95, reliability=0.95,
    )  # fmt: skip


def test_gpu_matches_cpu(tmp_path, fake_ign):
    """Both runners must agree on real numbers; skipped without a GPU."""
    gpu, cpu = find_engine(), eng._find_cpu()
    if not gpu.devices:
        pytest.skip("no OpenCL GPU")
    a = build_surface_artifact(
        SurfaceBuilder(fake_ign), tmp_path / "s", lat=40.415, lon=-3.708, radius_m=1000, mode="lod_dtm_plus_buildings"
    )
    request = _request(40.415, -3.708, 1.0)
    out = []
    for e in (cpu, Engine(gpu.binary, gpu.kernel, gpu.devices[-1:])):
        run_work(
            e, eng.runner_args(a, request), [eng.Tile(0, 0, a.width, a.height)],
            lambda w, t: w.run(t, tmp_path / "t"), threading.Event(),
        )  # fmt: skip
        out.append(np.fromfile(tmp_path / "t.signal_i16le.bin", dtype="<i2").astype(int))
    assert ((out[0] == NO_SIGNAL) == (out[1] == NO_SIGNAL)).all()
    diff = np.abs(out[0] - out[1])
    assert (diff <= 10).mean() > 0.999


@pytest.mark.parametrize("split", [False, True])
def test_gpu_matches_cpu_on_long_rough_paths(tmp_path, monkeypatch, split):
    """The GPU skips stretches of the path that cannot form the horizon; the CPU
    looks at every sample. Hills, plus scattered buildings of up to 40 m."""
    gpu, cpu = find_engine(), eng._find_cpu()
    if not gpu.devices:
        pytest.skip("no OpenCL GPU")
    if split:
        monkeypatch.setenv("ULTRA_FORCE_CROP", "1")
    n, rng = 3001, np.random.default_rng(1)
    y, x = np.mgrid[0:n, 0:n]
    ground = 600 + 60 * np.sin(x / 310) * np.cos(y / 270) + 15 * np.sin((x + 2 * y) / 90)
    towers = np.kron(rng.integers(1, 41, (301, 301)) * (rng.random((301, 301)) < 0.05), np.ones((10, 10)))[:n, :n]
    (ground + towers).astype("<i2").tofile(tmp_path / "s.bin")
    lat, lon = 40.415, -3.708
    tx, ty = to_xy(lat, lon, PENINSULA)
    res = 2.5
    west, north = tx - 1400 * res, ty + 1300 * res  # off centre: all kinds of path lengths
    a = SurfaceArtifact(
        str(tmp_path / "s.bin"), n, n, res, west, north - (n - 1) * res, west + (n - 1) * res, north, {}, [], "dtm_only"
    )
    out = []
    for e in (cpu, Engine(gpu.binary, gpu.kernel, gpu.devices[-1:])):
        run_work(
            e, eng.runner_args(a, _request(lat, lon, 20.0)), [eng.Tile(0, 0, 334, 334, 9)],
            lambda w, t: w.run(t, tmp_path / "t"), threading.Event(),
        )  # fmt: skip
        out.append(np.fromfile(tmp_path / "t.signal_i16le.bin", dtype="<i2").astype(int))
    diff = np.abs(out[0] - out[1])
    assert (diff <= 1).mean() > 0.995
    # About 0.14 % differ more: rounding tips the model between two of its cases.
    assert (diff <= 10).mean() > 0.998


def _gpu():
    gpu = find_engine()
    if not gpu.devices:
        pytest.skip("no OpenCL GPU")
    return Engine(gpu.binary, gpu.kernel, gpu.devices[-1:])


def _surface(tmp_path, ground, res, tx_col, tx_row, lat=40.415, lon=-3.708):
    """A surface with the node at the given cell."""
    h, w = ground.shape
    ground.astype("<i2").tofile(tmp_path / "s.bin")
    x, y = to_xy(lat, lon, PENINSULA)
    west, north = x - tx_col * res, y + tx_row * res
    return SurfaceArtifact(
        str(tmp_path / "s.bin"), w, h, res, west, north - (h - 1) * res, west + (w - 1) * res, north, {}, [], "dtm_only"
    )


def _cut(gpu, tmp_path, ridges, *extra):
    """Level 6 km away over a plain with walls at these distances (m: height)."""
    ground = np.full((21, 2601), 500.0)
    for at, height in ridges.items():
        ground[:, 100 + round(at / 2.5)] = 500 + height
    a = _surface(tmp_path, ground, 2.5, 100, 10)
    run_work(
        gpu, [*eng.runner_args(a, _request(40.415, -3.708, 20.0)), *extra], [eng.Tile(2500, 10, 1, 1)],
        lambda w, t: w.run(t, tmp_path / "t"), threading.Event(), cpu_fallback=False,
    )  # fmt: skip
    return np.fromfile(tmp_path / "t.signal_i16le.bin", dtype="<i2")[0] / 10


def test_rough_counts_the_ridges_in_between(tmp_path):
    gpu = _gpu()
    for same in ({}, {3000: 60}, {1500: 60, 4500: 60}, {1500: 60, 1600: 70, 4500: 60}, {1500: 60, 3000: 20, 4500: 60}):
        assert _cut(gpu, tmp_path, same) == _cut(gpu, tmp_path, same, "--rough")
    three = {1500: 60, 3000: 80, 4500: 60}  # the middle one sticks out of the string
    ridges, wavelength, qc = [(0, 10), (1500, 60), (3000, 80), (4500, 60), (6000, 1.5)], 299.792458 / 869.5, 5.9e-8

    def loss(p):
        total, c = 0.0, (p[-1][0] - p[0][0]) / (p[-1][0] - p[-2][0])
        for (x0, z0), (x1, z1), (x2, z2) in zip(p, p[1:], p[2:]):
            a, b = x1 - x0, x2 - x1
            v = (z1 - (z0 * b + z2 * a) / (a + b) + qc * a * b) * np.sqrt(2 * (a + b) / (wavelength * a * b))
            total += 6.9 + 20 * np.log10(np.sqrt((v - 0.1) ** 2 + 1) + v - 0.1)
            c *= b / (a + b)
        return total - 10 * np.log10(c)

    expected = (loss(ridges) - loss([ridges[0], ridges[1], ridges[3], ridges[4]])) / 2
    got = _cut(gpu, tmp_path, three) - _cut(gpu, tmp_path, three, "--rough")
    assert expected > 5 and abs(got - expected) < 0.5


def test_slopes_light_up_a_shadowed_valley(tmp_path):
    """A wall hides the south of a valley from the node; the hillside to the east
    sees both. The runner must agree with a plain sum over its patches."""
    gpu = _gpu()
    n, tx = 1601, 300  # 4 km a side
    y, x = np.mgrid[0:n, 0:n]
    ground = 500 + np.maximum(0, x - 1000) * 0.8
    ground[(abs(y - 700) < 8) & (x < 900)] = 700
    a = _surface(tmp_path, ground, 2.5, tx, tx)
    request = _request(40.415, -3.708, 4.0)
    grid = ScatterGrid(a, tx, tx)
    out = {}
    for rough in (False, True):
        d = tmp_path / str(rough)
        d.mkdir()
        compute_coverage(
            gpu, a, request | {"rough_terrain": rough}, d, cancel=threading.Event(), progress=lambda *_: None
        )
        out[rough] = Coverage.open(d, request).signal.read_level(0).astype(int)
        assert sorted(p.name for p in d.iterdir()) == ["coverage.meta.json", "signal.bin", "signal_index.npz"]
    gain = (out[True] - out[False]) / 10
    assert gain.min() >= 0 and gain[300:600, 300:800].max() < 0.5  # nothing to add in plain sight
    assert np.median(gain[900:1000, 300:600]) > 10  # behind the wall

    # The same sum by hand.
    def sample(w, t):
        w.run(t, tmp_path / "t")
        grid.put(t, np.fromfile(tmp_path / "t.signal_i16le.bin", dtype="<i2").reshape(t.height, t.width))

    run_work(gpu, [*eng.runner_args(a, request), "--rough"], grid.tiles(), sample, threading.Event())
    assert (grid.level != NO_SIGNAL).mean() > 0.95
    grid.compute(gpu, request, tmp_path, threading.Event())
    level = np.where(grid.level == NO_SIGNAL, 0, 10.0 ** (grid.level / 100.0))
    coarse, cell, r, c = grid.ground(), grid.cell_m, 60, 28  # the hidden cell
    z0, total = coarse[r, c] + 1.5, 0.0
    for j in range(0, grid.height - 4, 4):
        for i in range(24, grid.width - 4, 4):  # only the slope faces both
            across = c + (i + 1.5 - c) * (700 / grid.n - r) / (j + 1.5 - r)
            if j * grid.n < 700 and across * grid.n < 900:
                continue  # behind the wall
            z, e, s = coarse[j : j + 4, i : i + 4].mean(), (i + 1.5 - c) * cell, (j + 1.5 - r) * cell
            if (i + 4) * grid.n <= 1000 or not e * e + s * s < REACH_M**2:
                continue
            slope = (coarse[j, min(i + 5, grid.width - 1)] - coarse[j, i - 3]) / (cell * (min(i + 5, grid.width - 1) - i + 3))
            normal = np.array([-slope, 0, 1]) / np.hypot(slope, 1)
            to_tx = np.array([(tx / grid.n - 0.5 - i - 1.5) * cell, (tx / grid.n - 0.5 - j - 1.5) * cell, 510 - z])
            to_rx = np.array([-e, -s, z0 - z])
            if normal @ to_rx <= 0:
                continue
            area = (4 * cell) ** 2 * np.hypot(slope, 1)
            power = level[j : j + 4, i : i + 4].mean() * 10 ** (GAMMA_DB / 10)
            total += power * max(0, normal @ to_tx) / np.linalg.norm(to_tx) * area / (4 * np.pi * (e * e + s * s))
    assert abs(10 * np.log10(grid.power[r, c] / total)) < 1


def test_rough_needs_a_gpu(tmp_path, fake_ign):
    a, request = _artifact(tmp_path, fake_ign), _request(40.41, -3.71, 0.3) | {"rough_terrain": True}
    with pytest.raises(EngineError, match="GPU"):
        compute_coverage(eng._find_cpu(), a, request, tmp_path, cancel=threading.Event(), progress=lambda *_: None)


def test_scatter_reaches_cells_in_deep_shadow():
    grid = object.__new__(ScatterGrid)
    grid.n, grid.width, grid.height = 1, 6, 1
    grid.power = np.full((1, 6), 1e-13, dtype=np.float32)  # -130 dBm
    signal = np.array([[-900, -1300, -3800, -3900, -32767, NO_SIGNAL]], dtype="<i2")
    grid.add_to(signal, Tile(0, 0, 6, 1))
    assert signal.tolist() == [[-900, -1270, -1300, -1300, -1300, NO_SIGNAL]]
