import gzip

import httpx
import numpy as np
import pytest

from backend.ultra import ign
from backend.ultra.geo import to_latlon, to_xy
from backend.ultra.ign import IgnClient, IgnError, parse_arcgrid
from backend.ultra.surface import (
    MAX_CELLS, SRC_BUILDINGS, SRC_MDS05, SRC_VEGETATION, SRC_WORLD, SurfaceBuilder, resolution_for,
)  # fmt: skip

from .conftest import FakeIgn

# Exact corner shared by four blocks.
CORNER = to_latlon(440000.0, 4475000.0)


def grid_text(n, body=None, extra=""):
    rows = body or "\n".join(" ".join(str(r * n + c) for c in range(n)) for r in range(n))
    return f"--wcs\nContent-Type: x\n\nncols {n}\nnrows {n}\nxllcorner 0\nyllcorner 0\ncellsize 2.5\n{extra}{rows}\n--wcs--\n"


def test_parse_arcgrid():
    a = parse_arcgrid(grid_text(3), 3)
    assert a.tolist() == [[0, 1, 2], [3, 4, 5], [6, 7, 8]]
    nodata = parse_arcgrid(grid_text(2, "1 -9999\n3 4", "NODATA_value -9999\n"), 2)
    assert nodata.tolist() == [[1, 0], [3, 4]]


def test_parse_arcgrid_rejects_what_it_did_not_ask_for():
    with pytest.raises(ValueError):
        parse_arcgrid(grid_text(3), 4)
    with pytest.raises(ValueError):
        parse_arcgrid(grid_text(2, "1 2\n3"), 2)
    with pytest.raises(ValueError):
        parse_arcgrid("<ServiceException/>", 2)


def _client(tmp_path, monkeypatch, handler):
    monkeypatch.setattr(ign.time, "sleep", lambda s: None)
    client = IgnClient(tmp_path)
    client._http = httpx.Client(transport=httpx.MockTransport(handler))
    return client


def test_failed_download_is_an_error_not_missing_data(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, lambda r: httpx.Response(503))
    with pytest.raises(IgnError):
        client.block("mds05", "EPSG:25830", 1, 1)
    assert not list(tmp_path.rglob("*.z"))


def test_download_retries_and_caches(tmp_path, monkeypatch):
    answers = [httpx.Response(500), httpx.Response(200, text=grid_text(500, " ".join(["7.2"] * 250000)))]
    client = _client(tmp_path, monkeypatch, lambda r: answers.pop(0))
    assert np.allclose(client.block("mds05", "EPSG:25830", 1, 1), 7.2)
    assert np.allclose(client.block("mds05", "EPSG:25830", 1, 1), 7.2)  # from disk
    assert not answers


def test_out_of_extent_is_empty(tmp_path, monkeypatch):
    client = _client(tmp_path, monkeypatch, lambda r: httpx.Response(400, text="<ows:ExtentError/>"))
    assert client.block("mds05", "EPSG:25830", 1, 1).size == 0


def test_buildings_and_streets_across_blocks(fake_ign):
    g = SurfaceBuilder(fake_ign).build(lat=CORNER[0], lon=CORNER[1], radius_m=100)
    assert (g.width, g.height) == (81, 81)
    # The building fills the north-east corner of the south-west block.
    rows, cols = np.nonzero(g.values == 120)
    xs, ys = g.min_x + cols * 2.5, g.max_y - rows * 2.5
    assert rows.size and xs.max() < 440000 and ys.max() < 4475000
    assert xs.max() > 439997 and ys.max() > 4474997
    assert set(np.unique(g.values)) == {100, 120}
    assert g.source_counts[SRC_BUILDINGS] == 81 * 81


def test_moving_the_site_downloads_nothing_new(fake_ign):
    b = SurfaceBuilder(fake_ign)
    b.build(lat=CORNER[0], lon=CORNER[1], radius_m=100)
    n = len(fake_ign.downloads)
    a = b.build(lat=CORNER[0] + 0.0004, lon=CORNER[1], radius_m=100)
    assert len(fake_ign.downloads) == n
    assert (a.min_x / 2.5) % 1 == 0.5  # always on the national grid


def test_falls_back_to_5m_surface_when_never_surveyed(tmp_path):
    client = FakeIgn(tmp_path, missing={"mdsn_e025", "mdsn_v025"})
    g = SurfaceBuilder(client).build(lat=CORNER[0], lon=CORNER[1], radius_m=50)
    assert np.all(g.values == 103)
    assert np.all(g.sources == SRC_MDS05)
    with pytest.raises(RuntimeError):
        SurfaceBuilder(client).build(lat=CORNER[0], lon=CORNER[1], radius_m=50, mode="dtm_plus_buildings_2_5m")


def test_vegetation_leaves_a_clearing_at_the_mast(fake_ign):
    lat, lon = to_latlon(440060.0, 4474000.0)
    g = SurfaceBuilder(fake_ign).build(lat=lat, lon=lon, radius_m=80, mode="lod_dtm_plus_surface")
    x, y = to_xy(lat, lon)
    col, row = round((x - g.min_x) / 2.5), round((g.max_y - y) / 2.5)
    assert g.values[row, col] == 100 and g.vegetation[row, col] == 0
    assert g.values[row, col + 8] == 110 and g.vegetation[row, col + 8] == 10
    assert g.sources[row, col] == SRC_VEGETATION


def test_detail_follows_the_radius():
    assert [resolution_for(km * 1000) for km in (0.05, 30, 50, 50.1, 100, 150)] == [2.5, 2.5, 2.5, 5, 5, 10]
    assert all(2 * km * 1000 / resolution_for(km * 1000) + 1 <= MAX_CELLS for km in range(1, 151))
    # Searches add up to 15 km around the radius.
    assert all(2 * km * 1000 / resolution_for(km * 1000, search=True) + 1 <= 24001 for km in range(1, 166))


@pytest.mark.parametrize("res", [5.0, 10.0, 12.5])
def test_coarse_grid_lines_up(fake_ign, res):
    size = 1000 * res
    lat, lon = to_latlon(35 * size, 358 * size)
    g = SurfaceBuilder(fake_ign).build(lat=lat, lon=lon, radius_m=40 * res, resolution=res)
    rows, cols = np.nonzero(g.values == 120)
    xs, ys = g.min_x + cols * res, g.max_y - rows * res
    assert rows.size and xs.max() == 35 * size - res / 2 and ys.max() == 358 * size - res / 2


def test_world_terrain_beyond_the_border(tmp_path):
    client = FakeIgn(tmp_path, missing={"dtm", "mdsn_e025", "mdsn_v025", "mds05"})
    g = SurfaceBuilder(client).build(lat=CORNER[0], lon=CORNER[1], radius_m=50)
    assert np.all(g.values == 55) and np.all(g.sources == SRC_WORLD)


def test_world_tile_lookup(tmp_path, monkeypatch):
    tile = np.zeros((5, 5), dtype=">i2")
    tile[0, 0], tile[4, 4], tile[2, 2] = 700, 300, -50  # NW, SE, middle

    def answer(request):
        found = request.url.path.endswith("/N39/N39W008.hgt.gz")
        return httpx.Response(200, content=gzip.compress(tile.tobytes())) if found else httpx.Response(404)

    client = _client(tmp_path, monkeypatch, answer)
    lat, lon = np.array([39.99, 39.01, 39.5, 45.5]), np.array([-7.99, -7.01, -7.5, -7.5])
    assert client.world_heights(lat, lon).tolist() == [700, 300, 0, 0]
