import gzip
import struct

import httpx
import numpy as np
import pytest

from backend.ultra import ign
from backend.ultra.geo import to_latlon, to_xy
from backend.ultra.ign import IgnClient, IgnError, parse_tiff
from backend.ultra.surface import (
    MAX_CELLS, SRC_BUILDINGS, SRC_MDS05, SRC_VEGETATION, SRC_WORLD, SurfaceBuilder, resolution_for,
)  # fmt: skip

from .conftest import FakeIgn

# Exact corner shared by four blocks.
CORNER = to_latlon(440000.0, 4475000.0)


def tiff(a, bits=16):
    """A TIFF like the ones the WCS returns: strips of a few rows."""
    a = np.asarray(a, dtype="<i2")
    rows = [r.tobytes() for r in a]
    n = len(rows)
    ends = 8 + 8 * n
    offsets = np.array([ends + i * len(rows[0]) for i in range(n)], "<u4")
    sizes = np.array([len(r) for r in rows], "<u4")
    pixels = b"".join(rows)
    tags = [(256, 3, 1, a.shape[1]), (257, 3, 1, n), (258, 3, 1, bits), (259, 3, 1, 1), (273, 4, n, 8),
            (277, 3, 1, 1), (279, 4, n, 8 + 4 * n), (339, 3, 1, 2)]  # fmt: skip
    ifd = struct.pack("<H", len(tags)) + b"".join(struct.pack("<HHII", *t) for t in tags)
    return b"II*\0" + struct.pack("<I", ends + len(pixels)) + offsets.tobytes() + sizes.tobytes() + pixels + ifd


def test_parse_tiff():
    assert parse_tiff(tiff([[0, 1, 2], [3, -4, 5], [6, 7, -9999]]), 3).tolist() == [[0, 1, 2], [3, -4, 5], [6, 7, 0]]


def test_parse_tiff_rejects_what_it_did_not_ask_for():
    good = tiff(np.ones((4, 4)))
    for bad, cells in ((good, 3), (tiff(np.ones((4, 4)), bits=32), 4), (good[:60], 4), (b"<ServiceException/>", 4)):
        with pytest.raises(ValueError):
            parse_tiff(bad, cells)


def _stripped_tiff(a, rps, pad_rows=0):
    a = np.asarray(a, dtype="<i2")
    h, w = a.shape
    padded = np.vstack([a, np.full((pad_rows, w), 999, dtype="<i2")]) if pad_rows else a
    strips = [padded[i : i + rps].tobytes() for i in range(0, padded.shape[0], rps)]
    n = len(strips)
    ends = 8 + 8 * n
    offsets = []
    pos = ends
    for s in strips:
        offsets.append(pos)
        pos += len(s)
    sizes = [len(s) for s in strips]
    pixels = b"".join(strips)
    tags = [
        (256, 3, 1, w),
        (257, 3, 1, h),
        (258, 3, 1, 16),
        (259, 3, 1, 1),
        (273, 4, n, 8),
        (277, 3, 1, 1),
        (278, 3, 1, rps),
        (279, 4, n, 8 + 4 * n),
        (339, 3, 1, 2),
    ]
    ifd = struct.pack("<H", len(tags)) + b"".join(struct.pack("<HHII", *t) for t in tags)
    return (
        b"II*\0"
        + struct.pack("<I", ends + len(pixels))
        + np.array(offsets, "<u4").tobytes()
        + np.array(sizes, "<u4").tobytes()
        + pixels
        + ifd
    )


def test_parse_tiff_ignores_trailing_strip_padding():
    arr = np.arange(25, dtype=np.float32).reshape(5, 5)
    assert parse_tiff(_stripped_tiff(arr, rps=4, pad_rows=3), 5).tolist() == arr.tolist()
    with pytest.raises(ValueError):
        parse_tiff(_stripped_tiff(arr, rps=4, pad_rows=4), 5)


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
    answers = [httpx.Response(500), httpx.Response(200, content=tiff(np.full((500, 500), 7)))]
    client = _client(tmp_path, monkeypatch, lambda r: answers.pop(0))
    assert np.allclose(client.block("mds05", "EPSG:25830", 1, 1), 7)
    assert np.allclose(client.block("mds05", "EPSG:25830", 1, 1), 7)  # from disk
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
    assert [resolution_for(km * 1000) for km in (0.05, 30, 50, 50.1, 100, 150)] == [2.5, 2.5, 2.5, 5, 5, 5]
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
