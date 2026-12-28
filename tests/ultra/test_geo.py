import numpy as np

from backend.ultra.geo import CANARIAS, PENINSULA, crs_for, to_latlon, to_xy


def test_utm_round_trip():
    x, y = to_xy(40.41696, -3.703508)
    assert 440000 < x < 441000
    assert 4474000 < y < 4475000
    lat, lon = to_latlon(x, y)
    assert abs(lat - 40.41696) < 1e-6
    assert abs(lon + 3.703508) < 1e-6


def test_central_meridian():
    x, y = to_xy(0.0, -3.0)
    assert abs(x - 500000) < 1
    assert abs(y) < 1


def test_zones():
    assert crs_for(40.4, -3.7) == PENINSULA
    assert crs_for(39.6, 2.6) == PENINSULA  # Palma
    assert crs_for(35.9, -5.3) == PENINSULA  # Ceuta
    assert crs_for(28.1, -15.4) == CANARIAS
    x, _ = to_xy(28.12, -15.0, CANARIAS)
    assert abs(x - 500000) < 1


def test_arrays():
    x, y = to_xy(np.array([40.0, 41.0]), np.array([-3.0, -3.0]))
    assert x.shape == y.shape == (2,)
