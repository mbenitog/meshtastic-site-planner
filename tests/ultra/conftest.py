import numpy as np
import pytest

from backend.ultra import jobs as store
from backend.ultra.ign import IgnClient, block_cells
from backend.ultra.surface import SurfaceBuilder


class FakeIgn(IgnClient):
    """IGN stand-in: flat ground at 100 m with a 20 m building in one corner of
    every block and 10 m trees along its west side."""

    def __init__(self, tmp_path, missing=()):
        super().__init__(tmp_path / "blocks")
        self.missing = set(missing)
        self.downloads = []

    def world_heights(self, lat, lon):
        return np.full(lat.shape, 55, dtype=np.float32)

    def _download(self, layer, crs, bx, by, res):
        self.downloads.append((layer, crs, bx, by))
        n = block_cells(layer, res)
        a = np.zeros((n, n), dtype=np.float32)
        if layer in self.missing:
            return a
        if layer == "dtm":
            a[:] = 100
        elif layer == "mdsn_e025":
            a[:100, -100:] = 20
        elif layer == "mdsn_v025":
            a[:, :50] = 10
        elif layer == "mds05":
            a[:] = 103
        return a


@pytest.fixture
def fake_ign(tmp_path):
    return FakeIgn(tmp_path)


@pytest.fixture
def service(tmp_path, monkeypatch, fake_ign):
    """The job store on temporary files and synthetic terrain, using the CPU."""
    monkeypatch.setattr(store, "JOB_ROOT", tmp_path / "jobs")
    monkeypatch.setattr(store, "jobs", {})
    monkeypatch.setattr(store, "surface_builder", SurfaceBuilder(fake_ign))
    monkeypatch.setenv("ULTRA_ENGINE", "cpu")
    return store
