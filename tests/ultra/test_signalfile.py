import numpy as np

from backend.ultra.coverage import halve, level_shapes
from backend.ultra.engine import NO_SIGNAL
from backend.ultra.signalfile import FLOOR, SignalReader, SignalWriter, write_index


def test_round_trip(tmp_path):
    rng = np.random.default_rng(1)
    a = rng.integers(-2500, -500, (700, 1300)).astype("<i2")
    a[:256, :600] = NO_SIGNAL
    shapes = level_shapes(1300, 700)
    w = SignalWriter(tmp_path / "signal.bin")
    levels, entries = [a], []
    while len(levels) < len(shapes):
        levels.append(halve(levels[-1]))
    for k, data in enumerate(levels):
        assert data.shape == shapes[k]
        entries += w.write(k, 0, 0, data)
    write_index(tmp_path / "signal_index.npz", list(shapes), entries)
    r = SignalReader(tmp_path, list(shapes))
    for k, data in enumerate(levels):
        want = np.where(data == NO_SIGNAL, data, np.maximum(data, FLOOR))
        assert (r.read_level(k) == want).all()
        rows, cols = rng.integers(0, data.shape[0], 5000), rng.integers(0, data.shape[1], 5000)
        assert (r.take(k, rows, cols) == want[rows, cols]).all()
