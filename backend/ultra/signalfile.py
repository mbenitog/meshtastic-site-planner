"""Compressed storage of a coverage grid and its overviews.

``signal.bin`` is a sequence of zlib-compressed chunks of 256 x 256 cells (dBm x
10, int16) and ``signal_index.npz`` says where each one is, per level. Chunks
that were never written hold no signal. Levels are raised to FLOOR, far below
what any receiver hears: that alone shrinks a large map about fifteen times."""

from __future__ import annotations

import threading
import zlib
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np

from .engine import NO_SIGNAL

CHUNK = 256
FLOOR = -1600  # -160 dBm


class SignalWriter:
    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()

    def write(self, level: int, y0: int, x0: int, data: np.ndarray) -> list[list[int]]:
        """Append an area whose corner lies on a chunk corner. Returns index
        entries: level, chunk row, chunk column, offset, length."""
        packed = []
        for y in range(0, data.shape[0], CHUNK):
            for x in range(0, data.shape[1], CHUNK):
                part = data[y : y + CHUNK, x : x + CHUNK]
                if (part == NO_SIGNAL).all():
                    continue
                part = np.where(part == NO_SIGNAL, part, np.maximum(part, FLOOR)).astype("<i2")
                packed.append((y, x, zlib.compress(part.tobytes(), 1)))
        entries = []
        with self._lock, self.path.open("ab") as fp:
            for y, x, blob in packed:
                entries.append([level, (y0 + y) // CHUNK, (x0 + x) // CHUNK, fp.tell(), len(blob)])
                fp.write(blob)
        return entries


def write_index(path: Path, shapes: list[tuple[int, int]], entries: list[list[int]]) -> None:
    arrays = {f"l{k}": np.zeros((-(-h // CHUNK), -(-w // CHUNK), 2), dtype=np.int64) for k, (h, w) in enumerate(shapes)}
    for level, row, col, offset, length in entries:
        arrays[f"l{level}"][row, col] = offset, length
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("wb") as fp:
        np.savez(fp, **arrays)
    tmp.replace(path)


class SignalReader:
    def __init__(self, directory: Path, shapes: list[tuple[int, int]]) -> None:
        self.path = directory / "signal.bin"
        self.shapes = shapes
        with np.load(directory / "signal_index.npz") as f:
            self.index = [f[f"l{k}"] for k in range(len(shapes))]

    def chunk(self, level: int, row: int, col: int) -> np.ndarray | None:
        offset, length = self.index[level][row, col]
        if not length:
            return None
        with self.path.open("rb") as fp:
            fp.seek(offset)
            raw = zlib.decompress(fp.read(length))
        width = min(CHUNK, self.shapes[level][1] - col * CHUNK)
        return np.frombuffer(raw, dtype="<i2").reshape(-1, width)

    def read_level(self, level: int) -> np.ndarray:
        out = np.full(self.shapes[level], NO_SIGNAL, dtype="<i2")
        for row, col in np.argwhere(self.index[level][..., 1] > 0):
            c = self.chunk(level, row, col)
            out[row * CHUNK : row * CHUNK + c.shape[0], col * CHUNK : col * CHUNK + c.shape[1]] = c
        return out

    def take(self, level: int, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Values at 1-D arrays of cell positions."""
        out = np.full(rows.shape, NO_SIGNAL, dtype=np.int16)
        across = self.index[level].shape[1]
        ids = (rows // CHUNK) * across + cols // CHUNK
        order = np.argsort(ids, kind="stable")
        found, starts = np.unique(ids[order], return_index=True)
        groups = np.split(order, starts[1:])
        # Few chunks: a map tile, likely to be asked for again. Many: one-off.
        get = _cached_chunk if len(found) <= 100 else SignalReader.chunk

        def one(job: tuple[int, np.ndarray]) -> None:
            c = get(self, level, *divmod(int(job[0]), across))
            if c is not None:
                out[job[1]] = c[rows[job[1]] % CHUNK, cols[job[1]] % CHUNK]

        if len(found) <= 100:
            for job in zip(found, groups):
                one(job)
        else:
            with ThreadPoolExecutor(8) as pool:
                list(pool.map(one, zip(found, groups), chunksize=64))
        return out


@lru_cache(maxsize=2048)
def _cached_chunk(reader: SignalReader, level: int, row: int, col: int) -> np.ndarray | None:
    return reader.chunk(level, row, col)


@lru_cache(maxsize=64)
def open_signal(directory: Path, shapes: tuple[tuple[int, int], ...]) -> SignalReader:
    return SignalReader(directory, list(shapes))


def forget_signals() -> None:
    """Drop cached data, after results were deleted or replaced."""
    open_signal.cache_clear()
    _cached_chunk.cache_clear()
