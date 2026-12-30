"""Drives the native ITM runners (engine/native, engine/opencl).

One persistent process per GPU (or a single multi-threaded CPU process) keeps
the surface loaded and takes tiles from a shared queue, so a job pays one
start-up per device rather than one per tile."""

from __future__ import annotations

import json
import logging
import os
import queue
import select
import subprocess
import threading
from collections import deque
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

from .artifacts import SurfaceArtifact
from .geo import to_xy
from .surface import Cancelled

logger = logging.getLogger("uvicorn.error")

NO_SIGNAL = -32768
TILE_TIMEOUT_S = float(os.environ.get("ULTRA_TILE_TIMEOUT_S", "900"))
MAX_ATTEMPTS = 3


class EngineError(RuntimeError):
    pass


@dataclass(frozen=True)
class Tile:
    x0: int
    y0: int
    width: int  # output cells
    height: int
    step: int = 1  # surface cells between output cells

    @property
    def name(self) -> str:
        return f"x{self.x0}_y{self.y0}"


@dataclass(frozen=True)
class Device:
    platform: int
    device: int
    name: str


@dataclass(frozen=True)
class Engine:
    binary: Path
    kernel: Path | None = None
    devices: tuple[Device, ...] = ()  # empty = CPU

    @property
    def label(self) -> str:
        return ", ".join(d.name for d in self.devices) or "CPU"


def _first_existing(*candidates: str | Path | None) -> Path | None:
    for c in candidates:
        if c and Path(c).exists():
            return Path(c).resolve()
    return None


def probe_gpu(binary: Path) -> dict | None:
    try:
        proc = subprocess.run([str(binary), "--probe"], capture_output=True, text=True, timeout=15)
        return json.loads(proc.stdout) if proc.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        logger.warning("Could not probe OpenCL devices: %s", exc)
        return None


_INTEGRATED = ("intel(r) hd", "intel(r) uhd", "intel(r) iris", "integrated graphics")


def select_devices(probe: dict | None) -> list[Device]:
    """Devices to use. ULTRA_OPENCL_DEVICES (indices, name fragments, ``all_gpu``
    or ``all_devices``) or ULTRA_OPENCL_DEVICE pick explicitly; otherwise every
    GPU, leaving out integrated ones when there is a dedicated card."""
    found = [(Device(d["platform"], d["device"], d["name"]), d.get("type")) for d in (probe or {}).get("devices", [])]
    gpus = [d for d, kind in found if kind == "GPU"]
    wanted = os.environ.get("ULTRA_OPENCL_DEVICES") or os.environ.get("ULTRA_OPENCL_DEVICE") or ""
    if wanted.strip().lower() == "all_devices":
        return [d for d, _ in found]
    if wanted.strip().lower() in ("all", "all_gpu", "gpus"):
        return gpus
    if wanted.strip():
        picked: list[Device] = []
        indices = {str(d.device) for d, _ in found}
        for token in (t.strip().lower() for t in wanted.split(",")):
            for d, _ in found:
                match = str(d.device) == token if token in indices else token in d.name.lower()
                if token and match and d not in picked:
                    picked.append(d)
        if picked:
            return picked
        logger.warning("No OpenCL device matches %r; choosing automatically", wanted)
    dedicated = [d for d in gpus if not any(i in d.name.lower() for i in _INTEGRATED)]
    return dedicated or gpus


def _find_cpu() -> Engine | None:
    configured = os.environ.get("ULTRA_CLI")
    if configured and Path(configured).name == "ultra_cli_opencl":
        configured = str(Path(configured).with_name("ultra_cli"))
    binary = _first_existing(configured, "/usr/local/bin/ultra_cli", "engine/build/ultra_cli")
    return Engine(binary) if binary else None


def find_engine() -> Engine:
    mode = os.environ.get("ULTRA_ENGINE", "auto").strip().lower()
    if mode != "cpu":
        configured = os.environ.get("ULTRA_CLI")
        binary = _first_existing(
            os.environ.get("ULTRA_OPENCL_CLI"),
            Path(configured).with_name("ultra_cli_opencl") if configured else None,
            "/usr/local/bin/ultra_cli_opencl",
            "engine/build/ultra_cli_opencl",
        )
        kernel = _first_existing(
            os.environ.get("ULTRA_OPENCL_KERNEL"),
            "/usr/local/share/ultra/itm_kernel.cl",
            "engine/opencl/itm_kernel.cl",
        )
        devices = select_devices(probe_gpu(binary)) if binary and kernel else []
        if devices:
            return Engine(binary, kernel, tuple(devices))
        if mode == "gpu":
            logger.warning("ULTRA_ENGINE=gpu but no usable OpenCL GPU was found; using the CPU")
    cpu = _find_cpu()
    if not cpu:
        raise EngineError("No native runner found; build it with engine/build_native.sh")
    return cpu


def runner_args(artifact: SurfaceArtifact, request: dict) -> list[str]:
    tx_x, tx_y = to_xy(request["lat"], request["lon"], artifact.crs)
    args = {
        "surface": artifact.path,
        "width": artifact.width,
        "height": artifact.height,
        "min-x": artifact.min_x,
        "max-y": artifact.max_y,
        "resolution-m": artifact.resolution_m,
        "tx-x": tx_x,
        "tx-y": tx_y,
        "tx-height-m": request["tx_height_m"],
        "rx-height-m": request["rx_height_m"],
        "freq-mhz": request["frequency_mhz"],
        "tx-power-w": request["tx_power_w"],
        "tx-gain-dbi": request["tx_gain_dbi"],
        "rx-gain-dbi": request["rx_gain_dbi"],
        "loss-db": request["system_loss_db"] - request["calibration_db"],
        "rx-sensitivity-dbm": request["rx_sensitivity_dbm"],
        "dielect": request["ground_dielectric"],
        "conductivity": request["ground_conductivity"],
        "bend": request["atmosphere_bending"],
        "climate": request["radio_climate"],
        "pol": request["polarization"],
        "conf": request["confidence"],
        "rel": request["reliability"],
        "radius-m": request["radius_km"] * 1000.0,
    }
    return [part for key, value in args.items() for part in (f"--{key}", str(value))]


def device_env(device: Device) -> dict[str, str]:
    """Environment that makes a runner use this device and cache its programs."""
    cache = Path(os.environ.get("ULTRA_CL_CACHE_DIR") or Path(".cache/opencl").resolve())
    cache.mkdir(parents=True, exist_ok=True)
    return {
        "ULTRA_OPENCL_PLATFORM": str(device.platform),
        "ULTRA_OPENCL_DEVICE": str(device.device),
        "ULTRA_CL_CACHE_DIR": str(cache),
    }


class _Worker:
    """One ``--serve`` runner process."""

    def __init__(self, engine: Engine, device: Device | None, args: list[str], cancel: threading.Event) -> None:
        env = os.environ.copy()
        cmd = [str(engine.binary), *args, "--serve"]
        if device:
            cmd += ["--kernel", str(engine.kernel)]
            env |= device_env(device)
        self.cancel = cancel
        self.stderr: deque[str] = deque(maxlen=20)
        self.buffer = b""
        self.proc = subprocess.Popen(cmd, env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self._reader = threading.Thread(target=self._drain, daemon=True)
        self._reader.start()
        try:
            if self._line() != "ready":
                raise EngineError("runner did not start")
        except BaseException:
            self.close()
            raise

    def _drain(self) -> None:
        for raw in self.proc.stderr:
            self.stderr.append(raw.decode(errors="replace").strip())

    def _line(self) -> str:
        waited = 0.0
        fd = self.proc.stdout.fileno()
        while b"\n" not in self.buffer:
            if self.cancel.is_set():
                raise Cancelled()
            if not select.select([fd], [], [], 0.2)[0]:
                waited += 0.2
                if waited > TILE_TIMEOUT_S:
                    raise EngineError(f"runner gave no answer in {TILE_TIMEOUT_S:.0f} s")
                continue
            data = os.read(fd, 65536)
            if not data:
                self.proc.wait()
                self._reader.join(timeout=2)
                raise EngineError(f"runner exited ({self.proc.returncode}): {' | '.join(self.stderr) or 'no message'}")
            self.buffer += data
        line, self.buffer = self.buffer.split(b"\n", 1)
        return line.decode().strip()

    def _send(self, line: str) -> None:
        try:
            self.proc.stdin.write(line.encode() + b"\n")
            self.proc.stdin.flush()
        except OSError:
            pass  # the process died; _line() reports why

    def move_tx(self, col: int, row: int, height_m: float) -> None:
        self._send(f"tx {col} {row} {height_m}")

    def run(self, tile: Tile, prefix: Path) -> list[int]:
        """Compute a tile; returns the six ITM error counters."""
        self._send(f"tile {tile.x0} {tile.y0} {tile.width} {tile.height} {tile.step} {prefix}")
        parts = self._line().split()
        if len(parts) != 11 or parts[0] != "done":
            raise EngineError(f"unexpected runner answer: {' '.join(parts)}")
        return [int(v) for v in parts[5:]]

    def close(self) -> None:
        self.proc.kill()
        self.proc.wait()


def run_work(
    engine: Engine,
    args: list[str],
    items: Iterable,
    handle: Callable[[_Worker, object], None],
    cancel: threading.Event,
    *,
    cpu_fallback: bool = True,
) -> None:
    """Feed items to one worker per device; ``handle`` runs in that worker's
    thread. An item whose worker dies is retried on a fresh one and finally on
    the CPU, unless it cannot do this kind of run; if that fails too, the whole run fails."""
    todo: queue.SimpleQueue = queue.SimpleQueue()
    items = list(items)
    for item in items:
        todo.put((item, 0))
    remaining = len(items)
    lock = threading.Lock()
    finished = threading.Event()
    errors: list[BaseException] = []
    if not items:
        return

    def loop(device: Device | None) -> None:
        nonlocal remaining
        worker: _Worker | None = None
        on_cpu = False
        try:
            while not finished.is_set():
                if cancel.is_set():
                    raise Cancelled()
                try:
                    item, attempt = todo.get(timeout=0.1)
                except queue.Empty:
                    continue
                fallback = _find_cpu() if cpu_fallback and device and attempt == MAX_ATTEMPTS - 1 else None
                try:
                    if worker and on_cpu != bool(fallback):
                        worker.close()
                        worker = None
                    if worker is None:
                        on_cpu = bool(fallback)
                        worker = _Worker(fallback or engine, None if fallback else device, args, cancel)
                    handle(worker, item)
                except EngineError as exc:
                    if worker:
                        worker.close()
                        worker = None
                    if attempt + 1 >= MAX_ATTEMPTS:
                        raise
                    logger.warning("%s failed on %s, retrying: %s", item, device.name if device else "CPU", exc)
                    todo.put((item, attempt + 1))
                    continue
                with lock:
                    remaining -= 1
                    if remaining == 0:
                        finished.set()
        except BaseException as exc:  # noqa: BLE001 - re-raised in the caller
            errors.append(exc)
            finished.set()
        finally:
            if worker:
                worker.close()

    slots: list[Device | None] = list(engine.devices)[: len(items)] or [None]
    threads = [threading.Thread(target=loop, args=(d,), daemon=True) for d in slots]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if cancel.is_set():
        raise Cancelled()
    if errors:
        raise errors[0]
