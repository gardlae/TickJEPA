"""NVML power sampler for discrete NVIDIA GPUs (P-04, the RTX 5080 device point).

:class:`NvmlSampler` has the interface of :class:`latmpc.timing.tegrastats.PowerSampler`
(context manager, ``active``, ``exe``, ``interval_ms``, ``samples``, ``energy_j(t0, t1)``,
``mean_power_w(t0, t1)``, ``source``), so ``record_grid`` and ``record_idle`` take it unchanged.

* Energy comes from NVML's cumulative counter (``nvmlDeviceGetTotalEnergyConsumption``, mJ since
  driver load), read every ``interval_ms`` by a daemon thread and linearly interpolated at t0 and t1.
  Measured on the RTX 5080 (driver 595.91, 2026-11-13): the counter advances about every 100 ms and
  over 5 s agrees with the mean of ``nvmlDeviceGetPowerUsage`` within 0.3 %. So a window shorter than
  a few seconds has an energy error of up to about one update period times the power; the recorder's
  ``wall_s`` gives the window, choose ``n_reps`` so it is several seconds.
* ``samples`` holds ``(t_perf_counter, power_mW)`` from ``nvmlDeviceGetPowerUsage`` (as the
  tegrastats sampler's), for the idle baseline's CSV; energy never uses them.
* The scope is the GPU board only (NVML), not the CPU or the host: ``source = "nvml-gpu-board"``.
  On a Jetson the tegrastats rail is the whole board, so the two are not the same quantity.
* Off-NVIDIA (no ``pynvml`` = the ``nvidia-ml-py`` package, or no device) it is a no-op:
  ``active`` is False and ``exe`` is None, as ``PowerSampler`` off-Jetson.
* Tests pass ``read_energy_mj`` / ``read_power_mw`` callables instead of NVML.
"""

from __future__ import annotations

import bisect
import threading
import time
from dataclasses import dataclass, field
from typing import Callable


def _nvml_readers(index: int):
    """(read_energy_mj, read_power_mw) for GPU ``index``, or None when NVML is unavailable."""
    try:
        import pynvml
        pynvml.nvmlInit()
        h = pynvml.nvmlDeviceGetHandleByIndex(int(index))
        pynvml.nvmlDeviceGetTotalEnergyConsumption(h)     # raises on GPUs without the counter
    except Exception:   # noqa: BLE001  ImportError, NVMLError_*: no NVML here
        return None
    return (lambda: int(pynvml.nvmlDeviceGetTotalEnergyConsumption(h)),
            lambda: float(pynvml.nvmlDeviceGetPowerUsage(h)))


@dataclass
class NvmlSampler:
    """Background NVML reader; use as a context manager. No-op without NVML."""

    interval_ms: int = 50
    index: int = 0
    read_energy_mj: Callable[[], float] | None = None
    read_power_mw: Callable[[], float] | None = None
    samples: list = field(default_factory=list)    # (t_perf_counter, power_mW)
    counter: list = field(default_factory=list)    # (t_perf_counter, energy_mJ), t increasing
    source: str = "nvml-gpu-board"
    exe: str | None = None
    _thread: threading.Thread | None = None
    _stop: threading.Event = field(default_factory=threading.Event)
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _on: bool = False

    def __post_init__(self):
        if self.read_energy_mj is None:
            r = _nvml_readers(self.index)
            if r is not None:
                self.read_energy_mj, self.read_power_mw = r
        if self.read_energy_mj is not None:
            self.exe = "nvml"

    @property
    def active(self) -> bool:
        return self._on

    def sample(self) -> None:
        """Read the counter (and power) once, now."""
        t = time.perf_counter()
        e = float(self.read_energy_mj())
        p = None if self.read_power_mw is None else float(self.read_power_mw())
        with self._lock:
            self.counter.append((t, e))
            if p is not None:
                self.samples.append((t, p))

    def _pump(self) -> None:
        while not self._stop.wait(self.interval_ms / 1000.0):
            try:
                self.sample()
            except Exception:   # noqa: BLE001  a transient NVML error must not kill the run
                pass

    def start(self) -> "NvmlSampler":
        if self.read_energy_mj is None:
            return self
        self._stop.clear()
        self.sample()
        self._on = True
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._thread is not None:
            self._stop.set()
            self._thread.join(timeout=5)
            self._thread = None
        if self._on:
            try:
                self.sample()
            except Exception:   # noqa: BLE001
                pass
        self._on = False

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def _energy_at(self, t: float, pts: list) -> float | None:
        ts = [p[0] for p in pts]
        i = bisect.bisect_left(ts, t)
        if i < len(ts) and ts[i] == t:
            return pts[i][1]
        if i == 0 or i == len(ts):
            return None          # t outside the sampled range: no extrapolation
        (ta, ea), (tb, eb) = pts[i - 1], pts[i]
        return ea + (eb - ea) * (t - ta) / (tb - ta)

    def energy_j(self, t0: float, t1: float) -> float | None:
        """Energy over [t0, t1] in J, or None if the counter does not bracket the window."""
        if t1 < t0:
            return None
        with self._lock:
            last = self.counter[-1][0] if self.counter else None
        if self._on and last is not None and last < t1:
            self.sample()        # the window just ended: read once so it is bracketed
        with self._lock:
            pts = list(self.counter)
        e0, e1 = self._energy_at(t0, pts), self._energy_at(t1, pts)
        if e0 is None or e1 is None:
            return None
        return (e1 - e0) / 1000.0

    def mean_power_w(self, t0: float, t1: float) -> float | None:
        e = self.energy_j(t0, t1)
        return None if e is None or t1 <= t0 else e / (t1 - t0)


def log_to_csv(out, interval_ms: int = 50, index: int = 0, stop=None) -> int:
    """Write ``t_unix, t_perf, energy_mj, power_mw`` every ``interval_ms`` until ``stop()`` is true
    (or SIGTERM / SIGINT in :func:`main`). For episode energy: an episode's J is the counter difference
    between its start and end (unix times kept by the caller, e.g. run_5080_device.sh's index CSV).
    Returns the number of rows written; 0 (and no file) when NVML is unavailable."""
    import csv
    from pathlib import Path
    r = _nvml_readers(index)
    if r is None:
        print("nvml: NVML unavailable: nothing logged")
        return 0
    read_e, read_p = r
    stop = stop or (lambda: False)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(("t_unix", "t_perf", "energy_mj", "power_mw"))
        while not stop():
            w.writerow((repr(time.time()), repr(time.perf_counter()), read_e(), read_p()))
            n += 1
            if n % 20 == 0:
                fh.flush()
            time.sleep(interval_ms / 1000.0)
    return n


def main(argv=None) -> int:
    """``python3 -m latmpc.timing.nvml --out power.csv [--interval-ms 50]``: log until SIGTERM."""
    import argparse
    import signal
    ap = argparse.ArgumentParser(description="Log the NVML energy counter and power to a CSV until SIGTERM")
    ap.add_argument("--out", required=True)
    ap.add_argument("--interval-ms", type=int, default=50)
    ap.add_argument("--index", type=int, default=0)
    a = ap.parse_args(argv)
    term = []
    signal.signal(signal.SIGTERM, lambda *_: term.append(1))
    signal.signal(signal.SIGINT, lambda *_: term.append(1))
    n = log_to_csv(a.out, a.interval_ms, a.index, stop=lambda: bool(term))
    print(f"nvml: {n} rows -> {a.out}")
    return 0


POWER_CHOICES = ("tegrastats", "nvml", "none")


def make_sampler(kind: str = "tegrastats", *, interval_ms: int | None = None):
    """The sampler for ``--power``: ``tegrastats`` (default; no-op off-Jetson), ``nvml``, ``none``."""
    from latmpc.timing.tegrastats import PowerSampler
    if kind == "tegrastats":
        return PowerSampler() if interval_ms is None else PowerSampler(interval_ms=interval_ms)
    if kind == "nvml":
        return NvmlSampler() if interval_ms is None else NvmlSampler(interval_ms=interval_ms)
    if kind == "none":
        return PowerSampler(exe=None)
    raise ValueError(f"--power must be one of {POWER_CHOICES}")


if __name__ == "__main__":
    raise SystemExit(main())
