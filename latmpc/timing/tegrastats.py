"""tegrastats power/frequency sampler and nvpmodel reader (L-10a).

Patterns follow ``experiments/envelope/latency_traces/recorder.py`` (copied, not imported).

[assume, verify on device] Line format (JetPack 6.x, Orin Nano), JetPack versions differ::

    11-07-2026 12:00:01 RAM 2400/7620MB (lfb 1x4MB) SWAP 0/3810MB (cached 0MB)
    CPU [12%@1510,8%@1510,5%@1510,3%@1510,off,off] EMC_FREQ 0%@2133 GR3D_FREQ 45%@[624]
    ... cpu@45.2C soc2@44C gpu@46.1C tj@46.1C VDD_IN 5120mW/5200mW VDD_CPU_GPU_CV 1200mW/1250mW

* Power rails are ``NAME <instant>mW/<average>mW``; we use the INSTANT value. Total board
  power is ``VDD_IN`` (Orin Nano/NX/AGX) or ``VIN_SYS_5V0`` (older Nano); first present wins.
  Which rail the DC-input power sits on must be checked on the device (VERIFY).
* ``GR3D_FREQ <util>%@<MHz>`` or ``@[<MHz>]``; CPU cores ``<util>%@<MHz>`` or ``off``.
* Temperatures ``<name>@<value>C``.

Energy: J/call = integral of the sampled total power (rectangle rule, each sample held until
the next) over the measured window / number of calls. Sampling at 100 ms is coarse next to
millisecond calls, so J/call is a mean over a whole cell, not per call. Off-Jetson (no
``tegrastats`` executable) the sampler is a no-op and every reading is None.

Root (A-02b, opt-in, default off): if ``latmpc.timing.doctor`` finds that tegrastats needs root,
set ``PowerSampler(sudo=True)`` or ``LATMPC_TEGRASTATS_SUDO=1`` in the environment (the device
runner's jobs inherit it). The sampler then runs ``sudo -n <tegrastats path> --interval <ms>``,
exactly the command line A-02i's sudoers file lists (``-n``: fail instead of prompting), without
``stdbuf`` (sudo drops its ``LD_PRELOAD``, and the sudoers file lists no ``stdbuf``).
[assume, VERIFY on device] tegrastats line-buffers its own output when piped; if timestamps
arrive late and batched under sudo, that has to be fixed in the sudoers file, not here.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import threading
import time
from dataclasses import dataclass, field

POWER_RAILS = ("VDD_IN", "VIN_SYS_5V0")  # [assume] total-board rails, first present wins
SUDO_ENV = "LATMPC_TEGRASTATS_SUDO"      # "1": run tegrastats through `sudo -n` (opt-in, A-02b)

_RAIL = re.compile(r"\b([A-Z][A-Z0-9_]*)\s+(\d+)mW/(\d+)mW")
_GR3D = re.compile(r"GR3D_FREQ\s+(\d+)%(?:@\[?(\d+)(?:,\d+)*\]?)?")
_CPU = re.compile(r"CPU\s+\[([^\]]*)\]")
_TEMP = re.compile(r"\b([A-Za-z0-9_]+)@(-?\d+(?:\.\d+)?)C\b")


def parse_line(line: str) -> dict:
    """Parse one tegrastats line.

    Returns ``power_mw`` (total-board rail instant value or None), ``rails`` {name: mW},
    ``gpu_mhz``, ``gpu_util``, ``cpu_mhz`` (list; None for off cores), ``temps`` {name: C}.
    Missing fields are None / empty rather than guessed.
    """
    rails = {m.group(1): float(m.group(2)) for m in _RAIL.finditer(line)}
    power = next((rails[r] for r in POWER_RAILS if r in rails), None)
    g = _GR3D.search(line)
    gpu_util = float(g.group(1)) if g else None
    gpu_mhz = float(g.group(2)) if g and g.group(2) else None
    cpu_mhz = None
    c = _CPU.search(line)
    if c:
        cpu_mhz = []
        for core in c.group(1).split(","):
            m = re.search(r"@(\d+)", core)
            cpu_mhz.append(float(m.group(1)) if m else None)
    temps = {m.group(1): float(m.group(2)) for m in _TEMP.finditer(line)}
    return {"power_mw": power, "rails": rails, "gpu_mhz": gpu_mhz, "gpu_util": gpu_util,
            "cpu_mhz": cpu_mhz, "temps": temps}


def nvpmodel_query() -> str | None:
    """Output of ``nvpmodel -q`` on a Jetson (the 'NV Power Mode' name), else None."""
    exe = shutil.which("nvpmodel")
    if exe is None:
        return None
    try:
        out = subprocess.run([exe, "-q"], capture_output=True, text=True, timeout=10).stdout
    except (OSError, subprocess.SubprocessError) as exc:
        return f"unavailable: {exc}"
    for line in out.splitlines():
        if "NV Power Mode" in line:
            return line.split(":", 1)[-1].strip()
    return out.strip() or "unknown"


def integrate_energy(samples: list[tuple[float, float]], t0: float, t1: float) -> float | None:
    """Joules over [t0, t1] from (t, power_mW) samples, each held until the next sample.

    The reading valid at t0 is the last sample at or before t0 (else the first one).
    Returns None with no samples.
    """
    if not samples or t1 <= t0:
        return None if not samples else 0.0
    pts = sorted(samples)
    j, p_cur = 0.0, pts[0][1]
    t_cur = t0
    for t, p in pts:
        if t <= t0:
            p_cur = p
            continue
        if t >= t1:
            break
        j += p_cur * (t - t_cur)
        t_cur, p_cur = t, p
    j += p_cur * (t1 - t_cur)
    return j / 1000.0  # mW * s = mJ -> J


@dataclass
class PowerSampler:
    """Background ``tegrastats`` reader; use as a context manager. No-op off-Jetson."""

    interval_ms: int = 100
    exe: str | None = field(default_factory=lambda: shutil.which("tegrastats"))
    samples: list = field(default_factory=list)   # (t_perf_counter, power_mW)
    last: dict = field(default_factory=dict)
    sudo: bool = field(default_factory=lambda: os.environ.get(SUDO_ENV, "") == "1")
    _proc: subprocess.Popen | None = None
    _thread: threading.Thread | None = None

    @property
    def active(self) -> bool:
        return self._proc is not None

    def start(self) -> "PowerSampler":
        if self.exe is None:
            return self
        try:
            self._proc = subprocess.Popen(self.command(),
                                          stdout=subprocess.PIPE, text=True, bufsize=1)
        except OSError:
            self._proc = None
            return self
        self._thread = threading.Thread(target=self._pump, daemon=True)
        self._thread.start()
        return self

    def command(self) -> list[str]:
        """The tegrastats command line: ``sudo -n <exe> --interval <ms>`` when ``sudo`` is set."""
        cmd = [self.exe, "--interval", str(self.interval_ms)]
        if self.sudo:
            return ["sudo", "-n", *cmd]
        if shutil.which("stdbuf"):   # piped stdout may be block-buffered: late, batched timestamps
            cmd = ["stdbuf", "-oL", *cmd]
        return cmd

    def _pump(self) -> None:
        for line in self._proc.stdout:
            self.feed(line)

    def feed(self, line: str, t: float | None = None) -> None:
        d = parse_line(line)
        if d["power_mw"] is not None:
            self.samples.append((time.perf_counter() if t is None else t, d["power_mw"]))
        self.last = d

    def stop(self) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self._proc.kill()
            self._proc = None

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()

    def energy_j(self, t0: float, t1: float) -> float | None:
        return integrate_energy(self.samples, t0, t1)

    def mean_power_w(self, t0: float, t1: float) -> float | None:
        e = self.energy_j(t0, t1)
        return None if e is None or t1 <= t0 else e / (t1 - t0)
