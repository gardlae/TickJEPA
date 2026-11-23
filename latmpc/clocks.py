"""Clock state of the host: are the CPU and GPU clocks fixed? (D-053, 2026-11-15)

    python3 -m latmpc.clocks            # key=value lines; run_device_point.sh appends them to run_info.txt

On the Orin Nano the clock governors, not the network, set LIVE latency: at default clocks the GPU stays at its
306 MHz minimum (``nvhost_podgov``) and ``schedutil`` drops the CPU to 730 MHz between replans, so the CUDA-graphs
plan takes 15-25 ms; after ``sudo jetson_clocks`` it takes 6-9 ms (results/diagnostics/trt-stages-2026-11-15/).
D-053 (b) runs every device at fixed clocks, so each row must say which clocks it ran at.

Reads sysfs only (stdlib, no torch, never sudo). Rules:

* CPU: every cpufreq policy under ``sys/devices/system/cpu/cpufreq/policy*`` is fixed when its governor is
  ``performance`` or its ``scaling_min_freq`` equals ``scaling_max_freq`` (``jetson_clocks`` sets min = max at the
  power mode's cap, which can be below ``cpuinfo_max_freq``). A policy with no online CPU (empty ``affected_cpus``,
  or nothing readable: the kernel answers EBUSY, e.g. cores 4-5 in a Jetson mode that takes them offline) is
  skipped. "Fixed" means governor-pinned: under Intel ``intel_pstate`` the ``performance`` governor still lets the
  hardware vary frequency and turbo.
* GPU: a Jetson GPU devfreq node (``sys/class/devfreq/*.gpu``) is fixed when ``min_freq`` equals ``max_freq``. A
  desktop GPU's clocks are not read here (``gpu=not-read``; lock them with ``nvidia-smi -lgc`` and say so).
* ``clocks``: ``fixed`` when the CPU is fixed and the GPU is fixed or has no devfreq node; ``scaling`` when any part
  scales; ``unknown`` when there is no cpufreq at all (most cloud VMs: the hypervisor owns the clocks).
* ``clock_tag``: the mode-label suffix of a fixed host, ``jc`` on a Jetson (as the ``MAXN_SUPER-jc`` rows,
  18bab22), ``perf`` elsewhere; empty unless ``clocks=fixed``.
"""

from __future__ import annotations

import argparse
from pathlib import Path


def _read(p: Path) -> str | None:
    try:
        return p.read_text().strip()
    except OSError:
        return None


def read_state(root: str | Path = "/") -> dict:
    """The host's clock state (module docstring); ``root`` is a fake sysfs root in tests."""
    root = Path(root)
    pols = []
    pol_dirs = (root / "sys/devices/system/cpu/cpufreq").glob("policy*")
    for d in sorted(pol_dirs, key=lambda d: (len(d.name), d.name)):     # policy2 before policy10
        gov = _read(d / "scaling_governor")
        lo, hi = _read(d / "scaling_min_freq"), _read(d / "scaling_max_freq")
        if _read(d / "affected_cpus") == "" or (gov is None and lo is None and hi is None):
            continue                                       # no online CPU in this policy
        pols.append({"name": d.name, "governor": gov, "min": lo, "max": hi,
                     "fixed": gov == "performance" or (lo is not None and lo == hi)})
    gpus = []
    for d in sorted((root / "sys/class/devfreq").glob("*.gpu")):
        lo, hi = _read(d / "min_freq"), _read(d / "max_freq")
        gpus.append({"name": d.name, "governor": _read(d / "governor"), "min": lo, "max": hi,
                     "fixed": lo is not None and lo == hi})
    cpu_fixed = bool(pols) and all(p["fixed"] for p in pols)
    gpu_fixed = all(g["fixed"] for g in gpus)
    if not pols:
        clocks = "unknown"
    else:
        clocks = "fixed" if cpu_fixed and gpu_fixed else "scaling"
    tag = ("jc" if gpus else "perf") if clocks == "fixed" else ""
    return {
        "clocks": clocks,
        "clock_tag": tag,
        "cpu_governors": ",".join(sorted({p["governor"] or "?" for p in pols})),
        "cpu_khz": " ".join(f"{p['name']}:{p['min']}-{p['max']}" for p in pols),
        "gpu": ("devfreq" if gpus else "not-read"),
        "gpu_governor": ",".join(sorted({g["governor"] or "?" for g in gpus})),
        "gpu_hz": " ".join(f"{g['name']}:{g['min']}-{g['max']}" for g in gpus),
    }


def format_state(state: dict) -> str:
    return "\n".join(f"{k}={v}" for k, v in state.items())


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--root", default="/", help="sysfs root (tests)")
    a = p.parse_args(argv)
    print(format_state(read_state(a.root)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
