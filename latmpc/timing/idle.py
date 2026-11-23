"""Idle-power baseline (L-10c): `python3 -m latmpc.timing.idle --seconds 60 --device orin-nano`.

Logs tegrastats for ``--seconds`` with nothing else running and writes one ``kind=timing``,
``policy=idle`` manifest row (``j_per_s`` = mean board power in W, from the total-power rail) plus
a CSV of the power samples (``t_s, power_mw``). Off-Jetson (no tegrastats) it prints a skip
notice and writes nothing. The timing-card summary reads this row as the idle W of the mode, so
run it once per power mode, right after the mode has settled, with no other job running.
[assume] the board rail named in ``tegrastats.POWER_RAILS`` is the total power (VERIFY on device).
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

from latmpc.manifest import DEFAULT_MANIFEST, append_row
from latmpc.timing.tegrastats import PowerSampler, nvpmodel_query


def record_idle(seconds: float, *, device: str, device_mode: str | None = None,
                out_dir: str | Path = "traces/idle", manifest_path: str | Path = DEFAULT_MANIFEST,
                sampler: PowerSampler | None = None, sleep=time.sleep) -> dict | None:
    """Record the baseline; returns the manifest row, or None when nothing could be sampled."""
    sampler = sampler if sampler is not None else PowerSampler()
    if sampler.exe is None and not sampler.samples:
        print("idle: tegrastats not found (not a Jetson): skipped, nothing written")
        return None
    if device_mode is None:
        device_mode = nvpmodel_query() or ""
    with sampler:
        t0 = time.perf_counter()
        sleep(seconds)
        t1 = time.perf_counter()
        samples = list(sampler.samples)
    if not samples:
        print("idle: tegrastats produced no power samples (rail not found?): nothing written")
        return None
    mean_mw = sum(p for _, p in samples) / len(samples)
    # time-weighted mean over the window (consistent with the energy integral used elsewhere)
    w = sampler.mean_power_w(t0, t1)
    watts = w if w is not None else mean_mw / 1000.0
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / f"idle_{stamp}.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh, lineterminator="\n")
        wr.writerow(("t_s", "power_mw"))
        for t, p in samples:
            wr.writerow((repr(t - t0), repr(p)))
    cfg = {"what": "idle", "seconds": float(seconds), "device_mode": device_mode,
           "interval_ms": sampler.interval_ms}
    row = {"kind": "timing", "seed": 0, "device": device, "device_mode": device_mode,
           "model": "none", "policy": "idle", "j_per_s": watts, "wall_s": t1 - t0,
           "trace_path": str(csv_path),
           "notes": f"L-10c idle baseline; n_samples={len(samples)}; mean_w={watts:.4g}; "
                    f"power_source={getattr(sampler, 'source', 'tegrastats')}; "
                    f"interval_ms={sampler.interval_ms}"}
    out = append_row(row, manifest_path, cfg=cfg)
    print(f"idle: {watts:.3f} W over {t1 - t0:.1f} s, {len(samples)} samples -> {csv_path}; {out['run_id']}")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--device", "--device-label", dest="device", default="orin-nano")
    ap.add_argument("--device-mode", default=None, help="default: `nvpmodel -q`")
    ap.add_argument("--out-dir", default="traces/idle")
    ap.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    ap.add_argument("--power", default="tegrastats", choices=("tegrastats", "nvml"),
                    help="power source: tegrastats (Jetson board rail) or nvml (discrete GPU board)")
    a = ap.parse_args(argv)
    from latmpc.timing.nvml import make_sampler
    record_idle(a.seconds, device=a.device, device_mode=a.device_mode, out_dir=a.out_dir,
                manifest_path=a.manifest, sampler=make_sampler(a.power))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
