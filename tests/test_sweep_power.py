"""Control-cadence traces (recorder ``cadence_s`` / CLI ``--cadence``) and per-episode board power
(``j_per_s`` of LIVE episodes from a tegrastats sampler; empty elsewhere, never 0).

A fake ``tegrastats`` (a shell script replaying a fixed log) stands in for the Jetson tool. Every
manifest and log here is a temp file; the tracked manifest.csv is never written.
"""

import os
import stat
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from latmpc import manifest as M
from latmpc import sweep
from latmpc.runtime import clock as ck
from latmpc.runtime.loop import run_from_config
from latmpc.timing import recorder
from latmpc.timing.cli import build_parser
from latmpc.timing.tegrastats import SUDO_ENV, PowerSampler

LM = Path(__file__).resolve().parents[1]
BASE = LM / "configs" / "episode_smoke.yaml"
TINY = ["T_s=0.3", "mppi.S=16", "mppi.U=5", "mppi.chunk=16", 'policy={"kind": "fixed", "S": 16, "U": 5}',
        'model={"kind": "nominal"}']
LIVE = ['clock={"mode": "LIVE"}']
REPLAY = ['clock={"mode": "REPLAY", "synth": {"n": 50, "lam": 2.0, "m": 0.2, "mean_run": 4.0, "seed": 1}}']
FAKE_LOG = ("11-17-2026 12:00:01 RAM 2400/7620MB CPU [12%@1510,8%@1510,off,off] GR3D_FREQ 45%@[624] "
            "cpu@45.2C gpu@46.1C VDD_IN 5200mW/5100mW VDD_CPU_GPU_CV 1200mW/1250mW\n")


class FakeRunner:
    """A rollout that takes ``sleep_s`` (onnxruntime-style runner for ``record_grid``)."""

    providers = ["fake"]

    def __init__(self, sleep_s=0.0):
        self.sleep_s = sleep_s

    def rollout(self, *a):
        if self.sleep_s:
            time.sleep(self.sleep_s)


def fake_tegrastats(d: Path) -> Path:
    """An executable that prints the fake log's lines every 50 ms, whatever its arguments."""
    log = d / "tegrastats.log"
    log.write_text(FAKE_LOG)
    exe = d / "tegrastats"
    exe.write_text(f'#!/usr/bin/env bash\nwhile true; do cat "{log}"; sleep 0.05; done\n')
    exe.chmod(exe.stat().st_mode | stat.S_IXUSR)
    return exe


class Cadence(unittest.TestCase):
    def grid(self, d, cadence_s=None, sleep_s=0.0, n_reps=6):
        return recorder.record_grid("onnxruntime", lambda U: FakeRunner(sleep_s), [8], [5], n_warmup=2,
                                    n_reps=n_reps, device="cpu", device_mode="", out_dir=Path(d) / "t",
                                    manifest_path=Path(d) / "m.csv", model_name="fake",
                                    sampler=PowerSampler(exe=None), cadence_s=cadence_s)

    def test_cadence_spaces_calls_and_writes_header(self):
        with tempfile.TemporaryDirectory() as d:
            row = self.grid(d, cadence_s=0.02)[0]
            path = Path(row["trace_path"])
            self.assertEqual(path.read_text().splitlines()[0], "# cadence_s: 0.02")
            tr = ck.read_trace(path)
            self.assertEqual(tr.meta["comments"], {"cadence_s": "0.02"})
            self.assertEqual(len(tr), 6)
            # Starts sit on the grid from the first call (recorder._Cadence): call k never starts before k periods,
            # and is late by less than one period (no grid point skipped). Checked against the grid, not per gap: a
            # sleep that overshoots by 0.2 ms shortens the next gap by as much, which is on the grid but failed under load.
            late = tr.t - tr.t[0] - 0.02 * np.arange(len(tr))
            self.assertTrue((late >= -1e-4).all(), late)
            self.assertTrue((late < 0.015).all(), late)       # on the grid, not later
            self.assertTrue((np.diff(tr.t) > 0.01).all(), np.diff(tr.t))
            self.assertIn("cadence_s=0.02", row["notes"])

    def test_default_unchanged(self):
        with tempfile.TemporaryDirectory() as d:
            row = self.grid(d)[0]
            text = Path(row["trace_path"]).read_text()
            self.assertTrue(text.startswith("latency_s,"))
            self.assertNotIn("cadence", text + row["notes"])
            self.assertLess(float(np.diff(ck.read_trace(row["trace_path"]).t).max()), 0.01)
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            # the config hash of a default cell is the one from before cadence support; a cadence cell differs
            self.assertNotEqual(self.grid(d1)[0]["config_hash"], self.grid(d2, cadence_s=0.05, n_reps=2)[0]["config_hash"])

    def test_overrun_moves_to_next_grid_point(self):
        with tempfile.TemporaryDirectory() as d:
            row = self.grid(d, cadence_s=0.02, sleep_s=0.025, n_reps=4)[0]
            gaps = np.diff(ck.read_trace(row["trace_path"]).t)
            self.assertTrue((np.abs(gaps - 0.04) < 0.012).all(), gaps)   # 25 ms call: every second point

    def test_bad_cadence_and_cli(self):
        for bad in (0, -0.05, float("nan")):
            with self.assertRaises(ValueError):
                recorder.check_cadence(bad)
        p = build_parser()
        self.assertEqual(p.parse_args(["--backend", "torch-cpu", "--cadence", "0.05"]).cadence, 0.05)
        self.assertIsNone(p.parse_args(["--backend", "torch-cpu"]).cadence)


class EpisodePower(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)
        self.m = self.d / "m.csv"
        env = mock.patch.dict(os.environ, {})
        env.start()
        os.environ.pop(SUDO_ENV, None)
        self.addCleanup(env.stop)
        self.addCleanup(self.tmp.cleanup)

    def run_ep(self, clock, power):
        return run_from_config(BASE, self.m, None, overrides=TINY + clock, power=power)

    def test_live_fake_tegrastats_fills_j_per_s(self):
        s = PowerSampler(exe=str(fake_tegrastats(self.d)), interval_ms=50)
        res = self.run_ep(LIVE, s)
        row = M.read_manifest(self.m)[-1]
        self.assertEqual(row["clock"], "LIVE")
        self.assertAlmostEqual(float(row["j_per_s"]), 5.2, places=6)     # VDD_IN instant value
        self.assertIn("power_source=tegrastats", row["notes"])
        self.assertRegex(row["notes"], r"power_n=[1-9]")
        self.assertFalse(s.active, "the episode stops the sampler it started")
        self.assertLess(res.info["loop_perf0"], res.info["loop_perf1"])

    def test_empty_elsewhere_never_zero(self):
        exe = str(fake_tegrastats(self.d))
        cases = [("live, no tegrastats (off-Jetson)", LIVE, PowerSampler(exe=None)),
                 ("live, no sampler", LIVE, None),
                 ("replay with a sampler", REPLAY, PowerSampler(exe=exe, interval_ms=50))]
        for i, (what, clock, s) in enumerate(cases):
            with self.subTest(what):
                self.run_ep(clock, s)
                row = M.read_manifest(self.m)[i]
                self.assertEqual(row["j_per_s"], "")
                self.assertNotIn("power_source", row["notes"])
                if s is not None:
                    self.assertFalse(s.active)
                    if s.exe is not None:
                        self.assertEqual(s.samples, [], "non-LIVE clocks never start tegrastats")

    def test_zero_power_or_no_sample_in_window_is_empty(self):
        from latmpc.runtime.loop import _episode_power
        s = PowerSampler(exe=None, samples=[(1.0, 5000.0)])
        self.assertEqual(_episode_power(s, {"loop_perf0": 2.0, "loop_perf1": 3.0}), (None, ""))
        s = PowerSampler(exe=None, samples=[(2.5, 0.0)])
        self.assertEqual(_episode_power(s, {"loop_perf0": 2.0, "loop_perf1": 3.0}), (None, ""))
        s = PowerSampler(exe=None, samples=[(1.9, 4000.0), (2.5, 6000.0)])
        self.assertAlmostEqual(_episode_power(s, {"loop_perf0": 2.0, "loop_perf1": 3.0})[0], 5.0)
        self.assertEqual(_episode_power(None, {"loop_perf0": 2.0, "loop_perf1": 3.0}), (None, ""))


class SweepPower(unittest.TestCase):
    def test_sweep_passes_a_sampler_to_live_jobs_only(self):
        grid = {"name": "power_smoke", "base": str(BASE),
                "set": {"T_s": 0.3, "mppi.S": 16, "mppi.U": 5, "mppi.chunk": 16,
                        "policy": {"kind": "fixed", "S": 16, "U": 5}, "model": {"kind": "nominal"}},
                # an explicit model axis: a grid without one hits the sweep runner's missing-axis KeyError (reported)
                "axes": {"model": [{"id": "nominal", "set": {}}],
                         "clock": [{"id": "live", "set": {"clock": {"mode": "LIVE"}}},
                                   {"id": "replay", "set": {"clock": {"mode": "REPLAY", "synth": {
                                       "n": 50, "lam": 2.0, "m": 0.2, "mean_run": 4.0, "seed": 1}}}}]}}
        g = sweep.load_grid(grid)
        with tempfile.TemporaryDirectory() as d, mock.patch.dict(os.environ, {}):
            os.environ.pop(SUDO_ENV, None)
            exe = str(fake_tegrastats(Path(d)))
            made = []

            def factory():
                made.append(PowerSampler(exe=exe, interval_ms=50))
                return made[-1]
            m = Path(d) / "m.csv"
            for j in g.jobs:
                sweep.run_job(g, j, m, None, power_factory=factory)
            rows = {r["clock"]: r for r in M.read_manifest(m)}
        self.assertEqual(len(made), 1, "one sampler, for the LIVE job")
        self.assertAlmostEqual(float(rows["LIVE"]["j_per_s"]), 5.2, places=6)
        self.assertEqual(rows["REPLAY"]["j_per_s"], "")
        self.assertIn("sweep_key=", rows["LIVE"]["notes"])


if __name__ == "__main__":
    unittest.main()
