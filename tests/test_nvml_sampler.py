"""P-04: the NVML power sampler (latmpc.timing.nvml) with fake readers, plus its use by the
recorder's notes, the idle baseline and the --power option. No GPU needed."""

import csv
import tempfile
import time
import unittest
from pathlib import Path

from latmpc.timing.nvml import NvmlSampler, make_sampler
from latmpc.timing.tegrastats import PowerSampler


class FakeCounter:
    """A counter that advances at ``watts`` W in steps of ``period`` s (like NVML's ~100 ms)."""

    def __init__(self, watts=100.0, period=0.02):
        self.t0, self.w, self.period = time.perf_counter(), watts, period

    def energy_mj(self):
        dt = time.perf_counter() - self.t0
        return int(dt // self.period) * self.period * self.w * 1000.0

    def power_mw(self):
        return self.w * 1000.0


class TestNvmlSampler(unittest.TestCase):
    def test_interpolation_exact_points(self):
        s = NvmlSampler(read_energy_mj=lambda: 0.0)
        s.counter = [(0.0, 0.0), (1.0, 1000.0), (2.0, 3000.0)]
        self.assertAlmostEqual(s.energy_j(0.5, 1.5), 1.5)       # 0.5 J + 1.0 J
        self.assertAlmostEqual(s.mean_power_w(0.5, 1.5), 1.5)
        self.assertIsNone(s.energy_j(-1.0, 1.0))                  # before the first sample
        self.assertIsNone(s.energy_j(1.0, 0.5))                   # reversed window

    def test_live_window_matches_power(self):
        c = FakeCounter(watts=100.0, period=0.02)
        with NvmlSampler(interval_ms=5, read_energy_mj=c.energy_mj, read_power_mw=c.power_mw) as s:
            self.assertTrue(s.active)
            t0 = time.perf_counter()
            time.sleep(0.6)
            t1 = time.perf_counter()
            w = s.mean_power_w(t0, t1)        # brackets t1 by reading once more
        self.assertFalse(s.active)
        self.assertIsNotNone(w)
        self.assertLess(abs(w - 100.0), 100.0 * 0.02 / 0.6 * 2 + 1.0)   # step error ~ period / window
        self.assertTrue(all(p == 100000.0 for _, p in s.samples))
        ts = [t for t, _ in s.counter]
        self.assertEqual(ts, sorted(ts))

    def test_noop_without_nvml(self):
        s = NvmlSampler(index=10_000)          # no such GPU (or no NVML at all): no-op
        self.assertIsNone(s.exe)
        with s:
            self.assertFalse(s.active)
        self.assertIsNone(s.energy_j(0.0, 1.0))

    def test_make_sampler(self):
        self.assertIsInstance(make_sampler("tegrastats"), PowerSampler)
        self.assertIsInstance(make_sampler("nvml"), NvmlSampler)
        n = make_sampler("none")
        self.assertIsNone(n.exe)
        with n:
            self.assertFalse(n.active)
        with self.assertRaises(ValueError):
            make_sampler("rapl")


class TestNvmlInRecorders(unittest.TestCase):
    def test_idle_row_names_the_source(self):
        from latmpc.timing.idle import record_idle
        c = FakeCounter(watts=20.0, period=0.01)
        s = NvmlSampler(interval_ms=5, read_energy_mj=c.energy_mj, read_power_mw=c.power_mw)
        with tempfile.TemporaryDirectory() as d:
            m = Path(d) / "manifest.csv"
            row = record_idle(0.3, device="rtx5080", device_mode="", out_dir=Path(d) / "idle",
                              manifest_path=m, sampler=s)
            self.assertIsNotNone(row)
            self.assertIn("power_source=nvml-gpu-board", row["notes"])
            self.assertLess(abs(float(row["j_per_s"]) - 20.0), 2.0)
            with open(row["trace_path"], newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertTrue(rows and all(float(r["power_mw"]) == 20000.0 for r in rows))

    def test_timing_row_names_the_source(self):
        from latmpc.models import JEPAModel
        from latmpc.timing.recorder import record_grid
        c = FakeCounter(watts=50.0, period=0.01)
        s = NvmlSampler(interval_ms=5, read_energy_mj=c.energy_mj, read_power_mw=c.power_mw)
        with tempfile.TemporaryDirectory() as d:
            rows = record_grid("torch-cpu", JEPAModel(), [8], [5], 1, 3, device="test",
                               device_mode="", out_dir=d, manifest_path=Path(d) / "m.csv",
                               sampler=s)
        self.assertEqual(len(rows), 1)
        self.assertIn("power_source=nvml-gpu-board", rows[0]["notes"])

    def test_cli_power_option(self):
        from latmpc.timing.cli import build_parser
        self.assertEqual(build_parser().parse_args(["--backend", "torch-cpu"]).power, "tegrastats")
        self.assertEqual(build_parser().parse_args(["--backend", "torch-cpu", "--power", "nvml"]).power,
                         "nvml")


class TestLoopContentionLabel(unittest.TestCase):
    def test_contention_reaches_the_row(self):
        from latmpc.runtime.loop import run_from_config
        with tempfile.TemporaryDirectory() as d:
            m = Path(d) / "m.csv"
            run_from_config("configs/episode_smoke.yaml", m, None,
                            overrides=["T_s=0.2", "contention=gpu-vit30"])
            with open(m, newline="") as fh:
                rows = list(csv.DictReader(fh))
        self.assertEqual(rows[-1]["contention"], "gpu-vit30")


if __name__ == "__main__":
    unittest.main()
