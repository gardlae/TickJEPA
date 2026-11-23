"""L-12: contention generators (CPU only; CUDA paths are skipped)."""

import json
import os
import signal
import statistics
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path

import torch

from latmpc.runtime.stress import CpuStressor, GpuNeighbour, Stress, make_vit

ROOT = Path(__file__).resolve().parents[1]


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    try:   # a zombie still answers kill(0)
        with open(f"/proc/{pid}/stat") as f:
            return f.read().rsplit(")", 1)[1].split()[0] != "Z"
    except OSError:
        return False


def _reference_ms() -> float:
    """Single-threaded pure-python workload, ~5 ms."""
    t = time.perf_counter()
    s = 0
    for i in range(150_000):
        s += i * i
    return time.perf_counter() - t


def _median_ref(reps=15) -> float:
    return statistics.median(_reference_ms() for _ in range(reps))


class TestVit(unittest.TestCase):
    def test_vit_s_shape_and_size(self):
        m = make_vit()
        n = sum(p.numel() for p in m.parameters())
        self.assertTrue(20e6 < n < 24e6, n)   # ViT-S ~ 21-22 M without the head
        self.assertEqual(len(m.blocks), 12)
        with torch.no_grad():
            self.assertEqual(tuple(m(torch.zeros(1, 3, 224, 224)).shape), (1, 384))


class TestStress(unittest.TestCase):
    @unittest.skipUnless(os.environ.get("LATMPC_SLOW") == "1", "slow; set LATMPC_SLOW=1")
    def test_cpu_stressor_raises_reference_latency(self):
        base = _median_ref()
        with tempfile.TemporaryDirectory() as d:
            with CpuStressor(d, workers=2 * (os.cpu_count() or 2), duty=1.0, seed=1) as cs:
                time.sleep(0.5)
                loaded = _median_ref()
                pids = cs.pids
            sums = cs.summaries
        self.assertGreater(loaded, 1.3 * base, (base, loaded))
        self.assertEqual(len(sums), len(pids))   # start() waits until all workers run
        for s in sums:
            self.assertGreater(s["n"], 0)
            self.assertIn(s["pid"], pids)

    @unittest.skipUnless(os.environ.get("LATMPC_SLOW") == "1", "slow; set LATMPC_SLOW=1")
    def test_vit_neighbour_runs_on_cpu_tiny_and_logs(self):
        with tempfile.TemporaryDirectory() as d:
            with GpuNeighbour(d, rate=50, seed=3, device="cpu", size="tiny") as g:
                time.sleep(2.0)
                pid = g.pids[0]
            (s,) = g.summaries
            self.assertFalse(_alive(pid))
            self.assertEqual(s["pid"], pid)
            self.assertGreater(s["n"], 10)
            self.assertLess(s["achieved_hz"], 55)   # paced to the target, not free-running
            self.assertGreater(s["achieved_hz"], 10)
            self.assertGreater(s["p95_latency_s"], 0)
            self.assertLessEqual(s["p50_latency_s"], s["p95_latency_s"])
            self.assertLess(s["start_time"], s["end_time"])
            lines = Path(s["csv"]).read_text().splitlines()
            self.assertEqual(lines[0], "t_s,latency_s")
            self.assertEqual(len(lines) - 1, s["n"])

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_vit_neighbour_cuda(self):  # pragma: no cover
        with tempfile.TemporaryDirectory() as d:
            with GpuNeighbour(d, rate=30, device="cuda") as g:
                time.sleep(3.0)
            self.assertGreater(g.summaries[0]["n"], 20)

    def test_context_manager_cleans_up(self):
        with tempfile.TemporaryDirectory() as d:
            with Stress(d, gpu=True, cpu_workers=2, duty=0.5, device="cpu", size="tiny", rate=20) as s:
                time.sleep(1.0)
                pids = s.pids
                self.assertEqual(len(pids), 3)
                self.assertTrue(all(_alive(p) for p in pids))
            self.assertFalse(any(_alive(p) for p in pids))

    @unittest.skipUnless(os.environ.get("LATMPC_SLOW") == "1", "slow; set LATMPC_SLOW=1")
    def test_cli_sigterm_leaves_no_orphans(self):
        with tempfile.TemporaryDirectory() as d:
            p = subprocess.Popen([sys.executable, "-m", "latmpc.runtime.stress", "--cpu-workers", "2",
                                  "--duration", "60", "--log-dir", d], cwd=ROOT,
                                 stdout=subprocess.PIPE, text=True)
            f = Path(d, "stress_pids.json")
            t0 = time.time()
            while not f.exists() and time.time() - t0 < 20:
                time.sleep(0.1)
            self.assertTrue(f.exists())
            workers = json.loads(f.read_text())["workers"]
            time.sleep(1.5)
            self.assertTrue(all(_alive(w) for w in workers))
            p.send_signal(signal.SIGTERM)
            out, _ = p.communicate(timeout=20)
            self.assertEqual(p.returncode, 0)
            self.assertFalse(any(_alive(w) for w in workers))
            self.assertEqual(len(json.loads(out)), 2)

    def test_arg_validation(self):
        with self.assertRaises(ValueError):
            CpuStressor("x", workers=0)
        with self.assertRaises(ValueError):
            GpuNeighbour("x", size="huge")


if __name__ == "__main__":
    unittest.main()
