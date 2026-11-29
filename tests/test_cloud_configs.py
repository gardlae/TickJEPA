"""L-41: the cloud x86 configs reproduce the --set chains of Q-018 and Q-019 (the x86 traces: test_repo_only.py).

Run (from the package root): python3 -m unittest tests.test_cloud_configs -v

The chains are copied verbatim from collaboration/QUEUE.md (Q-018, Q-019; done 2026-11-10) so the test
does not depend on where the build moves those rows. Configs load the way the episode CLI loads them
(``yaml.safe_load`` + :func:`latmpc.runtime.loop.apply_overrides`, as in ``run_from_config``).
"""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from latmpc.runtime.loop import apply_overrides  # noqa: E402

CLOUD = ROOT / "configs" / "cloud"

# Q-018 (QUEUE.md, verbatim chain shared by its 8 commands; the per-cell keys are mppi.S, policy.S, seed)
Q018_BASE = "configs/orin/live_exact.yaml"
Q018_SETS = ["device=cpu", "device_name=cloud-x86", "device_mode=omp1", "sim_cpus=null", "ctrl_cpus=null",
             "model_dt_sim=0.025", "T_s=5.0", "mppi.chunk=64"]
Q018_CELLS = [(S, s) for S in (16, 32, 64, 128) for s in (0, 1)]

# Q-019 (QUEUE.md): 4 (Lambda, m) points x 3 clocks; shared sets, then per-command sets
Q019_BASE = "configs/episode_smoke.yaml"
Q019_SETS = ["device_name=synthetic-injector", "T_s=5.0"]
Q019_POINTS = [(1, 0.5, 0.0), (2, 1.0, 0.05), (3, 2.0, 0.2), (4, 3.0, 0.4)]
MODES = ("REPLAY", "CONSTANT", "QUANTILE")


def load(path, sets=()):
    return apply_overrides(yaml.safe_load(Path(path).read_text()), list(sets))


def without_name(d):
    d = copy.deepcopy(d)
    d.pop("name", None)
    return d


class TestLiveExact(unittest.TestCase):
    def test_equals_q018_chain(self):
        for S, seed in Q018_CELLS:
            cell = [f"mppi.S={S}", f"policy.S={S}", f"seed={seed}"]
            want = load(ROOT / Q018_BASE, Q018_SETS + cell)
            got = load(CLOUD / "live_exact.yaml", cell)
            self.assertEqual(without_name(got), without_name(want), (S, seed))

    def test_labels(self):
        c = load(CLOUD / "live_exact.yaml")
        self.assertEqual((c["device_name"], c["device_mode"], c["device"]), ("cloud-x86", "omp1", "cpu"))
        self.assertEqual(c["clock"], {"mode": "LIVE"})
        self.assertIsNone(c["sim_cpus"])
        self.assertIsNone(c["ctrl_cpus"])
        self.assertNotIn("kernels", c)        # L-47: calibrated references unless a row says otherwise
        self.assertNotEqual(c["name"], "orin_live_exact")


class TestSynthClocks(unittest.TestCase):
    def test_equals_q019_chain(self):
        for k, lam, m in Q019_POINTS:
            for mode in MODES:
                cmd = [f"seed={k}", f"clock.mode={mode}", f"clock.synth.lam={lam}", f"clock.synth.m={m}",
                       f"clock.synth.seed={k}"]
                want = load(ROOT / Q019_BASE, Q019_SETS + cmd)
                got = load(CLOUD / "synth_clocks.yaml", cmd)
                self.assertEqual(without_name(got), without_name(want), (k, mode))

    def test_labels_and_synth(self):
        c = load(CLOUD / "synth_clocks.yaml")
        self.assertEqual(c["device_name"], "synthetic-injector")
        self.assertEqual(c["T_s"], 5.0)
        self.assertEqual(c["clock"]["synth"], {"n": 200, "lam": 2.0, "m": 0.2, "mean_run": 4.0, "seed": 1})

    def test_q019_quantile_charges_recorded_values(self):
        """The QUANTILE rows charged the p95 of the 200-call synthetic trace (manifest p50 = p95 = p99)."""
        import numpy as np
        from latmpc.runtime import inject
        recorded = {1: 0.004662319572549456, 2: 0.019578582848633775, 3: 0.01988266115740317,
                    4: 0.030091133807699413}   # runs 20261110-173900-3529fd80, -173859-349eabe4, -173900-58778a66, -173900-34e5bdf6
        for k, lam, m in Q019_POINTS:
            c = load(CLOUD / "synth_clocks.yaml", [f"clock.synth.lam={lam}", f"clock.synth.m={m}",
                                                   f"clock.synth.seed={k}"])
            tr = inject.from_envelope(**c["clock"]["synth"])
            self.assertEqual(float(np.quantile(tr.latency_s, 0.95)), recorded[k], k)


if __name__ == "__main__":
    unittest.main()
