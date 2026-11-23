"""L-16b: crossover B* with bootstrap CI on synthetic B sweeps with a planted crossover."""

import json
import math
import tempfile
import sys
import unittest
from pathlib import Path

import numpy as np

from latmpc.analysis import crossover as xo
sys.path.insert(0, str(Path(__file__).resolve().parent))  # sibling test helpers
from test_ranking import row

BSTAR = 1000.0
GRID = (64, 128, 256, 512, 1024, 2048, 4096, 8192)


def sweep(jepa_scale=None, n_seeds=8, noise=0.03, seed=0, jepa="jepa_p2", device="d0",
          seed_noise=0.0):
    """rmse_ref = 2 B^-0.2 ('pred'), rmse_jepa = c B^-0.5 with log(c/2) = 0.3 log BSTAR, so JEPA
    wins exactly above BSTAR; 'nominal' is a worse reference, 'exact' a better oracle."""
    rng = np.random.default_rng(seed)
    c = jepa_scale if jepa_scale is not None else 2.0 * BSTAR ** 0.3
    models = {"pred": lambda B: 2.0 * B ** -0.2, "nominal": lambda B: 3.0 * B ** -0.2,
              "exact": lambda B: 0.01, jepa: lambda B: c * B ** -0.5}
    z = rng.normal(0, seed_noise, n_seeds) if seed_noise else np.zeros(n_seeds)
    rows = []
    for m, f in models.items():
        for B in GRID:
            for s in range(n_seeds):   # z[s]: per-seed factor shared by every model and B
                y = f(B) * math.exp(z[s] + rng.normal(0, noise))
                rows.append(row(f"{m}-{B}-{s}-{device}", clock="LIVE", S=B // 8, seed=s, rmse=y,
                                model=m, device=device, B=B * (1 + 1e-5 * s)))   # measured B jitters below 3 sig figs
    return rows


class TestBstar(unittest.TestCase):
    def test_exact_interpolation(self):
        ref = {b: 1.0 for b in (100.0, 1000.0)}
        jep = {100.0: math.e ** 0.5, 1000.0: math.e ** -0.5}
        res = xo.bstar(jep, ref)
        self.assertEqual(res["status"], "crossover")
        self.assertAlmostEqual(res["bstar"], math.sqrt(100 * 1000))

    def test_statuses(self):
        ref = {1.0: 1.0, 2.0: 1.0}
        self.assertEqual(xo.bstar({1.0: 0.5, 2.0: 0.5}, ref)["status"], "no_crossover")
        self.assertEqual(xo.bstar({1.0: 0.5, 2.0: 1.5}, ref)["status"], "jepa_never_wins")
        self.assertEqual(xo.bstar({3.0: 0.5}, ref)["status"], "no_shared_B")
        # non-monotone: win, lose, win -> crossover after the last loss
        r = xo.bstar({1.0: 0.5, 2.0: 1.5, 4.0: 0.5}, {**ref, 4.0: 1.0})
        self.assertTrue(2.0 < r["bstar"] < 4.0)

    def test_b_level(self):
        self.assertEqual(xo.b_level(1024.3), 1020.0)
        self.assertEqual(xo.b_level(160.0), 160.0)


class TestAnalyse(unittest.TestCase):
    def test_planted_crossover_recovered(self):
        rep = xo.analyse(sweep(), n_boot=300, seed=1)
        self.assertEqual(rep["jepa"], "jepa_p2")
        self.assertEqual(rep["reference"], "pred")     # best non-JEPA, 'exact' excluded
        self.assertEqual(rep["curves"]["pred"]["n"], [8] * len(GRID))   # jittered B pooled
        self.assertEqual(rep["result"]["status"], "crossover")
        b = xo.bstar_value(rep)
        self.assertLess(abs(math.log(b / BSTAR)), math.log(1.15))
        lo, hi = xo.bstar_ci(rep)
        self.assertTrue(lo <= BSTAR <= hi, (lo, b, hi))
        self.assertTrue(512 <= lo and hi <= 2048)

    def test_bootstrap_deterministic(self):
        a = xo.analyse(sweep(), n_boot=100, seed=3)
        b = xo.analyse(sweep(), n_boot=100, seed=3)
        self.assertEqual(json.dumps(a, sort_keys=True), json.dumps(b, sort_keys=True))

    def test_jepa_always_wins(self):
        rep = xo.analyse(sweep(jepa_scale=0.5), n_boot=100)
        self.assertEqual(rep["result"]["status"], "no_crossover")
        self.assertIsNone(xo.bstar_value(rep))
        self.assertEqual(rep["ci"]["frac_no_crossover"], 1.0)
        self.assertTrue(rep["ci"]["lo_open"] and rep["ci"]["hi_open"] is False)

    def test_explicit_reference_and_missing_jepa(self):
        rep = xo.analyse(sweep(), reference="nominal", n_boot=50)
        self.assertEqual(rep["reference"], "nominal")
        self.assertLess(xo.bstar_value(rep), BSTAR)    # worse reference -> earlier crossover
        no_j = [r for r in sweep() if not r["model"].startswith("jepa")]
        rep = xo.analyse(no_j, n_boot=10)
        self.assertIsNone(rep["result"])
        self.assertIn("cannot pick the JEPA model", rep["notes"][0])

    def test_paired_bootstrap(self):
        rows = sweep(noise=0.01, seed_noise=0.4)
        p = xo.analyse(rows, n_boot=300, seed=2)
        u = xo.analyse(rows, n_boot=300, seed=2, paired=False)
        self.assertTrue(p["ci"]["paired"])
        self.assertFalse(u["ci"]["paired"])
        lo_p, hi_p = xo.bstar_ci(p)
        self.assertLess(abs(math.log(xo.bstar_value(p) / BSTAR)), math.log(1.15))
        wp = math.log(hi_p / lo_p)
        lo_u, hi_u = xo.bstar_ci(u)
        wu = math.log((hi_u or 1e9) / (lo_u or 1.0))
        self.assertLess(wp, 0.5 * wu, (lo_p, hi_p, lo_u, hi_u))

    def test_unequal_seed_sets_fall_back(self):
        rows = [r for r in sweep(n_seeds=4) if not (r["model"] == "pred"
                                                          and r["run_id"].startswith("pred-64-0"))]
        rep = xo.analyse(rows, n_boot=50)
        self.assertFalse(rep["ci"]["paired"])
        self.assertIn("unpaired", rep["ci"]["notes"][0])
        self.assertIsNotNone(xo.bstar_ci(rep))

    def test_single_seed_cell_no_ci(self):
        rows = [r for r in sweep(n_seeds=3) if not (r["model"] == "jepa_p2" and r["B"].startswith("512")
                                                   and r["seed"] != "0")]
        rep = xo.analyse(rows, n_boot=50)
        self.assertIsNotNone(xo.bstar_value(rep))
        self.assertIsNone(xo.bstar_ci(rep))
        self.assertIn("fewer than 2 episodes", rep["ci"]["unavailable"])
        self.assertIn("CI unavailable", xo.to_markdown(rep))

    def test_pooled_withheld(self):
        rows = sweep(n_seeds=3) + sweep(n_seeds=3, device="d1", seed=5)
        rep = xo.analyse(rows, n_boot=50)
        self.assertEqual(rep["pooled"], ["device"])
        self.assertEqual(rep["result"]["status"], "crossover")   # computed, but withheld
        self.assertIsNone(xo.bstar_value(rep))
        self.assertIsNone(xo.bstar_ci(rep))
        self.assertTrue(any("withheld" in n for n in rep["notes"]))
        rep = xo.analyse(rows, n_boot=50, allow_pool=True)
        self.assertIsNotNone(xo.bstar_value(rep))
        rep = xo.analyse(rows, n_boot=50, device="d1")
        self.assertEqual(rep["pooled"], [])
        self.assertIsNotNone(xo.bstar_value(rep))
        self.assertIsNotNone(xo.bstar_ci(rep))

    def test_cli(self):
        import csv
        from latmpc.manifest import COLUMNS
        with tempfile.TemporaryDirectory() as td:
            man = Path(td) / "m.csv"
            with open(man, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
                w.writeheader()
                w.writerows(sweep(n_seeds=3))
            rc = xo.main(["--manifest", str(man), "--out", str(Path(td) / "o"), "--n-boot", "50"])
            self.assertEqual(rc, 0)
            md = (Path(td) / "o" / "crossover.md").read_text()
            self.assertIn("crossover", md)
            self.assertIn("Rows: 96 episode rows; run IDs: pred-64-0-d0", md)


if __name__ == "__main__":
    unittest.main()
