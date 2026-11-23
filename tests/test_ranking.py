"""L-16b: clock ranking (Spearman, MMRV) and the L2 latency regression on synthetic rows."""

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from latmpc.analysis import ranking as rk
from latmpc.manifest import COLUMNS


def row(run_id, *, clock, S, seed, rmse, model="exact", device="d0", p50=0.01, p95=0.02,
        miss=0.1, j_per_s="", B=None, policy="fixed/shift"):
    r = {k: "" for k in COLUMNS}
    r.update(run_id=run_id, kind="episode", seed=str(seed), device=device, model=model,
             policy=policy, clock=clock, ref_id=f"gp{seed}", S=str(S), U="10",
             B=repr(float(B if B is not None else S * 10)), miss_rate=repr(float(miss)),
             rmse_pos=repr(float(rmse)), p50=repr(float(p50)), p95=repr(float(p95)),
             j_per_s=j_per_s)
    r["lambda"] = repr(float(p95) / 0.01)
    return r


def clock_rows(live, proxies, n_seeds=3, noise=0.0, extra=(), devices=None):
    """live: value per configuration (policy p<i>); proxies: {clock: values}. Seeds jitter
    symmetrically; S (a per-episode mean) differs by clock and seed, as in real rows.
    ``devices``: {clock: device label} (default d0)."""
    rows = []
    jit = np.linspace(-noise, noise, n_seeds)
    devices = devices or {}
    for k, (clk, vals) in enumerate((("LIVE", live), *proxies.items())):
        for i, v in enumerate(vals):
            for s in range(n_seeds):
                rows.append(row(f"{clk}-{i}-{s}", clock=clk, S=16 * (i + 1) - 0.37 * k - 0.11 * s,
                                seed=s, rmse=v + jit[s], policy=f"p{i}",
                                device=devices.get(clk, "d0")))
    return rows + list(extra)


class TestStats(unittest.TestCase):
    def test_rankdata_ties(self):
        np.testing.assert_allclose(rk.rankdata([3, 1, 3, 2]), [3.5, 1, 3.5, 2])

    def test_spearman_known(self):
        self.assertAlmostEqual(rk.spearman([1, 2, 3, 4], [10, 20, 30, 40]), 1.0)
        self.assertAlmostEqual(rk.spearman([1, 2, 3, 4], [4, 3, 2, 1]), -1.0)
        self.assertAlmostEqual(rk.spearman([1, 2, 3, 4], [1, 3, 2, 4]), 0.8)
        self.assertTrue(math.isnan(rk.spearman([1, 2], [5, 5])))

    def test_mmrv_known(self):
        self.assertEqual(rk.mmrv([1, 2, 3, 4], [5, 6, 7, 8]), 0.0)
        # swap of configs 2 and 3: each sees max violation |2 - 3| = 1 -> (1 + 1) / 4
        self.assertAlmostEqual(rk.mmrv([1, 2, 3, 4], [1, 3, 2, 4]), 0.5)
        # full reversal: each i's worst violation is its farthest neighbour
        self.assertAlmostEqual(rk.mmrv([1, 2, 3, 4], [4, 3, 2, 1]), (3 + 2 + 2 + 3) / 4)
        # a tie only in the proxy counts
        self.assertAlmostEqual(rk.mmrv([1, 3], [2, 2]), 2.0)


class TestCompareClocks(unittest.TestCase):
    LIVE = [0.5, 0.8, 1.1, 1.6, 2.0]

    def test_perfect_proxy(self):
        rows = clock_rows(self.LIVE, {"REPLAY": [v * 1.3 + 0.1 for v in self.LIVE]}, noise=0.05)
        rep = rk.analyse(rows)
        c = rep["clocks"]["REPLAY"]
        self.assertEqual(c["n_shared"], 5)
        self.assertAlmostEqual(c["spearman"], 1.0)
        self.assertEqual(c["mmrv"], 0.0)
        self.assertEqual(c["skipped"], [])

    def test_planted_swap_and_order(self):
        swapped = [0.5, 1.1, 0.8, 1.6, 2.0]          # configs 1 and 2 swapped
        rows = clock_rows(self.LIVE, {"CONSTANT": swapped, "QUANTILE": self.LIVE,
                                      "REPLAY": self.LIVE})
        rep = rk.analyse(rows)
        self.assertEqual(list(rep["clocks"]), ["CONSTANT", "QUANTILE", "REPLAY"])
        c = rep["clocks"]["CONSTANT"]
        self.assertAlmostEqual(c["mmrv"], 2 * 0.3 / 5)   # |0.8 - 1.1| for each of the pair
        self.assertAlmostEqual(c["spearman"], 1 - 6 * 2 / (5 * 24))
        self.assertAlmostEqual(rk.spearman_for(rep, "QUANTILE"), 1.0)
        self.assertIsNone(rk.spearman_for(rep, "NOPE"))

    def test_skipped_configs(self):
        extra = [row("x-live", clock="LIVE", S=999, seed=0, rmse=1.0, policy="live-only"),
                 row("x-rep", clock="REPLAY", S=16, seed=0, rmse=1.0, policy="rep-only")]
        rows = clock_rows(self.LIVE[:3], {"REPLAY": self.LIVE[:3]}, extra=extra)
        c = rk.analyse(rows)["clocks"]["REPLAY"]
        self.assertEqual(c["n_shared"], 3)
        reasons = sorted(s["reason"] for s in c["skipped"])
        self.assertEqual(reasons, ["only under LIVE", "only under REPLAY"])
        self.assertTrue(any("policy=live-only" in s["config"] for s in c["skipped"]))

    def test_device_map_matches_proxy_label(self):
        devs = {"LIVE": "cloud-x86", "REPLAY": "synthetic-injector"}
        rows = clock_rows(self.LIVE, {"REPLAY": self.LIVE}, devices=devs)
        rows += clock_rows([9.0, 8.0], {}, devices={"LIVE": "orin"})   # another LIVE device
        for r in rows[-6:]:
            r["run_id"] = "orin-" + r["run_id"]
        rep = rk.analyse(rows, device_map={"synthetic-injector": "cloud-x86"})
        c = rep["clocks"]["REPLAY"]
        self.assertEqual(rep["config_keys"], ["device", "model", "policy", "contention"])
        self.assertEqual(c["n_shared"], 5)                 # despite differing S and labels
        self.assertAlmostEqual(c["spearman"], 1.0)
        self.assertEqual(len(c["skipped"]), 2)             # the orin LIVE configs
        self.assertTrue(all("device=orin" in x["config"] for x in c["skipped"]))
        # mapped to the wrong LIVE device: nothing matches
        c = rk.analyse(rows, device_map={"synthetic-injector": "orin"})["clocks"]["REPLAY"]
        self.assertEqual(c["n_shared"], 2)
        # no map: device is not in the key, LIVE devices pool (warned) unless device= pins one
        rep = rk.analyse(rows)
        self.assertTrue(any("pooled across devices" in n for n in rep["notes"]))
        rep = rk.analyse(rows, device="cloud-x86")
        self.assertEqual(rep["notes"], [])
        self.assertEqual(rep["clocks"]["REPLAY"]["n_shared"], 5)
        self.assertAlmostEqual(rep["clocks"]["REPLAY"]["spearman"], 1.0)

    def test_no_live(self):
        rows = [row(f"r{s}", clock="REPLAY", S=16, seed=s, rmse=1.0) for s in range(3)]
        rep = rk.analyse(rows)
        self.assertIn("no LIVE rows", rep["notes"][0])
        self.assertEqual(rep["clocks"]["REPLAY"]["n_shared"], 0)
        self.assertIsNone(rep["clocks"]["REPLAY"]["spearman"])


class TestRegression(unittest.TestCase):
    def test_tail_beats_mean(self):
        rng = np.random.default_rng(0)
        rows = []
        for i in range(40):
            p50 = rng.uniform(0.005, 0.02)
            p95 = p50 * rng.uniform(1.0, 4.0)          # tail independent of the median
            miss = float(np.clip(rng.uniform(0, 0.6), 0, 1))
            rmse = math.exp(0.2 + 2.0 * miss + rng.normal(0, 0.05))   # error driven by misses
            rows.append(row(f"e{i}", clock="LIVE", S=16, seed=i, rmse=rmse, p50=p50, p95=p95,
                            miss=miss))
        g = rk.analyse(rows)["regression"]
        self.assertEqual(g["n"], 40)
        self.assertEqual(g["best"], "miss_rate")
        self.assertGreater(g["r2"]["miss_rate"], 0.9)
        self.assertLess(g["r2"]["log_mean_latency"], 0.3)
        self.assertEqual(g["mean_latency_column"], ["p50"])

    def test_missing_latency_counted(self):
        rows = [row(f"e{i}", clock="LIVE", S=16, seed=i, rmse=1.0 + i, miss=0.1 * i)
                for i in range(4)]
        rows[0]["p50"] = ""
        g = rk.analyse(rows)["regression"]
        self.assertEqual((g["n"], g["n_missing"]), (3, 1))


class TestCli(unittest.TestCase):
    def test_cli_writes_json_md(self):
        rows = clock_rows([0.5, 0.8, 1.1], {"REPLAY": [0.6, 0.9, 1.0]})
        with tempfile.TemporaryDirectory() as td:
            man = Path(td) / "manifest.csv"
            with open(man, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=COLUMNS, lineterminator="\n")
                w.writeheader()
                w.writerows(rows)
            before = man.read_bytes()
            self.assertEqual(rk.main(["--manifest", str(man), "--out", str(Path(td) / "o")]), 0)
            rep = json.loads((Path(td) / "o" / "ranking.json").read_text())
            self.assertAlmostEqual(rep["clocks"]["REPLAY"]["spearman"], 1.0)
            md = (Path(td) / "o" / "ranking.md").read_text()
            self.assertTrue(md.startswith("# Clock"))
            self.assertIn("Rows: 18 episode rows; run IDs: LIVE-0-0, LIVE-0-1", md)
            self.assertEqual(man.read_bytes(), before)


if __name__ == "__main__":
    unittest.main()
