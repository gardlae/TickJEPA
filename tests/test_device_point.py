"""P-04: latmpc.analysis.device_point on hand-made rows (no GPU, no matplotlib output checked)."""

import csv
import tempfile
import unittest
from pathlib import Path

from latmpc.analysis import device_point as dp


def ep(run_id, model, S, seed, *, policy="fixed/shift", cont="", mode="m", notes="", miss=0.5, rmse=0.1):
    return {"run_id": run_id, "kind": "episode", "device": "gpu", "device_mode": mode, "model": model,
            "policy": policy, "clock": "LIVE", "contention": cont, "S": str(S), "seed": str(seed),
            "miss_rate": str(miss), "lambda": "1.0", "rmse_pos": str(rmse), "rmse_att": "2.0", "p95": "0.01",
            "notes": notes}


class TestDevicePoint(unittest.TestCase):
    def test_variant(self):
        self.assertEqual(dp.variant(ep("a", "jepa_p2", 256, 0, notes="x; graphs_used=1; y=2")), "jepa_p2+graphs")
        self.assertEqual(dp.variant(ep("a", "jepa_p2", 256, 0, notes="graphs_used=0")), "jepa_p2")
        self.assertEqual(dp.variant(ep("a", "jepa_p2", 256, 0, mode="stock+cudagraphs")), "jepa_p2+graphs")
        self.assertEqual(dp.variant(ep("a", "exact", 256, 0)), "exact")

    def test_energy_between(self):
        pts = [(0.0, 0.0, 90_000.0), (1.0, 100_000.0, 100_000.0), (2.0, 200_000.0, 110_000.0)]       # 100 W
        self.assertAlmostEqual(dp.energy_between(pts, 0.5, 1.5), 100.0)
        self.assertIsNone(dp.energy_between(pts, -1.0, 1.0))
        self.assertIsNone(dp.energy_between([(0.0, 0.0), (5.0, 1.0)], 1.0, 2.0))   # gap > 1 s

    def test_live_table_groups_and_energy(self):
        rows = [ep("r1", "exact", 256, 0, notes="loop_unix0=0.5; loop_unix1=1.5", miss=0.2),
                ep("r2", "exact", 256, 1, notes="loop_unix0=0.5; loop_unix1=1.5", miss=0.4),
                ep("r3", "exact", 128.0, 0, policy="anytime/shift"),
                ep("r4", "exact", 256, 0, cont="gpu-vit30"),
                dict(ep("r5", "exact", 256, 0), clock="REPLAY"),            # not LIVE: ignored
                dict(ep("r6", "exact", 256, 0), device="other")]            # other device: ignored
        pts = [(0.0, 0.0, 90_000.0), (1.0, 100_000.0, 100_000.0), (2.0, 200_000.0, 110_000.0)]
        fails = {("exact", "fixed", "none", 256, "1"): 1}
        t = dp.live_table(rows, "gpu", pts, fails)
        keys = [(r["model"], r["policy"], r["contention"], r["S"]) for r in t]
        self.assertTrue(all(r["session"] == "1" for r in t))
        self.assertEqual(keys, [("exact", "anytime", "none", "anytime"), ("exact", "fixed", "none", 256),
                                ("exact", "fixed", "gpu-vit30", 256)])
        g = t[1]
        self.assertEqual((g["n"], g["failed"]), (2, 1))
        self.assertAlmostEqual(g["miss_mean"], 0.3)
        self.assertAlmostEqual(g["gpu_w_mean"], 100.0)

    def test_live_rows_are_split_by_reference_and_slow_ones_flagged(self):
        rows = [ep("r1", "exact", 256, 0, rmse=0.1),                                      # pre-L-47: no note
                ep("r2", "exact", 256, 1, rmse=0.3, notes="ref_kernels=calibrated"),
                ep("r3", "exact", 256, 2, rmse=0.5, notes="ref_kernels=calibrated")]
        t = dp.live_table(rows, "gpu")
        self.assertEqual([(r["ref"], r["n"]) for r in t], [("calibrated", 2), ("default", 1)])
        self.assertAlmostEqual(t[0]["rmse_pos_mean"], 0.4)                             # never pooled with r1
        self.assertIn("Slow references (L-47)", dp.summary_md("gpu", [], None, t))
        self.assertNotIn("Slow references", dp.summary_md("gpu", [], None, t[:1]))

    def test_load_failures_and_timing(self):
        with tempfile.TemporaryDirectory() as d:
            with open(Path(d) / "episodes_index.csv", "w", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["t_start_unix", "t_end_unix", "model", "policy", "S", "seed", "ref_seed",
                            "contention", "log_dir", "status", "load1"])
                w.writerow([0, 1, "jepa_p2_graphs", "fixed", "256", 0, 0, "none", "x", "fail", "0.1"])
                w.writerow([0, 1, "exact", "anytime", "anytime", 0, 0, "none", "x", "ok", "0.1"])
            f = dp.load_failures(d)
        self.assertEqual(dict(f), {("jepa_p2+graphs", "fixed", "none", 256, "1"): 1})
        self.assertEqual(dp.index_variant("jepa_p2_graphs@s2"), "jepa_p2+graphs ckpt-s2")
        self.assertEqual(dp.index_variant("pred_phys"), "pred_phys")
        r = ep("x", "jepa_p2", 256, 0, notes="config=a.yaml; ckpt=weights/ckpt/g1gpu-jepa_p2-s2.pt rmse_att in deg; "
                                              "graphs_used=0")
        self.assertEqual(dp.variant(r), "jepa_p2 ckpt-s2")
        self.assertEqual(dp.session(dict(r, trace_path="results/episodes/rtx5080/session2/x/a.csv")), "2")
        r = ep("y", "jepa_p2", 64, 0, notes="config=live_exact.yaml; protocol=devpoint-v0; model_dt_sim=0.025; "
                                            "ckpt=weights/ckpt/g1long-jepa_p2-s0.pt rmse_att in deg")
        self.assertEqual(dp.variant(r), "jepa_p2 g1long [devpoint-v0]")
        r = dict(r, notes="config=live_exact.yaml; protocol=devpoint-v0; ckpt=g1long-jepa_p2-s0; rmse_att in deg")
        self.assertEqual(dp.variant(r), "jepa_p2 g1long [devpoint-v0]")
        trow = {"run_id": "t1", "kind": "timing", "device": "gpu", "device_mode": "m", "model": "jepa", "policy":
                "fixed-plan", "S": "256", "U": "10", "p50": "0.001", "p95": "0.002", "p99": "0.003",
                "j_per_s": "100", "wall_s": "1.0",
                "notes": "backend=torch-cuda; what=plan; precision=fp32; j_per_call=0.1; cuda_graphs=1; graphs_used=1"}
        idle = dict(trow, run_id="t0", policy="idle", j_per_s="20")
        t, i = dp.timing_table([idle, trow, dict(trow, run_id="t2", notes=trow["notes"].replace("graphs_used=1",
                                                                                              "graphs_used=0"))], "gpu")
        self.assertEqual(i["w"], 20.0)
        self.assertEqual(sorted(c["graphs"] for c in t), [0, 1])       # graphs and fallback kept apart
        md = dp.summary_md("gpu", t, i, [])
        self.assertNotIn("| 0.1 |", md)                                # 1 s window: J/call not reported


if __name__ == "__main__":
    unittest.main()
