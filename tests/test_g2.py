"""L-25: the G2 evaluator on synthetic manifest rows (fast, no torch)."""

import tempfile
import unittest
from pathlib import Path

from latmpc.analysis import g2
from latmpc.analysis import timing_card as tc


def live(seed, *, device="orin-nano", mode="MAXN_SUPER", model="exact", S=128, miss=0.02, rmse=0.3,
         notes="protocol=devpoint-v0; stale_frac=0.000", run=None, trace=""):
    return {"run_id": run or f"20261114T0000{seed:02d}-{device}-{model}-{S}", "kind": "episode", "clock": "LIVE",
            "device": device, "device_mode": mode, "model": model, "S": str(S), "U": "10", "seed": str(seed),
            "miss_rate": str(miss), "lambda": "0.8", "rmse_pos": str(rmse), "rmse_att": "2.0",
            "p95": "0.008", "notes": notes, "trace_path": trace}


def timing(device, i, *, what="plan", p50=0.004, p99=0.008, trace=None):
    return {"run_id": f"20261114T1{i:05d}-{device}-{what}", "kind": "timing", "clock": "", "device": device,
            "device_mode": "m", "model": "jepa_p2", "S": "128", "U": "10", "seed": "0", "p50": str(p50),
            "p95": str(p99 * 0.9), "p99": str(p99), "policy": "",
            "notes": f"backend=torch; precision=fp32; what={what}",
            "trace_path": trace if trace is not None else f"traces/{device}/t{i}.csv"}


class G2Case(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.base = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def touch(self, rel, text="x\n"):
        p = self.base / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text)
        return rel

    def units3(self):
        return [timing(d, i, trace=self.touch(f"traces/{d}/t{i}.csv")) for i, d in
                enumerate(("orin-nano", "pi5", "cloud-x86"))]

    def test_pass(self):
        rows = [live(s) for s in range(3)] + self.units3()
        res = g2.evaluate(rows, self.base)
        self.assertTrue(res["A"]["pass"])
        self.assertTrue(res["B"]["pass"])
        self.assertTrue(res["pass"])
        self.assertIn("G2 = PASS", g2.verdict_line(res))

    def test_fail_on_miss_rate(self):
        rows = [live(s, miss=0.2) for s in range(3)] + self.units3()
        res = g2.evaluate(rows, self.base)
        self.assertFalse(res["A"]["pass"])
        self.assertFalse(res["pass"])
        self.assertIn(g2.FAIL_TEXT, g2.verdict_line(res))
        self.assertTrue(any("miss rate" in f for f in res["A"]["cells"][0]["fails"]))

    def test_fail_on_rmse(self):
        res = g2.evaluate([live(s, rmse=1.5) for s in range(3)] + self.units3(), self.base)
        self.assertFalse(res["A"]["pass"])

    def test_fail_on_crash_nan(self):
        rows = [live(0), live(1), live(2, rmse="nan")] + self.units3()
        res = g2.evaluate(rows, self.base)
        self.assertFalse(res["A"]["pass"])
        self.assertEqual(res["A"]["cells"][0]["n_crash"], 1)

    def test_fail_on_crash_in_log(self):
        log = self.touch("traces/orin-nano/live/s2.csv", "tick,pos_err\n0,0.1\n1,6.0\n")
        ok = self.touch("traces/orin-nano/live/s0.csv", "tick,pos_err\n0,0.1\n1,0.2\n")
        rows = [live(0, trace=ok), live(1), live(2, trace=log)] + self.units3()
        c = g2.evaluate(rows, self.base)["A"]["cells"][0]
        self.assertEqual(c["n_crash"], 1)
        self.assertEqual(c["n_log"], 2)
        self.assertFalse(c["tracks"])

    def test_fail_on_two_seeds(self):
        res = g2.evaluate([live(s) for s in range(2)] + self.units3(), self.base)
        self.assertFalse(res["A"]["pass"])
        self.assertIn("2 seeds < 3", res["A"]["cells"][0]["fails"][0])

    def test_fail_on_mixed_conditions(self):
        rows = [live(0), live(1), live(2, notes="protocol=devpoint-v0; ref_kernels=calibrated")] + self.units3()
        self.assertFalse(g2.evaluate(rows, self.base)["A"]["pass"])

    def test_cpu_label_and_other_protocol_are_own_cells(self):
        rows = [live(s, device="orin-nano-cpu") for s in range(3)] + [live(s, notes="") for s in range(3)]
        cells = g2.evaluate(rows, self.base)["A"]["cells"]
        self.assertEqual(len(cells), 2)
        self.assertTrue(all(c["tracks"] for c in cells))

    def test_unit_counting(self):
        rows = [timing("orin-nano", 0, trace=self.touch("a.csv")), timing("orin-nano-cpu", 1, trace=self.touch("b.csv")),
                timing("pi5", 2, trace=self.touch("c.csv")), timing("replay-of-pi5", 3, trace=self.touch("d.csv")),
                timing("synthetic-injector", 4, trace=self.touch("e.csv")), timing("cloud-x86", 5, trace="missing.csv")]
        b = g2.part_b(rows, self.base)
        self.assertEqual(sorted(b["units"]), ["orin-nano", "pi5"])
        self.assertEqual(sorted(b["units"]["orin-nano"]["labels"]), ["orin-nano", "orin-nano-cpu"])
        self.assertEqual(b["without_trace"], {"cloud-x86": 1})
        self.assertFalse(b["pass"])

    def test_part_b_fail_with_two_units(self):
        rows = [live(s) for s in range(3)] + self.units3()[:2]
        res = g2.evaluate(rows, self.base)
        self.assertTrue(res["A"]["pass"])
        self.assertFalse(res["B"]["pass"])
        self.assertFalse(res["pass"])

    def test_ref_kernels_split(self):
        rows = [live(s) for s in range(3)] + self.units3()
        self.assertIsNone(g2.evaluate(rows, self.base)["A_ref_kernels"])
        rows += [live(s, S=256, notes="ref_kernels=calibrated", miss=0.5) for s in range(3)]
        res = g2.evaluate(rows, self.base)
        self.assertTrue(res["pass"])
        self.assertFalse(res["A_ref_kernels"]["pass"])

    def test_render_rule_before_numbers(self):
        rows = [live(s) for s in range(3)] + self.units3()
        md = g2.render(g2.evaluate(rows, self.base), commit="abc1234")
        self.assertLess(md.index("Rule (fixed in code"), md.index("## Verdict"))
        self.assertLess(md.index("## Verdict"), md.index("## Part A"))
        self.assertIn(rows[0]["run_id"], md)
        self.assertIn("Exploratory", md)
        self.assertIn("abc1234", md)


class SensitivityCase(G2Case):
    def test_no_miss_reading(self):
        rows = ([live(s, miss=1.0, rmse=0.5) for s in range(3)]
                + [live(s, S=256, miss=1.0, rmse=1.5) for s in range(3)]
                + [live(0, S=512, miss=1.0), live(1, S=512, miss=1.0), live(2, S=512, miss=1.0, rmse="nan")]
                + self.units3())
        res = g2.evaluate(rows, self.base)
        self.assertFalse(res["pass"])
        self.assertEqual([c["S"] for c in res["A"]["no_miss"]], [128])
        md = g2.render(res)
        self.assertIn("G2 would be **PASS**", md)
        self.assertIn("rests on the miss-rate criterion", md)


class DeltaCase(unittest.TestCase):
    def test_plan_rollout_deltas(self):
        rows = [timing("orin-nano", 0, what="plan", p50=0.005, p99=0.009),
                timing("orin-nano", 1, what="rollout", p50=0.003, p99=0.004),
                timing("pi5", 2, what="plan")]
        d = tc.plan_rollout_deltas(tc.build_table(rows))
        self.assertEqual(len(d), 1)
        self.assertAlmostEqual(d[0]["d50_ms"], 2.0)
        self.assertAlmostEqual(d[0]["d99_ms"], 5.0)
        s = tc.delta_summary(d)
        self.assertEqual(s["n"], 1)
        self.assertAlmostEqual(s["d99_median"], 5.0)
        self.assertIsNone(tc.delta_summary([])["d50_median"])


if __name__ == "__main__":
    unittest.main()
