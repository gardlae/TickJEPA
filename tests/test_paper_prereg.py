"""Draft-2 paper entries scored by the frozen PREREG code (latmpc.analysis.paper_prereg).

On the tracked manifest the generators must reproduce the committed scores: the G3 pilot
(results/g3.json, L-26) and the sealed Pi prediction (results/prereg/a3_pi5_score.json, A3). Synthetic rows
check the plant real-time table (D-064) and the text helpers. The L-29 fixture has no pre-registered rows, so
test_paper_generators leaves these entries TBD there.
"""

import json
import math
import tempfile
import unittest
from pathlib import Path

from latmpc.analysis import paper_prereg as PP
from latmpc.analysis import prereg as P

EXP = Path(__file__).resolve().parents[1]
MANIFEST = EXP / "manifest.csv"
G3 = EXP / "results" / "g3.json"
A3 = EXP / "results" / "prereg" / "a3_pi5_score.json"


@unittest.skipUnless(MANIFEST.is_file() and G3.is_file() and A3.is_file(), "tracked manifest and scores")
class TestOnTrackedManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = P.read_manifest(MANIFEST)
        cls.ep = [r for r in cls.rows if r.get("kind") == "episode"]
        cls.g3 = json.loads(G3.read_text())
        cls.a3 = json.loads(A3.read_text())

    def test_pilot_matches_committed_g3(self):
        dv = self.g3["results"]["L1"]["device_variance"]
        v, ids = PP.pilot_l1_partial_r2(self.ep, "x")
        self.assertEqual(v, f"{dv['partial_r2_device']:.3f}")
        self.assertEqual(ids, sorted(self.g3["results"]["L1"]["run_ids"]))
        v, _ = PP.pilot_l2_rho_constant(self.ep, "x")
        self.assertEqual(v, f"{self.g3['results']['L2']['rho_bar']['CONSTANT']['mean']:.2f}")

    def test_sealed_matches_committed_score(self):
        v, ids = PP.a3_verdict(self.rows, "x")
        self.assertEqual(v, self.a3["verdict"])
        sealed = json.loads((EXP / "results" / "prereg" / "a3_pi5_sealed.json").read_text())
        self.assertEqual(ids, sorted(set(self.a3["run_ids"]) | set(sealed["train_run_ids"])))
        v, _ = PP.a3_better_pct(self.rows, "x")
        self.assertEqual(v, f"{100 * (1 - math.exp(self.a3['test']['bias'])):.0f}\\,\\%")

    def test_draft2_entries_match_committed_scores(self):
        esc = json.loads((EXP / "results" / "g3_escalation.json").read_text())
        for fn, rep in ((PP.pilot_l1_surv_r2, self.g3), (PP.esc_l1_surv_r2, esc)):
            v, ids = fn(self.ep, "x")
            sf = rep["results"]["L1"]["description"]["survivor_fit"]
            self.assertEqual(v, f"{sf['r2']:.3f} ($n={sf['n']}$)")
            self.assertEqual(ids, sorted(rep["results"]["L1"]["run_ids"]))
        g = esc["results"]["L1"]["lodo_board"]["results"]["orin"]
        v, _ = PP.esc_l1_orin_bias(self.ep, "x")
        self.assertEqual(v, PP._m(f"{g['bias']:+.2f} [{g['ci'][0]:+.2f}, {g['ci'][1]:+.2f}]"))
        sh = esc["results"]["L1"]["description"]["share_at_cap"]["by_unit"]
        lo, hi = min(u["share"] for u in sh.values()), max(u["share"] for u in sh.values())
        self.assertEqual(PP.esc_cap_share_range(self.ep, "x")[0], f"{100 * lo:.0f}--{100 * hi:.0f}\\,\\%")

    def test_diagnosis_is_checked_against_the_scorer(self):
        v, ids = PP.diag_a3_orin_cpu_crashes(self.rows, "x")
        self.assertRegex(v, r"^\d+ of \d+$")
        self.assertTrue(ids)
        v, _ = PP.diag_esc_orin_above_cap(self.ep, "x")
        self.assertRegex(v, r"^\d+ of \d+$")
        PP._CACHE.clear()
        d = json.loads(PP.DIAGNOSIS.read_text())
        d["validation"]["a3_bias_mine"] = 0.0
        with tempfile.TemporaryDirectory() as t:
            bad = Path(t) / "diagnosis.json"
            bad.write_text(json.dumps(d))
            old, PP.DIAGNOSIS = PP.DIAGNOSIS, bad
            try:
                with self.assertRaises(ValueError):
                    PP.diag_a3_slope_with(self.rows, "x")
            finally:
                PP.DIAGNOSIS = old
                PP._CACHE.clear()

    def test_a6_seal_names_one_commit(self):
        v, ids = PP.a6_seal(self.rows, "x")
        self.assertRegex(v, r"^\\texttt\{[0-9a-f]{8}\}, \d+ training runs$")
        self.assertTrue(ids)

    def test_tables_write_and_return_ids(self):
        with tempfile.TemporaryDirectory() as d:
            for fn, rows in ((PP.pilot_scorecard_table, self.ep), (PP.pilot_lodo_table, self.ep),
                             (PP.a3_cells_table, self.rows), (PP.sweep_coverage_table, self.ep)):
                out = Path(d) / f"{fn.__name__}.tex"
                ids = fn(rows, "x", out)
                self.assertTrue(ids, fn.__name__)
                self.assertIn("\\end{tabular}", out.read_text())


def _live(rid, device, t0, t1, extra=""):
    return {"run_id": rid, "kind": "episode", "clock": "LIVE", "device": device, "device_mode": "m",
            "notes": f"prereg=v1; sweep_T_s=10; loop_unix0={t0}; loop_unix1={t1}{extra}"}


class TestSynthetic(unittest.TestCase):
    def test_plant_ratio_and_blow_up_rows_left_out(self):
        rows = [_live("a", "orin-nano", 0, 20), _live("b", "orin-nano", 0, 22),
                _live("c", "orin-nano", 0, 5, "; planner_nonfinite_tick=40"),
                _live("d", "pi5", 0, 10), _live("e", "orin-nano", 0, 10, "; plant_impl=numpy")]
        v, ids = PP.plant_rt_orin_v1(rows, "x")
        self.assertEqual((v, ids), ("2.10", ["a", "b"]))
        self.assertEqual(PP.plant_rt_other_v1(rows, "x"), ("1.00", ["d"]))
        self.assertEqual(PP.plant_rt_orin_a4(rows, "x"), ("1.00", ["e"]))
        with tempfile.TemporaryDirectory() as d:
            ids = PP.plant_realtime_table(rows, "x", Path(d) / "t.tex")
        self.assertEqual(ids, ["a", "b", "d", "e"])

    def test_no_stage_rows_raise(self):
        with self.assertRaises(ValueError):
            PP.pilot_l1_partial_r2([], "x")
        with tempfile.TemporaryDirectory() as d, self.assertRaises(ValueError):
            PP.pilot_scorecard_table([], "x", Path(d) / "t.tex")

    def test_text_helpers(self):
        self.assertEqual(PP._tx("anytime <= fixed256"), "anytime $\\le$ fixed256")
        self.assertEqual(PP._tx("jepa_never_wins"), "no JEPA win at the largest shared $B$")
        self.assertEqual(PP._m("-0.29"), "$-$0.29")


if __name__ == "__main__":
    unittest.main()
