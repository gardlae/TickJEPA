"""Draft-4 paper entries (2026-11-27): the Pi 5 R10b numbers and the table of every committed replay prediction.

On the tracked manifest the r10_* generators must reproduce the committed comparison
(results/exploratory/replay_vs_live_r10/replay_vs_live.json) and the table must render one row per prediction.
"""

import json
import re
import tempfile
import unittest
from pathlib import Path

from latmpc.analysis import paper_prereg as PP
from latmpc.analysis import prereg as P

from tests._release import needs, needs_run_log  # noqa: E402

EXP = Path(__file__).resolve().parents[1]
MANIFEST = EXP / "manifest.csv"
R10 = EXP / "results" / "exploratory" / "replay_vs_live_r10" / "replay_vs_live.json"
SOURCES = [EXP / "results" / "exploratory" / d / "replay_vs_live.json"
           for d in ("replay_vs_live", "replay_vs_live_r1", "replay_vs_live_r2", "replay_vs_live_r3")]
TABLE_ROWS = 9   # 5080; Orin cliff (first flight); R2 eager + graphs control; straddle (first night); R1 + idle control; R3; Pi 5 R10b


def _by_s(cells, part):
    return ", ".join(f"{c[part]['crashed']} of {c[part]['n']}" for c in sorted(cells, key=lambda c: c["S"]))


@unittest.skipUnless(MANIFEST.is_file() and R10.is_file(), "tracked manifest and the R10 comparison")
class TestR10OnTrackedManifest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = P.read_manifest(MANIFEST)
        cls.s = json.loads(R10.read_text())
        cls.cells = [c for c in cls.s["cells"] if c["unit"] == "pi5" and "REPLAY" in c]

    def test_four_cells_in_order(self):
        self.assertEqual(sorted(c["S"] for c in self.cells), [640, 768, 896, 1024])

    def test_counts_match_the_committed_json(self):
        for fn, part in ((PP.r10_live_by_s, "live"), (PP.r10_pred_by_s, "REPLAY"), (PP.r10_const_by_s, "CONSTANT")):
            v, ids = fn(self.rows, "x")
            self.assertEqual(v, _by_s(self.cells, part), fn.__name__)
            self.assertRegex(v, r"^\d+ of \d+(, \d+ of \d+){3}$")
            self.assertTrue(ids)

    def test_committed_values(self):
        self.assertEqual(PP.r10_live_by_s(self.rows, "x")[0], "0 of 6, 6 of 6, 6 of 6, 6 of 6")
        self.assertEqual(PP.r10_pred_by_s(self.rows, "x")[0], "4 of 6, 6 of 6, 6 of 6, 6 of 6")
        self.assertEqual(PP.r10_const_by_s(self.rows, "x")[0], "4 of 6, 6 of 6, 6 of 6, 6 of 6")
        self.assertEqual(PP.r10_cells_fisher(self.rows, "x")[0], "0")
        self.assertEqual(PP.r10_lambda_range(self.rows, "x")[0], "5.34--7.70")
        self.assertEqual(PP.r10_n_pairs(self.rows, "x")[0], "24")

    def test_fisher_and_pairs_from_json(self):
        n_sig = sum(1 for c in self.cells if (c["REPLAY"]["fisher_p"] or 1.0) < 0.05)
        self.assertEqual(PP.r10_cells_fisher(self.rows, "x")[0], str(n_sig))
        self.assertEqual(PP.r10_n_pairs(self.rows, "x")[0], str(sum(c["live"]["n"] for c in self.cells)))
        self.assertEqual(int(PP.r10_n_pairs(self.rows, "x")[0]), self.s["brier_by_track"]["esc2"]["n_live_rows"])

    def test_lambda_range_is_min_to_max_two_decimals(self):
        v, _ = PP.r10_lambda_range(self.rows, "x")
        self.assertRegex(v, r"^\d+\.\d\d--\d+\.\d\d$")   # LaTeX en dash, no other digits
        lo, hi = (float(x) for x in v.split("--"))
        lams = [c["live"]["lambda_med"] for c in self.cells]
        self.assertAlmostEqual(lo, min(lams), places=2)
        self.assertAlmostEqual(hi, max(lams), places=2)

    def test_run_ids_are_manifest_rows(self):
        v, ids = PP.r10_live_by_s(self.rows, "x")
        have = {r.get("run_id") for r in self.rows}
        self.assertTrue(set(ids) <= have)
        self.assertEqual(ids, sorted({i for c in self.cells for p in ("live", "REPLAY") for i in c[p]["run_ids"]}))

    def test_rows_missing_raise(self):
        with self.assertRaises(ValueError):
            PP.r10_live_by_s([], "x")
        with self.assertRaises(ValueError):
            PP.r10_live_by_s(self.rows[:5], "x")


@unittest.skipUnless(MANIFEST.is_file() and R10.is_file() and all(f.is_file() for f in SOURCES),
                     "tracked manifest and every replay_vs_live comparison")
class TestReplayPredictionsTable(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = P.read_manifest(MANIFEST)
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "tab_replay_predictions.tex"
            cls.ids = PP.replay_predictions_table(cls.rows, "x", out)
            cls.tex = out.read_text()

    def _data_rows(self):
        body = self.tex.split("\\midrule", 1)[1].split("\\bottomrule", 1)[0]
        return [l for l in body.strip().split("\n") if l.strip()]

    def test_row_count_and_columns(self):
        rows = self._data_rows()
        self.assertEqual(len(rows), TABLE_ROWS)
        for l in rows:
            self.assertEqual(l.count("&"), 8, l)
            self.assertTrue(l.rstrip().endswith("\\\\"), l)

    def test_valid_latex(self):
        self.assertEqual(self.tex.count("{"), self.tex.count("}"))
        self.assertNotIn("TBD", self.tex)
        self.assertIn("\\begin{tabular}", self.tex)
        self.assertIn("\\end{tabular}", self.tex)
        self.assertIn("\\toprule", self.tex)
        body = self.tex.split("\n", 1)[1]                 # after the "% GENERATED by <module>" comment line
        self.assertNotRegex(body, r"[^\\]_")             # every underscore escaped (device modes)

    def test_counts_are_fractions(self):
        for l in self._data_rows():
            cols = [c.strip() for c in l.rstrip("\\ ").split("&")]
            self.assertRegex(cols[5], r"^\d+/\d+$", l)    # predicted
            self.assertRegex(cols[6], r"^\d+/\d+$", l)    # flown
            self.assertRegex(cols[7], r"^\d$", l)         # cells at p < 0.05
            self.assertIn(cols[8], ("fixed", "scaling"), l)
            self.assertIn(cols[2], ("below", "on", "past", "on, past"), l)
            self.assertIn(cols[3], ("bench", "in-loop"), l)

    def test_pi5_row_matches_r10(self):
        pi = [l for l in self._data_rows() if l.startswith("Pi 5")]
        self.assertEqual(len(pi), 1)
        s = json.loads(R10.read_text())
        cs = [c for c in s["cells"] if c["unit"] == "pi5" and "REPLAY" in c]
        pred = f"{sum(c['REPLAY']['crashed'] for c in cs)}/{sum(c['REPLAY']['n'] for c in cs)}"
        live = f"{sum(c['live']['crashed'] for c in cs)}/{sum(c['live']['n'] for c in cs)}"
        self.assertIn(f"& {pred} & {live} &", pi[0])

    def test_run_ids_union_of_sources(self):
        have = {r.get("run_id") for r in self.rows}
        self.assertTrue(self.ids)
        self.assertTrue(set(self.ids) <= have)
        self.assertEqual(self.ids, sorted(set(self.ids)))
        r10 = json.loads(R10.read_text())
        r10_ids = {i for c in r10["cells"] for p in ("live", "REPLAY") for i in c[p]["run_ids"]}
        self.assertTrue(r10_ids <= set(self.ids))


@unittest.skipUnless(MANIFEST.is_file() and SOURCES[0].is_file(), "tracked manifest and the card replay comparison")
class TestPerFlightSelection(unittest.TestCase):
    """Draft 4 fix: the cliff, straddle and 5080 ids render one committed prediction and its paired flight, not the
    rows the regenerated comparison pools over later nights (R1 re-flew the straddle cells, R2 the eager cells)."""

    @classmethod
    def setUpClass(cls):
        cls.rows = P.read_manifest(MANIFEST)

    def _v(self, name):
        v, ids = getattr(PP, name)(self.rows, name)
        self.assertTrue(ids)
        self.assertTrue(set(ids) <= {r.get("run_id") for r in self.rows})
        return v

    def test_5080_prediction_rows_are_the_cells_replay_part(self):
        self.assertEqual(self._v("replay_5080_s64"), "6 of 12")
        self.assertEqual(self._v("replay_5080_large_s"), "0 of 36")
        self.assertEqual(self._v("replay_5080_live_s64"), "5 of 12")
        self.assertEqual(self._v("replay_5080_live_large_s"), "0 of 36")

    def test_cliff_is_the_first_flights_eager_cells(self):
        self.assertEqual(self._v("replay_orin_cliff_live"), "24 of 24")
        self.assertEqual(self._v("replay_orin_cliff_pred"), "24 of 24")
        self.assertEqual(self._v("replay_orin_cliff_lambda"), "6.7")
        self.assertEqual(self._v("replay_orin_cliff_control_live"), "0 of 12")
        self.assertEqual(self._v("replay_orin_cliff_control_pred"), "0 of 12")
        # the same control rows as R2's ids
        self.assertEqual(PP.replay_orin_cliff_control_live(self.rows, "x")[0], PP.r2_control_live(self.rows, "x")[0])

    def test_straddle_is_the_first_night(self):
        self.assertEqual(self._v("replay_orin_straddle_live_768"), "0 of 6")
        self.assertEqual(self._v("replay_orin_straddle_pred_768"), "0 of 6")
        self.assertEqual(self._v("replay_orin_straddle_live_1024"), "6 of 6")
        self.assertEqual(self._v("replay_orin_straddle_pred_1024"), "0 of 6")
        self.assertEqual(self._v("replay_orin_straddle_const_1024"), "4 of 6")
        self.assertEqual(self._v("replay_orin_straddle_lambda_1024"), "6.9")

    def test_selected_rows_come_from_the_named_grids_and_the_committed_cell(self):
        s = json.loads(SOURCES[0].read_text())
        v, ids = PP.replay_orin_cliff_live(self.rows, "x")
        by_id = {r["run_id"]: r for r in self.rows}
        grids = {PP.A7_GRIDS.get(P.notes_of(by_id[i]).get("sweep_grid", "")) for i in ids}
        self.assertEqual(grids, {"esc2_cliff_orin_gpu", "esc2_replay_orin_eager"})
        pooled = {i for c in s["cells"] if c["unit"] == "orin-nano" and c["mode"] == "MAXN_SUPER-jc"
                  for p in ("live", "REPLAY") for i in c[p]["run_ids"]}
        self.assertTrue(set(ids) < pooled)   # a strict subset: R2's rows and the graphs control are left out
        # the replay rows predate the flight (a committed prediction)
        rep = [i for i in ids if by_id[i]["clock"] == "REPLAY"]
        live = [i for i in ids if by_id[i]["clock"] == "LIVE"]
        self.assertLess(max(rep), min(live))

    def test_a7_grid_hashes_match_the_configs(self):
        import glob
        import yaml
        from latmpc.config import config_hash
        found = {}
        for f in glob.glob(str(EXP / "configs" / "*" / "*.yaml")):
            try:
                g = yaml.safe_load(Path(f).read_text())
            except Exception:
                continue
            if isinstance(g, dict) and "axes" in g and g.get("name") in PP.A7_GRIDS.values():
                found.setdefault(g["name"], set()).add(config_hash(g))
        for h, name in PP.A7_GRIDS.items():
            self.assertEqual(found.get(name), {h}, name)

    def test_night_cell_rejects_rows_outside_the_committed_cell(self):
        s = json.loads(SOURCES[0].read_text())
        c = next(c for c in s["cells"] if c["unit"] == "orin-nano" and c["mode"] == "MAXN_SUPER-jc" and c["S"] == 64)
        bad = dict(c, live=dict(c["live"], run_ids=c["live"]["run_ids"][:1]))
        with self.assertRaises(ValueError):
            PP._night_cell(self.rows, "x", bad, "esc2_cliff_orin_gpu", ("esc2_replay_orin_eager",))
        with self.assertRaises(ValueError):
            PP._night_cell(self.rows, "x", c, "no_such_grid", ("esc2_replay_orin_eager",))


if __name__ == "__main__":
    unittest.main()


class TestCliffCrashRule(unittest.TestCase):
    """Draft 4 (2026-11-28): the crash-rule sensitivity ids read the constant-latency cliff rows of the manifest."""

    @needs_run_log
    def test_values(self):
        import csv
        from latmpc.analysis import paper_prereg as P
        rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
        want = {"cliff_pos_share_at_cliff": "13 of 16", "cliff_tilt_share_past": "65 of 72",
                "cliff_surv_rmse_inside": "0.47", "cliff_surv_rmse_max_inside": "1.58",
                "cliff_surv_rmse_at_cliff": "1.69", "cliff_surv_rmse_max_at_cliff": "2.14"}
        for rid, v in want.items():
            got, ids = getattr(P, rid)(rows, rid)
            self.assertEqual(got, v, rid)
            self.assertTrue(ids and all(any(r["run_id"] == i for r in rows) for i in ids), rid)
        with self.assertRaises(ValueError):
            P.cliff_pos_share_at_cliff([r for r in rows if r["kind"] != "episode"], "x")


R3 = EXP / "results" / "exploratory" / "replay_vs_live_r3" / "replay_vs_live.json"


@unittest.skipUnless(MANIFEST.is_file() and R3.is_file(), "tracked manifest and the R3 comparison")
class TestR3MeanClockScoredLikeTheReplay(unittest.TestCase):
    """Critic pass on draft 4 (2026-11-28): the fresh boot's mean clock under the same per-cell Fisher rule, and both Briers."""

    @classmethod
    def setUpClass(cls):
        cls.rows = P.read_manifest(MANIFEST)
        cls.s = json.loads(R3.read_text())

    def test_const_fisher_counts_cells_below_five_percent(self):
        cs = PP._r3_cells(self.s)
        n = 0
        for c in cs:
            k, m = c["live"]["crashed"], c["live"]["n"]
            q, r = c["CONSTANT"]["crashed"], c["CONSTANT"]["n"]
            n += PP._fisher_two_sided(k, m - k, q, r - q) < 0.05
        v, ids = PP.r3_const_cells_fisher(self.rows, "x")
        self.assertEqual(v, str(n))
        self.assertEqual(v, "2")   # 2 of 12 vs 9 of 12 and 6 of 11 vs 12 of 12 (p about 0.01 each)
        self.assertTrue(set(ids) <= {r.get("run_id") for r in self.rows})

    def test_fisher_helper_on_a_known_table(self):
        self.assertAlmostEqual(PP._fisher_two_sided(2, 10, 9, 3), 0.0123, places=3)
        self.assertEqual(PP._fisher_two_sided(6, 0, 6, 0), 1.0)

    def test_briers_match_the_committed_json(self):
        b = self.s["brier_by_track"]["esc2"]
        self.assertEqual(PP.r3_brier_replay(self.rows, "x")[0], f"{b['brier_replay']:.3f}")
        self.assertEqual(PP.r3_brier_constant(self.rows, "x")[0], f"{b['brier_constant']:.3f}")
        self.assertLess(b["brier_replay"], b["brier_constant"])


class TestDraft4Figures(unittest.TestCase):
    """Draft 4 (2026-11-28): the three results figures render from the tracked manifest and cite only its runs."""

    @needs_run_log
    @needs("results/exploratory/sim-cliff/plan_age.json", "results/exploratory/sim-cliff/sim_cliff.json")
    def test_figures_render(self):
        import csv
        from latmpc.analysis import paper_prereg as P
        rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
        have = {r["run_id"] for r in rows}
        for name, kinds in (("fig_two_cliffs", {"episode"}), ("fig_replay_cells", {"episode", "timing"}),
                            ("fig_tracks", {"episode"})):
            sel = [r for r in rows if r.get("kind") in kinds]
            with tempfile.TemporaryDirectory() as d:
                out = Path(d) / f"{name}.pdf"
                ids = getattr(P, name)(sel, name, out)
                self.assertTrue(out.is_file() and out.stat().st_size > 1000, name)
            self.assertTrue(ids and set(ids) <= have, name)

    def test_plan_age_of(self):
        from latmpc.analysis import paper_prereg as P
        self.assertEqual(P._plan_age_of(0.0), 50)     # every plan on time: one replan period
        self.assertEqual(P._plan_age_of(5.0), 100)    # lands on the boundary: still one period
        self.assertEqual(P._plan_age_of(6.0), 160)    # lands after it: the next call waits a whole period


class TestPlanAgeTable(unittest.TestCase):
    """Draft 4 (2026-11-28): Table II comes from plan_age.json, one row per condition, no hand-typed cell."""

    @needs_run_log
    @needs("results/exploratory/sim-cliff/plan_age.json", "results/exploratory/sim-cliff/sim_cliff.json")
    def test_rows(self):
        import csv
        from latmpc.analysis import paper_prereg as P
        rows = list(csv.DictReader(open(MANIFEST, encoding="utf-8")))
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "tab_plan_age.tex"
            ids = P.tab_plan_age([r for r in rows if r.get("kind") == "episode"], "tab_plan_age", out)
            tex = out.read_text()
        body = [l for l in tex.splitlines() if l.endswith("\\\\") and " of " in l]
        self.assertEqual(len(body), len(P.TAB_PLAN_AGE_ROWS))
        self.assertIn("JEPA, late plan shifted & 90\\,ms & 58 of 72 & 269 of 270", tex)
        self.assertIn("fast track (7\\,m/s) & none", tex)
        self.assertTrue(ids)
