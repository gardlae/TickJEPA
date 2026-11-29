"""L-53: the failure-aware envelope surface and the 2 m crash-rate column (fast, numpy only)."""

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from latmpc import crash
from latmpc.analysis import crash_table as ct
from latmpc.analysis import envelope as env
from latmpc.manifest import COLUMNS
from tests._release import needs

CRASH_NOTE = "crashed=1; t_fail_s=2.50; fail_reason=pos_err; crash_rule=L-37"
OK_NOTE = "crashed=0; crash_rule=L-37"


def row(run_id, rmse, *, device="d0", cell="0", seed="0", B=256.0, lam=0.5, m=0.1, notes=OK_NOTE, **kw):
    r = {k: "" for k in COLUMNS}
    r.update(run_id=run_id, kind="episode", seed=seed, device=device, model="exact", policy="fixed",
             clock="LIVE", contention="none", S=cell, U="15", B=repr(B), miss_rate=repr(m),
             rmse_pos=rmse if isinstance(rmse, str) else repr(rmse), rmse_att="2.0", notes=notes)
    r["lambda"] = repr(lam)
    r.update(kw)
    return r


def write_log(path, pos, tilt=None):
    cols = ["tick", "pos_err"] + (["tilt_deg"] if tilt is not None else [])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i, p in enumerate(pos):
            w.writerow([i, p] + ([tilt[i]] if tilt is not None else []))


def write_manifest(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=COLUMNS)
        w.writeheader()
        w.writerows(rows)


class TestFailureAwareValue(unittest.TestCase):
    def test_penalty_is_the_crash_threshold(self):
        self.assertEqual(env.FAILURE_PENALTY_M, crash.POS_ERR_M)
        self.assertEqual(env.failure_aware_value("0.4", True), 5.0)
        self.assertEqual(env.failure_aware_value("nan", True), 5.0)
        self.assertEqual(env.failure_aware_value("", True), 5.0)
        self.assertEqual(env.failure_aware_value("0.4", False), 0.4)
        self.assertEqual(env.failure_aware_value("7.0", False), 5.0)      # capped
        self.assertEqual(env.failure_aware_value("7.0", None), 5.0)       # unknown: capped too
        self.assertEqual(env.failure_aware_value("0.4", None), 0.4)
        self.assertIsNone(env.failure_aware_value("nan", False))

    def test_loader_keeps_crashed_rows_even_with_nan_rmse(self):
        rows = [row("a", 0.4), row("b", 48.0, notes=CRASH_NOTE), row("c", "nan", notes=""),
                row("d", 0.6, notes=""), row("e", 0.5, B=""), row("t", 0.3, kind="train")]
        rows[2]["rmse_att"] = "nan"
        got, skipped = env.failure_aware_rows(rows)
        by = {r.run_id: r for r in got}
        self.assertEqual(sorted(by), ["a", "b", "c", "d"])
        self.assertEqual((by["a"].y, by["b"].y, by["c"].y, by["d"].y), (0.4, 5.0, 5.0, 0.6))
        self.assertEqual((by["b"].crashed, by["c"].crashed, by["d"].crashed), (True, True, None))
        self.assertEqual({s["run_id"]: s["reason"] for s in skipped}, {"e": "missing B", "t": "kind=train"})
        # the plain loader is unchanged: the nan row is skipped, the crashed one keeps its 48 m
        plain, sk = env.load_episode_rows(rows)
        self.assertEqual({r.run_id: r.y for r in plain}["b"], 48.0)
        self.assertIn("c", [s["run_id"] for s in sk])

    def test_surface_argument(self):
        rows = [row("a", 0.4), row("b", 48.0, notes=CRASH_NOTE)]
        fa, _ = env.failure_aware_rows(rows)
        self.assertEqual(len(env.surface_rows(fa, "failure_aware")), 2)
        self.assertEqual(len(env.surface_rows(fa, "survivor")), 1)
        with self.assertRaises(ValueError):
            env.analyse(env.load_episode_rows(rows)[0], surface="failure_aware")   # wrong target
        with self.assertRaises(ValueError):
            env.surface_rows(fa, "both")


class TestHardestSeedsCrash(unittest.TestCase):
    """Done-criterion 1: when the hardest seeds of a cell crash, survivor RMSE improves, failure-aware worsens."""

    def cell(self, crash_hardest):
        errs = [0.5 + 0.1 * s for s in range(10)]              # seed 9 is the hardest
        rows = []
        for s, e in enumerate(errs):
            if crash_hardest and s >= 7:
                rows.append(row(f"s{s}", 30.0 + s, seed=str(s), notes=CRASH_NOTE))
            else:
                rows.append(row(f"s{s}", e, seed=str(s)))
        rows[-1] = dict(rows[-1], rmse_pos="nan", rmse_att="nan") if crash_hardest else rows[-1]
        return env.failure_aware_rows(rows)[0]

    def test_survivor_improves_failure_aware_worsens(self):
        before = self.cell(False)
        after = self.cell(True)
        self.assertEqual(len(after), 10)                        # the nan-RMSE crash is kept
        (k,) = env.cell_means(before)
        b_fa, b_sv = env.cell_means(before, "failure_aware")[k], env.cell_means(before, "survivor")[k]
        a_fa, a_sv = env.cell_means(after, "failure_aware")[k], env.cell_means(after, "survivor")[k]
        self.assertEqual((b_fa["mean"], b_fa["n"]), (b_sv["mean"], b_sv["n"]))   # no crash: same surface
        self.assertLess(a_sv["mean"], b_sv["mean"])            # survivor-only RMSE "improves"
        self.assertLess(a_sv["geo_mean"], b_sv["geo_mean"])
        self.assertGreater(a_fa["mean"], b_fa["mean"])         # failure-aware RMSE worsens
        self.assertGreater(a_fa["geo_mean"], b_fa["geo_mean"])
        self.assertEqual((a_sv["n"], a_fa["n"], a_fa["n_crashed"]), (7, 10, 3))
        np.testing.assert_allclose(a_fa["mean"], (sum(0.5 + 0.1 * s for s in range(7)) + 3 * 5.0) / 10)

    def test_fit_flattens_on_survivors_steepens_failure_aware(self):
        """Across B: the hardest seeds crash at the smallest B. The survivor surface flattens in log B,
        the failure-aware one steepens (the survivorship argument of arXiv 2607.18482)."""
        rng = np.random.default_rng(0)
        clean, crashy = [], []
        for d in range(3):
            for c, B in enumerate((32.0, 64.0, 128.0, 256.0, 512.0, 1024.0)):
                lam, m = float(rng.uniform(0.2, 2.0)), float(rng.uniform(0.0, 0.4))
                for s in range(8):
                    z = -1.0 + 0.25 * s                          # seed difficulty, s = 7 hardest
                    e = math.exp(1.0 - 0.3 * math.log(B) + 0.3 * math.log(lam) + m + 0.3 * z
                                 + rng.normal(0, 0.02))
                    kw = dict(device=f"d{d}", cell=str(c), seed=str(s), B=B, lam=lam, m=m)
                    clean.append(row(f"d{d}c{c}s{s}", e, **kw))
                    hard = B <= 64.0 and s >= 5
                    crashy.append(row(f"d{d}c{c}s{s}", 40.0 if hard else e,
                                      notes=CRASH_NOTE if hard else OK_NOTE, **kw))
        coef = {}
        for name, rows in (("clean", clean), ("crashy", crashy)):
            fa, sk = env.failure_aware_rows(rows)
            for surf in env.SURFACES:
                rep = env.analyse(fa, sk, target=env.FA_TARGET, surface=surf)
                coef[name, surf] = dict(zip(rep["fit"]["names"], rep["fit"]["coef"]))
                if surf == "failure_aware":
                    self.assertEqual(rep["n_rows"], len(rows))
                    self.assertEqual(rep["n_crashed_excluded"], 0)
        slope = lambda k: coef[k]["log_B"]
        np.testing.assert_allclose(slope(("clean", "survivor")), slope(("clean", "failure_aware")))
        self.assertGreater(slope(("crashy", "survivor")), slope(("clean", "survivor")))          # flatter
        self.assertLess(slope(("crashy", "failure_aware")), slope(("clean", "failure_aware")))   # steeper


class TestTwoMetreColumn(unittest.TestCase):
    """Done-criterion 2: every 5 m crash is a 2 m crash; the 2 m column is read from the per-tick logs."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_check_log_matches_l37_at_5m_and_contains_it_at_2m(self):
        rng = np.random.default_rng(1)
        p = self.d / "l.csv"
        n5 = n2 = 0
        for i in range(300):
            pos = list(np.abs(rng.normal(0, rng.uniform(0.2, 4.0), size=rng.integers(1, 40))))
            if i % 17 == 0:
                pos[len(pos) // 2] = "nan"
            tilt = list(rng.uniform(0, 70, size=len(pos))) if i % 3 == 0 else None
            write_log(p, pos, tilt)
            c5, _ = crash.check_log(p)
            self.assertEqual(crash.check_log(p, crash.POS_ERR_M)[0], c5)
            c2, _ = crash.check_log(p, ct.SENSITIVITY_POS_ERR_M)
            if c5:
                self.assertTrue(c2, (pos, tilt))
            n5 += c5
            n2 += c2
        self.assertGreater(n2, n5)                              # the 2 m rule is strictly tighter here
        self.assertGreater(n5, 0)

    def test_row_status_at(self):
        write_log(self.d / "big.csv", [0.1, 6.0, 7.0])
        write_log(self.d / "mid.csv", [0.1, 3.0, 0.2], tilt=[0, 0, 0])
        write_log(self.d / "low.csv", [0.1, 1.9, 0.2], tilt=[0, 0, 0])
        cases = {
            # 5 m crash by pos_err in the notes, no log: a 2 m crash
            "n5": (row("n5", 0.8, notes=CRASH_NOTE), True, "l37:notes"),
            # 5 m crash judged from the log only (old row): a 2 m crash
            "l5": (row("l5", 2.1, notes="", trace_path="big.csv"), True, "l37:log_no_tilt"),
            # non-finite state: a crash at both
            "nf": (row("nf", "nan", notes="", rmse_att="nan"), True, "l37:rmse"),
            # 5 m survivor that crossed 2 m in its log
            "m2": (row("m2", 0.9, trace_path="mid.csv"), True, "log"),
            # survivor at both
            "ok": (row("ok", 0.5, trace_path="low.csv"), False, "log"),
            # no log: rmse_pos above 2 m means some tick crossed it
            "r2": (row("r2", 2.5), True, "rmse"),
            # no log, small rmse: unknown at 2 m (a survivor at 5 m by its notes)
            "un": (row("un", 0.5), None, "unknown"),
        }
        for rid, (r, want, src) in cases.items():
            c, why, s = ct.row_status_at(r, self.d)
            self.assertEqual((c, s), (want, src), (rid, why))
            c5 = crash.row_status(r, self.d)[0]
            if c5 is True:
                self.assertTrue(c, rid)

    def test_crash_table_has_the_2m_column(self):
        write_log(self.d / "mid.csv", [0.1, 3.0, 0.2], tilt=[0, 0, 0])
        write_log(self.d / "big.csv", [0.1, 6.0], tilt=[0, 0])
        rows = [row("a", 0.4, device="d0"), row("b", 48.0, device="d0", notes=CRASH_NOTE),
                row("c", 0.9, device="d0", trace_path="mid.csv"),
                row("d", 3.1, device="d1", notes="", trace_path="big.csv"),
                row("e", 0.3, device="d1", trace_path="mid.csv", S="1")]
        man = self.d / "manifest.csv"
        write_manifest(man, rows)
        t = env.crash_table(man)
        s = t["sensitivity"]
        self.assertEqual(s["pos_err_m"], 2.0)
        self.assertEqual((t["n_crashed"], t["n_unknown"]), (2, 0))
        self.assertEqual((s["n_crashed"], s["n_unknown"]), (4, 1))
        self.assertEqual(t["by_device"]["d0"]["sensitivity"]["n_crashed"], 2)
        self.assertEqual(s["by_device"]["d1"]["n_crashed"], 2)
        for c in t["cells"]:
            self.assertGreaterEqual(c["sensitivity"]["n_crashed"], c["n_crashed"])
        self.assertNotIn("sensitivity", env.crash_table(man, sensitivity_pos_err_m=None))
        md = env.to_markdown(env.analyse(*env.failure_aware_rows(man), target=env.FA_TARGET, crash=t))
        self.assertIn("crashed 2 m", md)
        self.assertIn("Sensitivity (L-37 with position error > 2 m", md)


class TestTwoMetreRateNotInflated(unittest.TestCase):
    """Critic fix: no-log rows are known at 2 m only when they crashed (rmse_pos > 2 m), so the 2 m column
    reports bounds over all rows, never a rate over known rows."""

    def test_no_log_rows_below_and_above_2m(self):
        rows = [row(f"lo{i}", 0.3 + 0.1 * i) for i in range(4)] + [row("hi", 2.5)]
        t = env.crash_table(rows)
        s = t["sensitivity"]
        self.assertEqual((s["n"], s["n_crashed"], s["n_unknown"]), (5, 1, 4))
        self.assertTrue(math.isnan(s["rate"]))                     # a rate over known rows would be 1/1
        self.assertAlmostEqual(s["rate_lo"], 0.2)
        self.assertAlmostEqual(s["rate_hi"], 1.0)
        self.assertAlmostEqual(s["wilson_hi"], env.wilson_upper(5, 5))
        self.assertEqual(s["by_device"]["d0"]["rate_basis"], "bounds over all rows")
        self.assertTrue(math.isnan(t["cells"][0]["sensitivity"]["rate"]))
        self.assertEqual((t["n_crashed"], t["rate"]), (0, 0.0))     # 5 m column: all known survivors
        self.assertIn("[0.200, 1.000]", env.to_markdown(
            env.analyse(*env.failure_aware_rows(rows), target=env.FA_TARGET, crash=t)))
        json.dumps(env._jsonable(t), allow_nan=False)              # NaN rate -> null in the JSON

    def test_bounds_equal_the_rate_when_nothing_is_unknown(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            write_log(td / "a.csv", [0.1, 2.5])
            write_log(td / "b.csv", [0.1, 0.2])
            rows = [row("a", 0.9, trace_path="a.csv"), row("b", 0.1, trace_path="b.csv")]
            s = env.crash_table(rows, trace_base=td)["sensitivity"]
            self.assertEqual((s["rate"], s["rate_lo"], s["rate_hi"]), (0.5, 0.5, 0.5))
            self.assertAlmostEqual(s["wilson_hi"], env.wilson_upper(1, 2))

    @needs("latmpc/analysis/paper.py")
    def test_paper_crash_cell_counts_over_all_rows(self):
        from latmpc.analysis import paper as P
        self.assertEqual(P._crash_cell([True, None, None, False]), "1/4 (2?)")
        self.assertEqual(P._crash_cell([True, False]), "1/2")


class TestCli(unittest.TestCase):
    def test_cli_reports_failure_aware_first_and_survivor_as_sensitivity(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            rng = np.random.default_rng(3)
            rows = []
            for d in range(3):
                for c in range(5):
                    B, lam, m = float(2 ** rng.integers(5, 11)), float(rng.uniform(0.2, 2)), float(rng.uniform(0, .4))
                    for s in range(4):
                        e = math.exp(0.5 - 0.3 * math.log(B) + 0.3 * math.log(lam) + m + rng.normal(0, .05))
                        crashed = c == 0 and s == 3
                        rows.append(row(f"d{d}c{c}s{s}", 30.0 if crashed else e, device=f"d{d}", cell=str(c),
                                        seed=str(s), B=B, lam=lam, m=m, notes=CRASH_NOTE if crashed else OK_NOTE))
            man = td / "manifest.csv"
            write_manifest(man, rows)
            self.assertEqual(env.main(["--manifest", str(man), "--out", str(td / "o")]), 0)
            rep = json.loads((td / "o" / "envelope.json").read_text())
            self.assertEqual(rep["primary"], "failure_aware")
            self.assertEqual((rep["surface"], rep["n_rows"], rep["n_crashed_excluded"]), ("survivor", 57, 3))
            fa = rep["failure_aware"]
            self.assertEqual((fa["surface"], fa["target"], fa["n_rows"], fa["n_crashed_included"]),
                             ("failure_aware", env.FA_TARGET, 60, 3))
            self.assertEqual(sorted(fa["leave_one_device_out"]), ["d0", "d1", "d2"])
            self.assertEqual(rep["crash"]["sensitivity"]["n_crashed"], 3)
            md = (td / "o" / "envelope.md").read_text()
            i_fa, i_sv = md.index("failure-aware RMSE, primary"), md.index("survivor-only RMSE, sensitivity")
            self.assertLess(i_fa, i_sv)
            self.assertLess(i_sv, md.index("Crashes (L-37"))


if __name__ == "__main__":
    unittest.main()
