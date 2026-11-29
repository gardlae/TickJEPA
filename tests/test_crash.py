"""The shared crash rule (latmpc.crash) and its use in the envelope (fast, no torch)."""

import csv
import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np

from latmpc import crash
from latmpc.analysis import envelope as env
from latmpc.manifest import COLUMNS


def hover_states(n):
    """n level states at the origin (R = I, row-major in x[6:15])."""
    x = np.zeros((n, 18))
    x[:, 6:15] = np.eye(3).ravel()
    return x


def tilt_about_x(x, i, deg):
    c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    x[i, 6:15] = np.array([[1, 0, 0], [0, c, -s], [0, s, c]]).ravel()


def write_log(path, pos, tilt=None):
    cols = ["tick", "pos_err"] + (["tilt_deg"] if tilt is not None else [])
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(cols)
        for i, p in enumerate(pos):
            w.writerow([i, p] + ([tilt[i]] if tilt is not None else []))


class TestFirstCrash(unittest.TestCase):
    def test_clean_episode(self):
        x = hover_states(50)
        c = crash.first_crash(x, x)
        self.assertFalse(c["crash"])
        self.assertIsNone(c["reason"])
        self.assertIsNone(c["t_crash"])
        self.assertEqual(c["max_pos_err"], 0.0)
        self.assertAlmostEqual(c["max_tilt_deg"], 0.0)

    def test_position_tilt_and_nonfinite_with_precedence(self):
        ref = hover_states(50)
        x = ref.copy()
        x[20:, 0] = 5.5                       # pos breach from tick 20
        tilt_about_x(x, 10, 61.0)             # tilt breach at tick 10 (earlier)
        c = crash.first_crash(x, ref)
        self.assertEqual((c["reason"], c["tick"]), ("tilt", 10))
        self.assertAlmostEqual(c["t_crash"], 0.10)
        x[10, 3] = np.nan                     # same tick: non-finite wins
        self.assertEqual(crash.first_crash(x, ref)["reason"], "nonfinite")
        y = ref.copy()
        y[7, 0] = 5.01
        tilt_about_x(y, 7, 80.0)              # same tick: pos_err before tilt
        self.assertEqual(crash.first_crash(y, ref)["reason"], "pos_err")

    def test_thresholds_are_strict(self):
        ref = hover_states(5)
        x = ref.copy()
        x[2, 0] = crash.POS_ERR_M             # exactly 5 m is not a crash
        tilt_about_x(x, 3, 59.9)
        self.assertFalse(crash.first_crash(x, ref)["crash"])

    def test_breaches_match_the_old_inline_rule(self):
        rng = np.random.default_rng(0)
        x = rng.normal(0, 3, (400, 18))
        x[:, 14] = rng.uniform(-1, 1, 400)
        x[::37, 5] = np.nan
        ref = rng.normal(0, 3, (400, 18))
        err = np.linalg.norm(x[:, 0:3] - ref[:, 0:3], axis=-1)
        tilt = np.degrees(np.arccos(np.clip(x[:, 14], -1.0, 1.0)))
        old = ~np.isfinite(x).all(-1) | ~(err <= 5.0) | ~(tilt <= 60.0)
        np.testing.assert_array_equal(crash.breaches(x, ref, 5.0, 60.0)["bad"], old)

    def test_explicit_thresholds(self):
        ref = hover_states(300)
        x = ref.copy()
        x[:, 0] = 0.1
        out = crash.first_crash(x, ref, max_pos_err=5.0, max_tilt_deg=60.0)
        self.assertEqual((out["crash"], out["reason"], out["t_crash"]), (False, None, None))
        self.assertAlmostEqual(out["max_pos_err"], 0.1)
        self.assertEqual(out["max_tilt_deg"], 0.0)
        tilt_about_x(x, 123, 70.0)
        out = crash.first_crash(x, ref, max_pos_err=5.0, max_tilt_deg=60.0)
        self.assertEqual((out["crash"], out["reason"], out["tick"]), (True, "tilt", 123))
        self.assertAlmostEqual(out["t_crash"], 1.23)

    def test_notes_fields(self):
        self.assertEqual(crash.notes_fields({"crash": False}), "crashed=0; crash_rule=L-37")
        self.assertEqual(crash.notes_fields({"crash": True, "t_crash": 2.437, "reason": "tilt"}),
                         "crashed=1; t_fail_s=2.44; fail_reason=tilt; crash_rule=L-37")


class TestLogAndRow(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_check_log(self):
        p = self.d / "a.csv"
        write_log(p, [0.1, 0.2, 0.3], tilt=[1, 61, 2])
        self.assertEqual(crash.check_log(p), (True, "tilt 61.0 deg > 60 deg at tick 1"))
        write_log(p, [0.1, 0.2, 0.3])                       # old log: no tilt column
        c, why = crash.check_log(p)
        self.assertFalse(c)
        self.assertIn("tilt not checked", why)
        write_log(p, [0.1, "", 0.3], tilt=[1, 1, 1])
        self.assertEqual(crash.check_log(p)[0], True)
        write_log(p, [0.1, 6.0], tilt=[1, 1])
        self.assertEqual(crash.check_log(p), (True, "pos_err 6.00 m > 5 m at tick 1"))
        self.assertEqual(crash.check_log(self.d / "missing.csv"), (None, "log not found"))
        self.assertEqual(crash.check_log(None), (None, "no trace_path"))

    def test_row_status_sources(self):
        row = {"rmse_pos": "0.4", "rmse_att": "3", "notes": "a=1; crashed=1; t_fail_s=2.40; fail_reason=tilt"}
        self.assertEqual(crash.row_status(row), (True, "tilt at 2.40 s", "notes"))
        row["notes"] = "crashed=0; crash_rule=L-37"
        self.assertEqual(crash.row_status(row)[::2], (False, "notes"))
        self.assertEqual(crash.row_status({"rmse_pos": "nan", "rmse_att": "nan"})[::2], (True, "rmse"))
        self.assertEqual(crash.row_status({"rmse_pos": "0.4", "rmse_att": "inf"})[::2], (True, "rmse"))
        self.assertEqual(crash.row_status({"rmse_pos": "", "rmse_att": "1"})[::2], (True, "rmse"))
        # an empty rmse_att alone is not evidence; no log -> unknown
        self.assertEqual(crash.row_status({"rmse_pos": "0.4", "rmse_att": ""})[::2], (None, "unknown"))
        write_log(self.d / "t.csv", [0.1, 7.0], tilt=[0, 0])
        row = {"rmse_pos": "3.0", "rmse_att": "9", "trace_path": "t.csv"}
        self.assertEqual(crash.row_status(row, self.d)[::2], (True, "log"))
        write_log(self.d / "t.csv", [0.1, 0.2])
        self.assertEqual(crash.row_status(row, self.d)[::2], (False, "log_no_tilt"))
        self.assertEqual(crash.row_status(row)[::2], (None, "unknown"))     # relative path, no base

    def test_row_status_checks_tilt_where_logged(self):
        write_log(self.d / "t.csv", [0.1, 0.2], tilt=[1, 75])
        row = {"rmse_pos": "0.2", "rmse_att": "2", "trace_path": "t.csv", "notes": ""}
        self.assertEqual(crash.row_status(row, self.d), (True, "tilt 75.0 deg > 60 deg at tick 1", "log"))
        row["notes"] = "crashed=0"
        self.assertEqual(crash.row_status(row, self.d), (False, "survived", "notes"))


def synth(n_dev=4, n_cells=5, n_seeds=4, seed=0):
    """Envelope rows with log rmse = -2 - 0.3 log B + 0.4 log L + 1.5 m + noise; each flagged survivor."""
    rng = np.random.default_rng(seed)
    rows = []
    for d in range(n_dev):
        for c in range(n_cells):
            lb, ll, m = rng.uniform(4, 8), rng.uniform(-2, 1), rng.uniform(0, 0.5)
            for s in range(n_seeds):
                y = -2 - 0.3 * lb + 0.4 * ll + 1.5 * m + rng.normal(0, 0.03)
                r = {k: "" for k in COLUMNS}
                r.update(run_id=f"d{d}-c{c}-s{s}", kind="episode", seed=str(s), device=f"d{d}", model="exact",
                         policy="fixed", clock="LIVE", contention="none", S=str(c), U="15",
                         B=repr(math.exp(lb)), miss_rate=repr(m), rmse_pos=repr(math.exp(y)), rmse_att="2.0",
                         notes="stale_frac=0.0; crashed=0; crash_rule=L-37")
                r["lambda"] = repr(math.exp(ll))
                rows.append(r)
    return rows


class TestEnvelopeCrashes(unittest.TestCase):
    def test_wilson_upper(self):
        self.assertAlmostEqual(env.wilson_upper(0, 3), 0.5615, places=3)
        self.assertAlmostEqual(env.wilson_upper(0, 10), 0.2775, places=3)
        self.assertAlmostEqual(env.wilson_upper(3, 3), 1.0)
        self.assertTrue(math.isnan(env.wilson_upper(0, 0)))

    def test_crashed_rows_leave_the_fit_and_enter_the_table(self):
        rows = synth()
        clean, _ = env.load_episode_rows(rows)
        ref = env.analyse(clean)["fit"]["coef"]
        crashed = []
        for i, r in enumerate(rows[:6]):          # d0: big finite RMSE with crashed=1, as the GRUs
            crashed.append(dict(r, run_id=f"x{i}", rmse_pos="48.0",
                                notes="crashed=1; t_fail_s=2.50; fail_reason=pos_err; crash_rule=L-37"))
        crashed.append(dict(rows[0], run_id="nan1", rmse_pos="nan", rmse_att="nan", notes=""))
        allrows = rows + crashed
        got, skipped = env.load_episode_rows(allrows)
        self.assertEqual(sum(1 for r in got if r.crashed), 6)           # nan row is skipped by the loader
        self.assertIn("nan1", [s["run_id"] for s in skipped])
        rep = env.analyse(got, skipped, crash=env.crash_table(allrows))
        self.assertEqual(rep["n_rows"], len(rows))
        self.assertEqual(rep["n_crashed_excluded"], 6)
        np.testing.assert_allclose(rep["fit"]["coef"], ref)
        ct = rep["crash"]
        self.assertEqual((ct["n"], ct["n_crashed"], ct["n_unknown"]), (len(allrows), 7, 0))
        self.assertEqual(ct["by_device"]["d0"]["n_crashed"], 7)
        self.assertEqual(ct["by_device"]["d1"]["n_crashed"], 0)
        hit = [c for c in ct["cells"] if c["n_crashed"]]
        self.assertEqual(sum(c["n_crashed"] for c in hit), 7)
        md = env.to_markdown(rep)
        self.assertIn("Crashes (L-37", md)
        self.assertIn("crashed, left out: 6", md)
        # the same rows without the crash flag would have bent the fit
        unflag = rows + [dict(c, notes="") for c in crashed[:6]]
        bent = env.analyse(env.load_episode_rows(unflag)[0])["fit"]["coef"]
        self.assertGreater(abs(bent[0] - ref[0]), 0.05)

    def test_unknown_status_is_kept_and_noted(self):
        rows = synth()
        for r in rows:
            r["notes"] = ""
        got, _ = env.load_episode_rows(rows)
        rep = env.analyse(got)
        self.assertEqual(rep["n_crash_unknown"], len(rows))
        self.assertTrue(any("without a crash status" in n for n in rep["notes"]))

    def test_cli_reads_old_rows_from_their_logs(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            rows = synth()
            for i, r in enumerate(rows[:3]):              # old rows: no flag, a per-tick log
                r["notes"] = ""
                r["trace_path"] = f"traces/u/{i}.csv"
                (td / "traces/u").mkdir(parents=True, exist_ok=True)
                write_log(td / r["trace_path"], [0.1, 9.0 if i == 0 else 0.2])
            man = td / "manifest.csv"
            with open(man, "w", newline="", encoding="utf-8") as fh:
                w = csv.DictWriter(fh, fieldnames=COLUMNS)
                w.writeheader()
                w.writerows(rows)
            self.assertEqual(env.main(["--manifest", str(man), "--out", str(td / "o")]), 0)
            rep = json.loads((td / "o" / "envelope.json").read_text())
            self.assertEqual(rep["n_crashed_excluded"], 1)
            self.assertEqual(rep["crash"]["by_source"], {"log_no_tilt": 3, "notes": len(rows) - 3})
            self.assertIn("| d0 |", (td / "o" / "envelope.md").read_text())


if __name__ == "__main__":
    unittest.main()
