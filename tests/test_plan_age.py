"""Exploratory plan-age analysis (PL21): the schedule arithmetic, the generators over the committed results, and the
figure. The generator tests read results/exploratory/sim-cliff/ and manifest.csv, which the release export does not
ship; they skip there."""

import csv
import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "scripts" / "cliff"
HAVE_RESULTS = (SIM / "plan_age.json").is_file() and (SIM / "replan_period.json").is_file()


def _load(name):
    spec = importlib.util.spec_from_file_location(name, SIM / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@unittest.skipUnless((SIM / "plan_age.py").is_file(), "results/exploratory not shipped")
class Schedule(unittest.TestCase):
    def setUp(self):
        import sys
        sys.path.insert(0, str(SIM))
        self.pa = _load("plan_age")
        self.rp = _load("replan_period")

    def test_on_time_plan_keeps_the_replan_interval(self):
        # A plan landing at or before the next boundary: the next call goes out at that boundary.
        self.assertEqual(self.pa.schedule(5, 0), (5, 0))
        self.assertEqual(self.pa.schedule(5, 5), (5, 5))
        self.assertEqual(self.rp.plan_age_ms(5, 5), 100)

    def test_late_plan_skips_a_boundary(self):
        # Lambda 6 at the default: the plan lands at tick 6, the next call waits for tick 10.
        self.assertEqual(self.pa.schedule(5, 6), (10, 6))
        self.assertEqual(self.rp.plan_age_ms(5, 6), 160)

    def test_same_schedule_across_replan_periods(self):
        for lam in (6, 8, 10):
            self.assertEqual(self.pa.schedule(5, lam), self.pa.schedule(10, lam))
        self.assertNotEqual(self.pa.schedule(5, 5), self.pa.schedule(10, 5))

    def test_mapped_grid_needs_its_key(self):
        keys, grids = self.pa.load_key_maps()
        self.assertTrue(grids)
        row = {"run_id": "x", "model": "exact", "policy": "fixed/shift",
               "notes": f"track=esc2; sweep_grid={next(iter(grids))}; sweep_key=0000000000000000"}
        with self.assertRaises(ValueError):
            self.pa.group_of(row, keys, grids)
        k, v = next(iter(keys.items()))
        row["notes"] = f"track=esc2; sweep_grid={next(iter(grids))}; sweep_key={k}"
        self.assertEqual(self.pa.group_of(row, keys, grids)[3], v["replan_ticks"])

    def test_float_latency_rounds_like_the_loop(self):
        # 0.14 / 0.01 is 14.000000000000002 in floating point; the loop subtracts 1e-9 before ceil.
        self.assertEqual(self.pa.schedule(15, 0.14 / 0.01), (15, 14))


@unittest.skipUnless(HAVE_RESULTS and (ROOT / "manifest.csv").is_file(), "results/exploratory not shipped")
class Generators(unittest.TestCase):
    NAMES = ("plan_age_safe_ms", "plan_age_safe_rows", "plan_age_100ms", "plan_age_150_160ms", "plan_age_all_crash_ms",
             "plan_age_first_full_ms", "plan_age_late_rows", "plan_age_100ms_from_latency",
             "replan100_zero_delay", "replan150_zero_delay", "replan_same_schedule", "plan_age_hold_160ms",
             "plan_age_hold_safe_ms", "plan_age_v1_160ms", "plan_age_v1_safe_ms", "plan_age_esc_zero_delay",
             "plan_age_esc_100ms", "plan_age_exact_safe_ms", "plan_age_exact_150_160ms", "plan_age_exact_all_crash_ms")

    @classmethod
    def setUpClass(cls):
        from latmpc.analysis import paper_prereg as P
        cls.P = P
        cls.rows = list(csv.DictReader(open(ROOT / "manifest.csv", newline="")))
        cls.have = {r["run_id"] for r in cls.rows}

    def test_every_generator_cites_rows_in_the_manifest(self):
        for name in self.NAMES:
            with self.subTest(name=name):
                value, ids = getattr(self.P, name)(self.rows, name)
                self.assertTrue(value)
                self.assertTrue(ids)
                self.assertLessEqual(set(ids), self.have)

    def test_missing_rows_fail_loudly(self):
        with self.assertRaises(ValueError):
            self.P.plan_age_100ms(self.rows[:10], "plan_age_100ms")

    def test_cliff_ordering(self):
        pa = json.loads((SIM / "plan_age.json").read_text())
        for series in ("jepa_p2/esc2/shift", "jepa_p2/esc2/hold", "jepa_p2/v1/shift", "exact/esc2/shift"):
            with self.subTest(series=series):
                s = pa["by_age"][series]
                self.assertLess(s["max_age_no_crash_ms"], s["first_full_crash_ms"])
                self.assertLessEqual(s["first_full_crash_ms"], s["min_age_all_crash_ms"])
                tail = {int(a): c for a, c in s["by_age"].items() if int(a) >= s["min_age_all_crash_ms"]}
                self.assertTrue(all(c["crashed"] == c["n"] for c in tail.values()))  # every older age, not just one

    def test_same_schedule_rows_identical(self):
        chk = json.loads((SIM / "replan_period.json").read_text())["same_schedule_check"]
        self.assertGreater(chk["pairs"], 0)
        self.assertEqual(chk["identical"], chk["pairs"])


class Figure(unittest.TestCase):
    def test_renders_from_a_small_by_age_block(self):
        from latmpc.analysis import figures as fg
        by_age = {"jepa_p2/esc2/shift": {"by_age": {"50": {"crashed": 0, "n": 18, "run_ids": []},
                                                     "100": {"crashed": 3, "n": 36, "run_ids": []},
                                                     "180": {"crashed": 18, "n": 18, "run_ids": []}}}}
        with tempfile.TemporaryDirectory() as d:
            paths = fg.fig_plan_age(by_age, d, ("pdf",))
            self.assertTrue(paths[0].is_file() and paths[0].stat().st_size > 0)

    def test_byte_stable(self):
        from latmpc.analysis import figures as fg
        by_age = {"jepa_p2/esc/shift": {"by_age": {"50": {"crashed": 6, "n": 18, "run_ids": []},
                                                    "100": {"crashed": 15, "n": 18, "run_ids": []}}}}
        with tempfile.TemporaryDirectory() as d:
            a = fg.fig_plan_age(by_age, Path(d) / "a", ("pdf",))[0].read_bytes()
            b = fg.fig_plan_age(by_age, Path(d) / "b", ("pdf",))[0].read_bytes()
            self.assertEqual(a, b)
            self.assertNotIn(b"CreationDate", a)

    def test_empty_input_draws_a_placeholder(self):
        from latmpc.analysis import figures as fg
        with tempfile.TemporaryDirectory() as d:
            self.assertTrue(fg.fig_plan_age({}, d, ("pdf",))[0].is_file())


if __name__ == "__main__":
    unittest.main()
