"""Exploratory plan-age analysis (PL21): the schedule arithmetic and the figure. The generator tests over the committed
results read manifest.csv, which the release export does not ship; they are in test_repo_only.py."""

import importlib.util
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SIM = ROOT / "scripts" / "cliff"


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
