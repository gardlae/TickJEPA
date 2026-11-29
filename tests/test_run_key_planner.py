"""run_key and the planner factor: ``planner: python`` (the loop's default) is the same key as no planner.

Read-only on the tracked manifest.csv (the cross-check that existing grids' keys did not move).
"""

import re
import unittest
from pathlib import Path

import yaml

from latmpc import sweep
from tests._release import needs, needs_run_log  # noqa: E402

LM = Path(__file__).resolve().parents[1]
GRIDS = [LM / "configs" / "sweep" / n for n in ("pilot_pi5.yaml", "pilot_orin_cpu.yaml")]


def _with_set(grid: Path, extra: dict) -> dict:
    d = yaml.safe_load(grid.read_text())
    d["set"] = {**(d.get("set") or {}), **extra}
    return d


class TestRunKeyPlanner(unittest.TestCase):
    RESOLVED = {"seed": 0, "T_s": 5.0, "model": {"kind": "exact"}, "name": "x", "notes": "a=b"}

    def test_python_none_empty_equal_absent(self):
        k0 = sweep.run_key(self.RESOLVED)
        for v in ("python", None, ""):
            self.assertEqual(sweep.run_key({**self.RESOLVED, "planner": v}), k0, v)

    def test_cpp_differs(self):
        self.assertNotEqual(sweep.run_key({**self.RESOLVED, "planner": "cpp"}), sweep.run_key(self.RESOLVED))

    def test_run_key_does_not_mutate_input(self):
        r = {**self.RESOLVED, "planner": "python"}
        sweep.run_key(r)
        self.assertEqual(r["planner"], "python")

    def test_grid_keys_unchanged_by_explicit_python(self):
        for grid in GRIDS:
            with self.subTest(grid=grid.name):
                k0 = [j.key for j in sweep.load_grid(grid).jobs]
                self.assertEqual([j.key for j in sweep.load_grid(_with_set(grid, {"planner": "python"})).jobs], k0)
                cpp = {j.key for j in sweep.load_grid(_with_set(grid, {"planner": "cpp"})).jobs}
                self.assertFalse(cpp & set(k0))

    @needs_run_log
    def test_grid_keys_match_recorded_manifest_keys(self):
        """Every job key of these grids was recorded (sweep_key=) by rows that ran under code from before the planner factor."""
        recorded = set(re.findall(r"sweep_key=([0-9a-f]{16})", (LM / "manifest.csv").read_text()))
        for grid in GRIDS:
            with self.subTest(grid=grid.name):
                keys = {j.key for j in sweep.load_grid(grid).jobs}
                self.assertTrue(keys)
                self.assertEqual(keys - recorded, set())


if __name__ == "__main__":
    unittest.main()
