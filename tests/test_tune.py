"""L-08b: defaults, the two YAML configs and the tune CLI (tiny grid, temp dir)."""

import tempfile
import unittest
from pathlib import Path

from latmpc.manifest import read_manifest
from latmpc.plan import MPPIConfig
from latmpc.plan import tune

CONFIGS = Path(__file__).resolve().parents[1] / "configs"


class TestDefaultsAndConfigs(unittest.TestCase):
    def test_defaults(self):
        c = MPPIConfig()
        self.assertEqual((c.S, c.U, c.cost_norm, c.sigma_scale, c.noise_space),
                         (512, 15, True, 1.0, "wrench"))

    def test_paper_config_is_table_ii(self):
        c = tune.load_mppi_config(CONFIGS / "mppi_paper.yaml")
        self.assertEqual((c.S, c.U, c.lam, c.noise_space, c.cost_norm),
                         (512, 15, 1e-4, "wrench", False))
        self.assertEqual(c.sigma, (0.60, 0.15, 0.15, 0.05))
        self.assertEqual(c.Q, (400, 40, 20, 20))
        self.assertEqual(c.R, (0.01, 0.05, 0.05, 0.10))

    def test_tuned_config_loads(self):
        c = tune.load_mppi_config(CONFIGS / "mppi_tuned.yaml")
        self.assertEqual((c.U, c.cost_norm, c.noise_space), (15, True, "wrench"))
        self.assertGreater(c.lam, 0)
        self.assertGreater(c.sigma_scale, 0)


class TestPick(unittest.TestCase):
    def test_prefers_stable_cell_within_spread(self):
        stats = {"a": (0.10, 0.05), "b": (0.13, 0.01), "c": (0.30, 0.0)}
        self.assertEqual(tune.pick_best(stats), "b")
        self.assertEqual(tune.pick_best({"a": (0.10, 0.01), "b": (0.13, 0.0)}), "a")

    def test_deterministic_ties(self):
        stats = {"a": (0.1, 0.0), "b": (0.1, 0.0)}
        self.assertEqual(tune.pick_best(stats), "a")


class TestTuneCLI(unittest.TestCase):
    def _run(self, d):
        args = ["--manifest", f"{d}/m.csv", "--table", f"{d}/t.md", "--out-config", f"{d}/c.yaml",
                "--sigma-scales", "0.25", "1.0", "--lams", "0.3", "--refs", "circle", "gp0",
                "--seeds", "0", "1", "--S", "16", "--U", "5", "--steps", "3", "--no-baselines"]
        self.assertEqual(tune.main(args), 0)
        return read_manifest(f"{d}/m.csv"), Path(f"{d}/c.yaml").read_text()

    def test_tiny_grid_runs_and_is_deterministic(self):
        with tempfile.TemporaryDirectory() as d1, tempfile.TemporaryDirectory() as d2:
            rows, cfg1 = self._run(d1)
            _, cfg2 = self._run(d2)
            self.assertEqual(len(rows), 2 * 1 * 2 * 2)
            r = rows[0]
            self.assertEqual((r["kind"], r["model"], r["policy"]), ("eval", "exact", "fixed"))
            self.assertIn("sigma_scale=", r["notes"])
            self.assertTrue(r["rmse_pos"] and r["rmse_att"])

            def body(t):
                return [ln for ln in t.splitlines() if not ln.startswith("#")]

            self.assertEqual(body(cfg1), body(cfg2))
            c = tune.load_mppi_config(Path(d1) / "c.yaml")
            self.assertTrue(c.cost_norm)
            self.assertTrue((Path(d1) / "t.md").read_text().startswith("# MPPI"))


if __name__ == "__main__":
    unittest.main()
