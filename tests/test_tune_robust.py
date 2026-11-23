"""L-08d: robust MPPI re-tune (``latmpc.plan.tune --robust``): latency hold, mismatch draws,
bracket / selection rules and the tiny-grid CLI (temp manifest)."""

import math
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import torch

from latmpc.manifest import read_manifest
from latmpc.plan import MPPIConfig
from latmpc.plan import tune
from latmpc.sim.quad import load_nominal

TINY = MPPIConfig(S=16, U=5, cost_norm=True, use_cuda_graphs=False, sigma_scale=0.25, lam=0.1, seed=3)
INF = float("inf")


def _r(v):
    return {"rmse_pos": v, "rmse_att": 0.0}


class TestDelayLine(unittest.TestCase):
    def test_zero_delay_passes_through(self):
        line = tune.DelayLine(0, torch.zeros(4))
        a = torch.ones(4)
        self.assertTrue(torch.equal(line.push(a), a))

    def test_hold_then_delayed(self):
        a0 = torch.full((4,), 7.0)
        line = tune.DelayLine(2, a0)
        out = [line.push(torch.full((4,), float(k))) for k in range(5)]
        self.assertEqual([float(o[0]) for o in out], [7.0, 7.0, 0.0, 1.0, 2.0])

    def test_negative_delay_rejected(self):
        with self.assertRaises(ValueError):
            tune.DelayLine(-1, torch.zeros(4))


class TestEpisode(unittest.TestCase):
    def test_zero_latency_nominal_equals_l08b_loop(self):
        a = tune.run_episode(TINY, "circle", 3)
        b = tune.run_delayed_episode(TINY, "circle", 3, load_nominal(), 0)
        self.assertEqual((a["rmse_pos"], a["rmse_att"]), (b["rmse_pos"], b["rmse_att"]))

    def test_deterministic_and_latency_matters(self):
        p = tune.draw_plant(0)
        r1 = tune.run_delayed_episode(TINY, "gpc", 3, p, 1, ref_seed=0)
        r1b = tune.run_delayed_episode(TINY, "gpc", 3, tune.draw_plant(0), 1, ref_seed=0)
        r2 = tune.run_delayed_episode(TINY, "gpc", 3, p, 2, ref_seed=0)
        self.assertEqual(r1["rmse_pos"], r1b["rmse_pos"])
        self.assertNotEqual(r1["rmse_pos"], r2["rmse_pos"])
        self.assertEqual(r1["ref_label"], "gpc0")

    def test_plant_randomised_planner_nominal(self):
        nom = load_nominal()
        p0, p0b, p1 = tune.draw_plant(0), tune.draw_plant(0), tune.draw_plant(1)
        self.assertEqual(p0, p0b)
        self.assertNotEqual(p0.mass, nom.mass)
        self.assertNotEqual(p0.mass, p1.mass)
        from latmpc.models import baselines
        seen = []

        class Rec(baselines.NominalPhysics):
            def __init__(self, *a, **k):
                super().__init__(*a, **k)
                seen.append(self)

        with mock.patch.object(baselines, "NominalPhysics", Rec):
            tune.run_delayed_episode(TINY, "circle", 1, p0, 1)
        self.assertEqual(len(seen), 1)
        self.assertEqual(seen[0].params, nom)

    def test_streams_differ(self):
        self.assertNotEqual(tune.draw_mppi_seed(0), tune.derive_seed(0, tune.STREAM_PLANT))
        self.assertNotEqual(tune.draw_mppi_seed(0), tune.draw_mppi_seed(1))


class TestRules(unittest.TestCase):
    S, L = (0.03, 0.1, 1.0), (0.003, 0.03, 1.0)

    def test_bracket(self):
        b = tune.bracket(tune.cell_key(0.1, 0.03), self.S, self.L)
        self.assertTrue(b["interior"])
        self.assertEqual(b["edges"], [])
        b = tune.bracket(tune.cell_key(0.03, 1.0), self.S, self.L)
        self.assertFalse(b["interior"])
        self.assertEqual(len(b["edges"]), 2)
        self.assertIn("sigma_scale low edge", b["edges"][0])
        self.assertIn("= stated range limit", b["edges"][0])
        b = tune.bracket(tune.cell_key(0.3, 0.1), (0.1, 0.2, 0.3), (0.01, 0.1, 0.3))
        self.assertTrue(all("inside the stated range" in e for e in b["edges"]))
        self.assertTrue(tune.bracket(tune.cell_key(0.1, 0.03), (0.03, 0.1), (0.03,))["degenerate"])

    def test_stats_count_divergence(self):
        res = {("circle", "s0d1"): _r(0.1), ("circle", "s1d1"): _r(INF), ("gpc", "s0d1"): _r(0.3)}
        st = tune.robust_stats(res)
        self.assertEqual((st["mean"], st["n_div"], st["n"]), (INF, 1, 3))
        self.assertAlmostEqual(st["mean_finite"], 0.2)
        ok = tune.robust_stats({("circle", "a"): _r(0.1), ("circle", "b"): _r(0.3)})
        self.assertAlmostEqual(ok["mean"], 0.2)
        self.assertAlmostEqual(ok["spread"], math.sqrt(0.02))

    def test_pick(self):
        st = lambda m, nd=0, mf=0.0: {"mean": m, "spread": 0.0, "n_div": nd, "n": 4, "mean_finite": mf}  # noqa: E731
        self.assertEqual(tune.pick_robust({"a": st(0.2), "b": st(0.1), "c": st(INF, 1, 0.01)}), "b")
        self.assertEqual(tune.pick_robust({"a": st(0.1), "b": st(0.1)}), "a")
        self.assertEqual(tune.pick_robust({"a": st(INF, 2, 0.1), "b": st(INF, 1, 0.5), "c": st(INF, 1, 0.3)}), "c")

    def test_fallback_never_bracketed(self):
        br = {"interior": True, "degenerate": False, "edges": []}
        ok = {"mean": 0.1, "spread": 0.0, "n_div": 0, "n": 4, "mean_finite": 0.1}
        bad = {"mean": INF, "spread": 0.0, "n_div": 4, "n": 4, "mean_finite": INF}
        self.assertTrue(tune.robust_bracketed(ok, br))
        self.assertFalse(tune.robust_bracketed(bad, br))
        self.assertFalse(tune.robust_bracketed(ok, {"interior": False, "degenerate": False, "edges": ["x"]}))

    def test_near_set_se_over_seeds(self):
        # two delays per seed are correlated: averaged per seed before the SE
        self.assertEqual(tune._seed_of(("circle", "s3d2")), "s3")
        a = {(r, f"s{i}d{d}"): _r(0.1) for r in ("circle", "gpc") for i in range(3) for d in (1, 2)}
        b = {k: _r(0.1 + (0.01 if k[1].startswith("s0") else 0.0) + (0.001 if k[1].endswith("d2") else 0.0))
             for k in a}
        self.assertEqual(tune.near_set({"a": a, "b": b}, "a"), ["a", "b"])

    def test_paired_and_near(self):
        a = {("circle", f"s{i}"): _r(0.10 + 0.001 * i) for i in range(4)}
        b = {("circle", f"s{i}"): _r(0.12 + 0.001 * i) for i in range(4)}
        b[("circle", "s3")] = _r(INF)
        p = tune.paired_diff(a, b, "circle")
        self.assertEqual((p["n"], p["excluded"], p["wins"]), (3, 1, 3))
        self.assertAlmostEqual(p["mean"], -0.02)
        c = {k: _r(v["rmse_pos"] + (0.001 if k[1] in ("s0", "s2") else -0.001)) for k, v in a.items()}
        grid = {"a": a, "c": c, "far": {k: _r(v["rmse_pos"] + 0.05) for k, v in a.items()}}
        self.assertEqual(tune.near_set(grid, "a"), ["a", "c"])


class TestRobustCLI(unittest.TestCase):
    def test_tiny_grid(self):
        with tempfile.TemporaryDirectory() as d:
            args = ["--robust", "--manifest", f"{d}/m.csv", "--table", f"{d}/t.md", "--out-config", f"{d}/c.yaml",
                    "--sigma-scales", "0.1", "1.0", "--lams", "0.03", "0.3", "--refs", "circle", "gpc",
                    "--seeds", "0", "--delays", "1", "2", "--S", "16", "--U", "5", "--steps", "2",
                    "--no-estimate"]
            self.assertEqual(tune.main(args), 0)
            rows = read_manifest(f"{d}/m.csv")
            self.assertEqual(len(rows), (4 + 2) * 2 * 2)
            prefix = rows[0]["run_id"].split("-s0.1_l0.03-")[0]
            self.assertTrue(all(r["run_id"].startswith(prefix + "-") for r in rows))
            self.assertEqual(len({r["run_id"] for r in rows}), len(rows))
            r = rows[0]
            self.assertEqual((r["kind"], r["model"], r["policy"], r["clock"]), ("eval", "nominal", "fixed", "constant"))
            self.assertIn("latency_steps=1", r["notes"])
            self.assertEqual({x["ref_id"] for x in rows}, {"circle", "gpc0"})
            self.assertTrue(any("-tableII-" in x["run_id"] for x in rows))
            self.assertTrue(any("-lam100motor-" in x["run_id"] for x in rows))
            # baselines run the identical draws (same MPPI noise seed in the hash inputs' notes)
            seeds = {x["notes"].split("mppi_seed=")[1].split(";")[0] for x in rows}
            self.assertEqual(len(seeds), 1)
            t = Path(f"{d}/t.md").read_text()
            self.assertIn("L-08d", t)
            self.assertIn("Not bracketed", t)          # a 2x2 grid cannot bracket
            self.assertIn("Paired differences", t)
            self.assertIn(prefix, t)
            cfg_text = Path(f"{d}/c.yaml").read_text()
            self.assertTrue(cfg_text.startswith("# PROVISIONAL"))
            self.assertIn("L-08d", cfg_text)
            c = tune.load_mppi_config(f"{d}/c.yaml")
            self.assertEqual((c.U, c.cost_norm, c.noise_space), (5, True, "wrench"))
            self.assertIn((c.sigma_scale, c.lam), [(s, l) for s in (0.1, 1.0) for l in (0.03, 0.3)])
            self.assertIn(f"{prefix}-{tune.cell_key(c.sigma_scale, c.lam)}-*", cfg_text)


class TestTruePlanner(unittest.TestCase):
    """L-08e: ``--planner true`` gives MPPI the plant draw's own parameters."""

    def test_planner_params(self):
        nom = load_nominal()
        p = tune.draw_plant(0)
        self.assertNotEqual(p.mass, nom.mass)
        true_m = tune.planner_model(p, "true")
        self.assertEqual(true_m.params.mass, p.mass)
        self.assertEqual(tuple(true_m.params.inertia), tuple(p.inertia))
        self.assertEqual(true_m.params, p)
        default_m = tune.planner_model(p)
        self.assertEqual(default_m.params.mass, nom.mass)
        self.assertEqual(tuple(default_m.params.inertia), tuple(nom.inertia))
        self.assertEqual(default_m.params, nom)
        self.assertEqual(true_m.sim.dt_sim, default_m.sim.dt_sim)
        with self.assertRaises(ValueError):
            tune.planner_model(p, "other")

    def test_episode_builds_planner_from_flown_draw(self):
        p = tune.draw_plant(1)
        seen = []
        real = tune.ExactQuadModel

        class Rec(real):
            def __init__(self, params, *a, **k):
                super().__init__(params, *a, **k)
                seen.append(params)

        with mock.patch.object(tune, "ExactQuadModel", Rec):
            tune.run_delayed_episode(TINY, "circle", 1, p, 1, planner="true")
        self.assertEqual(seen, [p])

    def test_nominal_plant_modes_agree(self):
        nom = load_nominal()
        a = tune.run_delayed_episode(TINY, "circle", 3, nom, 1)
        b = tune.run_delayed_episode(TINY, "circle", 3, nom, 1, planner="true")
        self.assertEqual((a["rmse_pos"], a["rmse_att"]), (b["rmse_pos"], b["rmse_att"]))

    def test_cli_rows(self):
        with tempfile.TemporaryDirectory() as d:
            common = ["--robust", "--sigma-scales", "0.1", "--lams", "0.3", "--refs", "circle",
                      "--seeds", "0", "--delays", "1", "--S", "16", "--U", "5", "--steps", "2",
                      "--no-estimate", "--no-baselines"]
            self.assertEqual(tune.main(common + ["--manifest", f"{d}/n.csv", "--table", f"{d}/n.md",
                                                 "--out-config", f"{d}/n.yaml"]), 0)
            self.assertEqual(tune.main(common + ["--planner", "true", "--manifest", f"{d}/t.csv",
                                                 "--table", f"{d}/t.md", "--out-config", f"{d}/t.yaml"]), 0)
            (rn,), (rt,) = read_manifest(f"{d}/n.csv"), read_manifest(f"{d}/t.csv")
            self.assertEqual(rn["model"], "nominal")
            self.assertTrue(rn["notes"].startswith("L-08d") and "planner=NominalPhysics" in rn["notes"])
            self.assertEqual(rt["model"], "exact")
            self.assertTrue(rt["notes"].startswith("L-08e") and "planner=true" in rt["notes"])
            self.assertNotEqual(rn["config_hash"], rt["config_hash"])
            self.assertTrue(Path(f"{d}/n.md").read_text().startswith("# MPPI robust re-tune"))
            t = Path(f"{d}/t.md").read_text()
            self.assertTrue(t.startswith("## L-08e"))
            self.assertIn("### Grid: selection score", t)
            self.assertIn("L-08e", Path(f"{d}/t.yaml").read_text())


if __name__ == "__main__":
    unittest.main()
