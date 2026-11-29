"""The randomised-plant key of ``run_from_config`` (``plant: {randomise: table1}``, PREREG A1).

* off by default: an existing config gives the same row cfg, config hash, notes and metrics as before the key
  existed (pinned values recorded on the code before the key), and no pre-A1 frozen config sets the key;
* a seeded Table I draw is reproducible, differs across seeds and from the nominal platform;
* under the key the flown plant is ``draw_plant(seed)`` and ``exact`` is built with exactly those parameters;
  ``nominal`` keeps the nominal ones;
* the a_ref scale per belief (plant / nominal / mhat) and the realised-hold count;
* the notes fields and the row cfg's plant key.

Fast (CONSTANT clock, short episodes). A LIVE episode under the key runs only with ``LATMPC_SLOW=1``.
"""

from __future__ import annotations

import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

LM = Path(__file__).resolve().parents[1]
SLOW = os.environ.get("LATMPC_SLOW") == "1"
BASE = LM / "configs" / "prereg" / "base_episode.yaml"
SMOKE = LM / "configs" / "episode_smoke.yaml"
JEPA = LM / "weights" / "ckpt" / "g1long-jepa_p2-s0.pt"
CONST = 'clock={"mode": "CONSTANT", "synth": {"n": 50, "lam": 0.8, "m": 0.0, "mean_run": 1.0}}'
FAST = ["mppi.S=64", 'policy={"kind": "fixed", "S": 64, "U": 10}', CONST]
PLANT = 'plant={"randomise": "table1"}'

# Recorded 2026-11-19 on the code before the key (git 9cf9e5e), same overrides as below. The planner factor (2026-11-21) appends
# "; planner=python" to every episode row's notes (the config hashes are unchanged).
PINNED = {
    "smoke": ("c1b43762ff55", "config=episode_smoke.yaml; action_bounds=0..12.753; ref_kernels=calibrated; "
              "rmse_att in deg; run_hist={1: 1}; stale_frac=0.067; crashed=0; crash_rule=L-37; planner=python"),
    "base_nominal": ("84f0e7734fcb", "config=base_episode.yaml; prereg=v1; action_bounds=0..12.753; "
                     "ref_kernels=calibrated; rmse_att in deg; run_hist={}; stale_frac=0.033; crashed=0; "
                     "crash_rule=L-37; planner=python"),
}
PINNED_OV = {"smoke": (SMOKE, ["T_s=0.3"]),
             "base_nominal": (BASE, ["T_s=0.3", CONST, 'model={"kind": "nominal"}'])}


def _run(cfg, ov, td):
    """run_from_config with the manifest cfg and the built model / flown plant captured."""
    from latmpc.runtime import loop, model_factory
    cap = {}
    real_build, real_append, real_ep = model_factory.build, loop._manifest.append_row, loop.run_episode

    def build(*a, **k):
        cap["model"] = real_build(*a, **k)
        return cap["model"]

    def append(row, path, cfg=None, **k):
        cap["cfg"] = cfg
        return real_append(row, path, cfg=cfg, **k)

    def episode(*a, **k):
        cap["params"] = a[5]
        return real_ep(*a, **k)

    with mock.patch.object(model_factory, "build", build), mock.patch.object(loop._manifest, "append_row", append), \
            mock.patch.object(loop, "run_episode", episode):
        res = loop.run_from_config(cfg, Path(td) / "m.csv", overrides=list(ov))
    return res, cap


class TestOffByDefault(unittest.TestCase):
    def test_existing_configs_unchanged(self):
        with tempfile.TemporaryDirectory() as td:
            for name, (cfg, ov) in PINNED_OV.items():
                with self.subTest(cfg=name):
                    res, cap = _run(cfg, ov, td)
                    ch, notes = PINNED[name]
                    self.assertEqual(res.manifest_row["config_hash"], ch)
                    self.assertEqual(res.manifest_row["notes"], notes)
                    self.assertNotIn("plant", cap["cfg"])
                    self.assertNotIn("a_ref_scale", res.info)
                    # explicit null is off too, and gives the same episode
                    res2, _ = _run(cfg, ov + ["plant=null"], td)
                    self.assertEqual(res2.manifest_row["config_hash"], ch)
                    self.assertEqual(res2.metrics["rmse_pos"], res.metrics["rmse_pos"])

    def test_no_pre_a1_frozen_config_sets_the_key(self):
        for p in (LM / "configs" / "prereg").glob("*.yaml"):
            if "_l3_" in p.name:
                continue
            c = yaml.safe_load(p.read_text())
            with self.subTest(file=p.name):
                self.assertNotIn("plant", c)
                self.assertNotIn("plant", c.get("set") or {})

    def test_bad_key_raises(self):
        from latmpc.runtime.loop import run_from_config
        for bad in ('plant={"randomise": "table2"}', 'plant={}', 'plant={"randomise": "table1", "x": 1}'):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                run_from_config(BASE, None, overrides=["T_s=0.1", CONST, bad])


class TestDraw(unittest.TestCase):
    def test_reproducible_and_distinct(self):
        from latmpc.plan.tune import draw_plant
        from latmpc.sim.quad import load_nominal
        nom = load_nominal()
        a, b, c = draw_plant(3), draw_plant(3), draw_plant(4)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertNotEqual(a, nom)
        self.assertNotEqual(a.mass, nom.mass)


class TestUnderKey(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.runs = {}
        for kind, m in (("exact", '{"kind": "exact"}'), ("nominal", '{"kind": "nominal"}'),
                        ("jepa", '{"kind": "jepa", "ckpt": "%s"}' % JEPA)):
            if kind == "jepa" and not JEPA.exists():
                continue
            cls.runs[kind] = _run(BASE, ["T_s=0.8", "seed=1", PLANT, "model=" + m] + FAST, cls.td.name)

    @classmethod
    def tearDownClass(cls):
        cls.td.cleanup()

    def test_flown_plant_and_exact_oracle(self):
        from latmpc.plan.tune import draw_plant
        from latmpc.sim.quad import load_nominal
        nom, drawn = load_nominal(), draw_plant(1)
        for kind, (_, cap) in self.runs.items():
            with self.subTest(model=kind):
                self.assertEqual(cap["params"], drawn)            # the flown plant
        ex = self.runs["exact"][1]["model"]
        self.assertEqual(ex.params, drawn)                        # exact = oracle with the drawn params
        self.assertNotEqual(ex.params, nom)
        self.assertEqual(self.runs["nominal"][1]["model"].params, nom)   # NominalPhysics keeps nominal

    def test_a_ref_scale_per_belief(self):
        from latmpc.plan.tune import draw_plant
        from latmpc.sim.quad import load_nominal
        ratio = draw_plant(1).mass / load_nominal().mass
        sc = {k: np.asarray(r.info["a_ref_scale"]) for k, (r, _) in self.runs.items()}
        np.testing.assert_allclose(sc["exact"], ratio)
        np.testing.assert_allclose(sc["nominal"], 1.0)
        if "jepa" in sc:
            ticks = np.asarray(self.runs["jepa"][0].calls["tick"])
            np.testing.assert_allclose(sc["jepa"][ticks < 50], 1.0)    # before H = 10 model steps of history
            self.assertTrue((sc["jepa"][ticks >= 50] != 1.0).all())

    def test_notes_and_row_cfg(self):
        from latmpc.plan.tune import draw_plant
        from latmpc.sim.quad import load_nominal
        ratio = draw_plant(1).mass / load_nominal().mass
        belief = {"exact": "plant", "nominal": "nominal", "jepa": "mhat"}
        for kind, (res, cap) in self.runs.items():
            with self.subTest(model=kind):
                n = res.manifest_row["notes"]
                self.assertIn(f"; plant=table1; plant_draw=1; plant_mass_ratio={ratio:.4f}; "
                              f"a_ref_belief={belief[kind]}; max_hold_ticks=", n)
                self.assertRegex(n, r"max_hold_ticks=\d+; planner=python$")   # planner= is last
                self.assertEqual(cap["cfg"]["plant"], {"randomise": "table1"})


class TestHelpers(unittest.TestCase):
    def test_a_ref_scale(self):
        import torch
        from latmpc.models.baselines import MHAT_FLOOR, mass_from_history
        from latmpc.runtime.loop import a_ref_scale
        arm = {"plant_mass": 1.2, "nominal_mass": 0.8}
        ah = np.full((10, 4), 2.5)
        self.assertAlmostEqual(a_ref_scale({**arm, "belief": "plant"}, 0, ah, 10), 1.5)
        self.assertEqual(a_ref_scale({**arm, "belief": "nominal"}, 100, ah, 10), 1.0)
        self.assertEqual(a_ref_scale({**arm, "belief": "mhat"}, 49, ah, 10), 1.0)
        want = float(mass_from_history(torch.as_tensor(ah)[None])[0]) / 0.8
        self.assertAlmostEqual(a_ref_scale({**arm, "belief": "mhat"}, 50, ah, 10), want)
        self.assertAlmostEqual(a_ref_scale({**arm, "belief": "mhat"}, 50, np.zeros((10, 4)), 10), MHAT_FLOOR / 0.8)
        with self.assertRaises(ValueError):
            a_ref_scale({**arm, "belief": "true"}, 50, ah, 10)

    def test_max_hold_ticks(self):
        from latmpc.runtime.loop import max_hold_ticks
        self.assertEqual(max_hold_ticks([-1, -1, 0, 0, 0, 0], 5), 0)                    # start-up is not a hold
        self.assertEqual(max_hold_ticks([-1] * 9 + [0] * 3, 5), 3)                      # a late plan lands already old
        self.assertEqual(max_hold_ticks([0] * 8 + [7] * 4, 5), 2)                       # ticks 6..7; 8..11 fresh
        self.assertEqual(max_hold_ticks([0] * 12, 5), 6)


@unittest.skipUnless(SLOW, "LIVE episode under the plant key (spawns the plant process); set LATMPC_SLOW=1")
class TestLiveUnderKey(unittest.TestCase):
    def test_live_episode(self):
        with tempfile.TemporaryDirectory() as td:
            res, cap = _run(BASE, ["T_s=0.5", "seed=2", PLANT, 'clock={"mode": "LIVE"}', 'model={"kind": "exact"}',
                                   "mppi.S=64", 'policy={"kind": "fixed", "S": 64, "U": 10}'], td)
            from latmpc.plan.tune import draw_plant
            self.assertEqual(cap["params"], draw_plant(2))
            self.assertEqual(cap["model"].params, draw_plant(2))
            self.assertTrue(re.search(r"plant=table1; plant_draw=2; .*a_ref_belief=plant; max_hold_ticks=\d+",
                                      res.manifest_row["notes"]))


if __name__ == "__main__":
    unittest.main()
