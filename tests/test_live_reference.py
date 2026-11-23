"""L-47: the episode loop flies the calibrated references (D-024 c) unless a config says otherwise.

Before L-47, ``run_from_config`` called ``gp_reference`` without kernels, so every LIVE and
device-point episode tracked ``DEFAULT_KERNELS`` (mean speed 0.34 m/s) while the training data
fly ``CALIBRATED_KERNELS`` (2.0 m/s, results/ref_calibration.md).
"""

import tempfile
import unittest
from pathlib import Path

import numpy as np

from latmpc import manifest as mf
from latmpc.runtime.loop import TICK_DT, episode_reference, run_from_config
from latmpc.sim import load_nominal
from latmpc.sim.refgen import CALIBRATED_KERNELS, DEFAULT_KERNELS, gp_reference

NOM = load_nominal()
N = 200
CFGS = Path(__file__).resolve().parents[1] / "configs"


def mean_speed(kernels_cfg, seeds=range(20), episode_s=10.0):
    """Seed mean of the time-mean |v|, the calibration's statistic (results/ref_calibration.md)."""
    n = int(round(episode_s / TICK_DT))
    return float(np.mean([np.linalg.norm(episode_reference({**kernels_cfg, "ref_seed": s}, n, NOM)[0].v,
                                          axis=1).mean() for s in seeds]))


class TestEpisodeReference(unittest.TestCase):
    def test_default_is_the_calibrated_reference_of_the_data_generator(self):
        ref, label = episode_reference({"ref_seed": 7}, N, NOM)
        want = gp_reference(7, N, CALIBRATED_KERNELS, params=NOM, dt=TICK_DT)
        self.assertEqual(label, "calibrated")
        np.testing.assert_array_equal(ref.x_ref, want.x_ref)
        np.testing.assert_array_equal(ref.a_ref, want.a_ref)

    def test_data_config_kernels_equal_the_default(self):
        import yaml
        k = yaml.safe_load((CFGS / "data_5k.yaml").read_text())["kernels"]
        ref, label = episode_reference({"ref_seed": 3, "kernels": k}, N, NOM)
        self.assertEqual(label, "config")
        np.testing.assert_array_equal(ref.x_ref, episode_reference({"ref_seed": 3}, N, NOM)[0].x_ref)

    def test_default_string_reproduces_the_pre_l47_reference(self):
        ref, label = episode_reference({"ref_seed": 5, "kernels": "default"}, N, NOM)
        old = gp_reference(5, N, params=NOM, dt=TICK_DT)     # the call the loop made before L-47
        self.assertEqual(label, "default")
        np.testing.assert_array_equal(ref.x_ref, old.x_ref)
        np.testing.assert_array_equal(ref.x_ref,
                                      gp_reference(5, N, DEFAULT_KERNELS, params=NOM, dt=TICK_DT).x_ref)

    def test_mean_speed_matches_the_calibration(self):
        self.assertAlmostEqual(mean_speed({}), 2.0, delta=0.2)
        self.assertLess(mean_speed({"kernels": "default"}), 0.5)

    def test_bad_string_is_refused(self):
        with self.assertRaises(ValueError):
            episode_reference({"kernels": "calibrated"}, N, NOM)


class TestRowNotes(unittest.TestCase):
    def test_the_loop_flies_the_calibrated_reference(self):
        from unittest import mock
        from latmpc.runtime import loop
        seen = {}

        def fake(model, cfg, policy, clock, ref, params, **kw):
            seen["ref"], seen["notes"] = ref, kw["notes"]
            return "ok"

        with mock.patch.object(loop, "run_episode", fake):
            loop.run_from_config(CFGS / "episode_smoke.yaml", overrides=["ref_seed=4"])
        n = len(seen["ref"].t)
        np.testing.assert_array_equal(seen["ref"].x_ref,
                                      gp_reference(4, n, CALIBRATED_KERNELS, params=NOM, dt=TICK_DT).x_ref)
        self.assertIn("ref_kernels=calibrated", seen["notes"])

    def test_the_row_says_which_reference_it_flew(self):
        for override, want in ((None, "ref_kernels=calibrated"), (["kernels=default"], "ref_kernels=default")):
            with tempfile.TemporaryDirectory() as d:
                run_from_config(CFGS / "episode_smoke.yaml", Path(d) / "m.csv", None, overrides=override)
                notes = mf.read_manifest(Path(d) / "m.csv")[0]["notes"]
                self.assertIn(want, notes)


if __name__ == "__main__":
    unittest.main()
