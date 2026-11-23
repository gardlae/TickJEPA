"""L-06b: train.py / eval.py CLI round-trip on a tiny in-test dataset (CPU).

The dataset is built with ``latmpc.data.gen.generate`` (10 episodes x 4.5 s, geometric
controller only), so the K = 60 eval windows exist. Every manifest row goes to a temp
manifest; nothing is written under runs/ or to manifest.csv.
"""

import json
import tempfile
import unittest
from pathlib import Path

from latmpc import manifest as mf
from latmpc.config import config_hash, load_yaml
from latmpc.data.gen import DataGenConfig, generate
from latmpc.eval import main as eval_main
from latmpc.eval import ratios
from latmpc.models.baselines import NominalPhysics, PredictiveGRU
from latmpc.models.prober import JEPAModel
from latmpc.train import TrainConfig, apply_overrides, load_model
from latmpc.train import main as train_main

EXP = Path(__file__).resolve().parents[1]
SMOKE = EXP / "configs" / "train_smoke.yaml"


def _notes(row):
    return dict(kv.split("=", 1) for kv in row["notes"].split("; ") if "=" in kv)


class TestTrainEvalCLI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        cls.manifest = d / "manifest.csv"
        cls.h5 = generate(DataGenConfig(name="t", n_episodes=10, episode_s=4.5, p_mppi=0.0),
                          d / "data.h5", manifest_path=cls.manifest)
        cfg = d / "train.yaml"
        cfg.write_text("name: t\nbatch: 64\nsteps: 60\nwarmup: 6\ntotal: 60\nprober_steps: 60\n"
                       "n_proj: 64\n", encoding="utf-8")
        cls.cfg = cfg
        cls.ckpts = {}
        for model in ("pred", "pred_phys", "jepa"):
            train_main(["--config", str(cfg), "--data", str(cls.h5), "--model", model,
                        "--manifest", str(cls.manifest), "--out", str(d / "ckpt")])
        rows = [r for r in mf.read_manifest(cls.manifest) if r["kind"] == "train"]
        cls.train_rows = {r["model"]: r for r in rows}
        for m, r in cls.train_rows.items():
            cls.ckpts[m] = _notes(r)["ckpt"]
        for ck in [cls.ckpts[m] for m in ("pred", "pred_phys", "jepa")] + ["nominal"]:
            eval_main(["--ckpt", ck, "--data", str(cls.h5), "--K", "60", "--manifest", str(cls.manifest),
                       "--out", str(d / "eval")])
        cls.eval_rows = {r["model"]: r for r in mf.read_manifest(cls.manifest) if r["kind"] == "eval"}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_train_rows_and_loss_decreases(self):
        self.assertEqual(set(self.train_rows), {"pred", "pred_phys", "jepa"})
        for m, r in self.train_rows.items():
            n = _notes(r)
            self.assertLess(float(n["loss_final"]), float(n["loss_first"]), m)
            self.assertTrue(Path(n["ckpt"]).exists())
            self.assertEqual(r["seed"], "0")
            self.assertEqual(r["U"], "20")
            self.assertNotEqual(r["wall_s"], "")
            self.assertEqual(r["rmse_pos"], "")  # missing values stay empty
            cfg = apply_overrides(load_yaml(self.cfg, TrainConfig), m, None)
            self.assertEqual(r["config_hash"], config_hash(cfg))
        jn = _notes(self.train_rows["jepa"])   # PR #26 review: the two loss terms are logged separately
        for k in ("pred_first", "pred_final", "sigreg_first", "sigreg_final", "lam_sig"):
            self.assertIn(k, jn)
        self.assertNotIn("sigreg_final", _notes(self.train_rows["pred"]))
        lam = float(jn["lam_sig"])
        self.assertAlmostEqual(lam, 0.02)                                  # train_smoke.yaml
        for end in ("first", "final"):                                   # 10-step means are linear: loss = pred + lam * sigreg
            self.assertAlmostEqual(float(jn[f"loss_{end}"]), float(jn[f"pred_{end}"]) + lam * float(jn[f"sigreg_{end}"]),
                                   delta=1e-4 * max(1.0, abs(float(jn[f"loss_{end}"]))))
        self.assertLess(float(_notes(self.train_rows["jepa"])["prober_loss_final"]),
                        float(_notes(self.train_rows["jepa"])["prober_loss_first"]))

    def test_checkpoints_load_as_models(self):
        self.assertIsInstance(load_model(self.ckpts["jepa"]), JEPAModel)
        p = load_model(self.ckpts["pred_phys"])
        self.assertIsInstance(p, PredictiveGRU)
        self.assertTrue(p.phys_reg)
        self.assertIsInstance(load_model("nominal"), NominalPhysics)

    def test_eval_rows_and_results(self):
        self.assertEqual(set(self.eval_rows), {"pred", "pred_phys", "jepa", "nominal"})
        for m, r in self.eval_rows.items():
            self.assertEqual(r["U"], "60")
            self.assertGreater(float(r["rmse_pos"]), 0.0)
            self.assertGreaterEqual(float(r["rmse_att"]), 0.0)
            n = _notes(r)
            res = json.loads(Path(n["results"]).read_text())
            self.assertEqual(res["model"], m)
            for key in ("pos_rmse", "vel_rmse", "att_deg", "att_rms_deg", "e_rollout", "e_tf", "CR", "ER"):
                self.assertEqual(len(res["curves"][key]), 60, key)
            self.assertAlmostEqual(res["at_K"]["pos_rmse"], float(r["rmse_pos"]), places=9)
            # k = 1: the rollout IS the teacher-forced one-step prediction, so CR_1 = 1, ER_1 = e_1
            self.assertAlmostEqual(res["curves"]["CR"][0], 1.0, places=6)
            self.assertAlmostEqual(res["curves"]["ER"][0], res["curves"]["e_rollout"][0], places=12)
            self.assertTrue(Path(n["results"]).with_suffix(".md").exists())
            if m != "nominal":
                self.assertEqual(n["train_run"], self.train_rows[m]["run_id"])

    def test_ratios(self):
        """SkyJEPA Eq. 29-30: CR_k = rollout / teacher-forced error, ER_k = e_k - e_{k-1}."""
        import numpy as np
        cr, er = ratios(np.array([1.0, 2.0, 3.0, 8.0]), np.array([1.0, 1.0, 1.5, 2.0]))
        np.testing.assert_allclose(cr, [1, 2, 2, 4])
        np.testing.assert_allclose(er, [1, 1, 1, 5])

    def test_teacher_forced_uses_true_history(self):
        """With the exact simulator model, TF one-step error is tiny and CR_1 = 1 (k = 1 is the
        same prediction either way)."""
        import torch
        from latmpc.eval import teacher_forced, _state_err
        from latmpc.models.baselines import NominalPhysics
        from latmpc.data.dataset import windows
        ds = windows(self.h5, H=10, U=6, split="test")
        xh, ah, af, xf = (torch.stack(t) for t in zip(*[ds[i] for i in range(4)]))
        m = NominalPhysics()
        roll = m.rollout(xh, ah, af).double()
        tf = teacher_forced(m, xh, ah, af, xf).double()
        torch.testing.assert_close(tf[:, 0], roll[:, 0])                  # k = 1 identical
        self.assertTrue(torch.isfinite(_state_err(tf, xf.double())).all())

    def test_overrides_and_smoke_config(self):
        cfg = load_yaml(SMOKE, TrainConfig)
        cfg.validate()
        o = apply_overrides(cfg, "pred", 50)
        self.assertEqual((o.model, o.steps, o.total, o.warmup), ("pred", 50, 50, 5))
        self.assertNotEqual(config_hash(o), config_hash(cfg))
        with self.assertRaises(ValueError):
            apply_overrides(cfg, "bogus", None)


if __name__ == "__main__":
    unittest.main()
