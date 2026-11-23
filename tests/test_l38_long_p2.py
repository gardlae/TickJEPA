"""L-38 (D-036 a): configs/train_g1_cpu_long_p2.yaml, the D-031 long recipe with the L-23 P2 prober.

Pins (a) the config loads with the P2 prober_opts, (b) every other field equals train_g1_cpu_long.yaml's
(so the two recipes cannot drift apart) and D-035 holds, (c) its hash differs from the long config's and
no jepa_from is set, (d) a tiny smoke run of that config WITHOUT --jepa-from trains stage 1 and the P2
prober and records jepa_p2, and (e) a stopped and resumed tiny run keeps prober_opts and matches the
uninterrupted one. Tiny in-test data (as tests/test_train_resume.py); everything goes to temp dirs.
"""

import contextlib
import dataclasses
import io
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from latmpc import manifest as mf
from latmpc.config import config_hash, load_yaml, to_dict
from latmpc.data.gen import DataGenConfig, generate
from latmpc.train import RESUME_FILE, TrainConfig, load_model, train
from latmpc.train import main as train_main

EXP = Path(__file__).resolve().parents[1]
LONG = EXP / "configs" / "train_g1_cpu_long.yaml"
LONG_P2 = EXP / "configs" / "train_g1_cpu_long_p2.yaml"
P2_PREVIEW = EXP / "configs" / "train_g1_cpu_p2.yaml"
P2 = dict(thrust_gain=True, drag=True, motor_lag=True)
TINY = dict(batch=64, steps=12, warmup=3, total=12, prober_steps=8, n_proj=16)   # sizes only


def _notes(row):
    return dict(kv.split("=", 1) for kv in row["notes"].split("; ") if "=" in kv)


def _tiny():
    """The long P2 config with only the sizes shrunk (prober_opts, model, lr etc. as in the file)."""
    return dataclasses.replace(load_yaml(LONG_P2, TrainConfig), **TINY)


class TestLongP2Config(unittest.TestCase):
    def test_loads_with_p2(self):
        c = load_yaml(LONG_P2, TrainConfig)
        c.validate()
        self.assertEqual(c.prober_opts, P2)
        self.assertEqual(c.prober_opts, load_yaml(P2_PREVIEW, TrainConfig).prober_opts)
        self.assertEqual(c.model, "jepa")
        self.assertEqual((c.name, c.batch, c.steps, c.prober_steps, c.warmup, c.total),
                         ("g1long", 512, 10000, 5000, 2000, 10000))

    def test_equals_long_recipe_except_prober_opts(self):
        long, p2 = to_dict(load_yaml(LONG, TrainConfig)), to_dict(load_yaml(LONG_P2, TrainConfig))
        self.assertEqual(set(long), set(p2))
        for k in long:
            if k != "prober_opts":
                self.assertEqual(p2[k], long[k], k)
        self.assertEqual(long["prober_opts"], {})
        # the YAML files themselves list the same keys (no field left to a default in one of them)
        raw_l = yaml.safe_load(LONG.read_text(encoding="utf-8"))
        raw_p = yaml.safe_load(LONG_P2.read_text(encoding="utf-8"))
        self.assertEqual(set(raw_p) - {"prober_opts"}, set(raw_l))

    def test_d035_lambda_times_batch(self):
        c = load_yaml(LONG_P2, TrainConfig)
        self.assertAlmostEqual(c.lam_sig * c.batch, 0.02 * 2048, places=9)

    def test_hash_differs_and_no_jepa_from(self):
        long, p2 = load_yaml(LONG, TrainConfig), load_yaml(LONG_P2, TrainConfig)
        self.assertNotEqual(config_hash(p2), config_hash(long))
        self.assertEqual(config_hash(dataclasses.replace(p2, prober_opts={})), config_hash(long))
        self.assertEqual(p2.jepa_from, "")
        self.assertNotIn("jepa_from", yaml.safe_load(LONG_P2.read_text(encoding="utf-8")))

    def test_rejects_non_jepa_models(self):
        for m in ("pred", "pred_phys"):
            with self.assertRaises(ValueError, msg=m):
                dataclasses.replace(load_yaml(LONG_P2, TrainConfig), model=m).validate()


class TestLongP2Smoke(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.d = Path(cls.tmp.name)
        cls.h5 = generate(DataGenConfig(name="t", n_episodes=10, episode_s=2.5, p_mppi=0.0),
                          d / "data.h5", manifest_path=d / "data-manifest.csv")
        cls.yaml = d / "long_p2_tiny.yaml"
        cls.yaml.write_text(yaml.safe_dump(to_dict(_tiny()), sort_keys=False), encoding="utf-8")
        cls.man, cls.ck = d / "m.csv", d / "g1long-jepa_p2-s0.pt"
        with contextlib.redirect_stderr(io.StringIO()):
            rc = train_main(["--config", str(cls.yaml), "--data", str(cls.h5), "--model", "jepa", "--seed", "0",
                             "--ckpt", str(cls.ck), "--manifest", str(cls.man)])      # no --jepa-from
        assert rc == 0, rc
        cls.rows = [r for r in mf.read_manifest(cls.man) if r["kind"] == "train"]
        cls.blob = torch.load(cls.ck, map_location="cpu", weights_only=False)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_row_matches_flags(self):
        self.assertEqual(len(self.rows), 1)
        row = self.rows[0]
        n = _notes(row)
        self.assertEqual(row["model"], "jepa_p2")
        self.assertEqual(n["prober_opts"], "thrust_gain,drag,motor_lag")
        self.assertEqual(row["config_hash"], config_hash(_tiny()))      # no jepa_from entered the hash
        self.assertNotIn("jepa_from", n)
        self.assertNotIn("jepa_from_ckpt", n)
        self.assertEqual(n["ckpt"], str(self.ck))

    def test_stage1_and_prober_ran(self):
        n = _notes(self.rows[0])
        for k in ("pred_first", "pred_final", "sigreg_first", "sigreg_final", "lam_sig",
                  "prober_loss_first", "prober_loss_final"):
            self.assertIn(k, n)
        self.assertEqual(len(self.blob["loss_hist"]), TINY["steps"])          # stage 1 from scratch
        self.assertEqual(len(self.blob["prober_loss_hist"]), TINY["prober_steps"])
        self.assertNotEqual(n["loss_first"], n["prober_loss_first"])          # loss_* is stage 1's, not a refit's

    def test_checkpoint_stores_p2(self):
        b = self.blob
        self.assertEqual(b["model"], "jepa")
        self.assertEqual(b["prober_opts"], P2)
        self.assertEqual(b["jepa_from"], "")
        self.assertEqual(b["config"]["prober_opts"], P2)
        m = load_model(self.ck)
        self.assertEqual(m.name, "jepa_p2")
        self.assertTrue(m.prober.thrust_gain and m.prober.drag and m.prober.motor_lag)

    def test_resume_keeps_prober_opts(self):
        """Stopped in stage 1 and in the prober, then finished: same weights and P2 flags as the
        uninterrupted run above."""
        man, ck, rdir = self.d / "r.csv", self.d / "r.pt", self.d / "resume"
        for want in (("stage1", 5), ("prober", 3), None):
            hook = (lambda st, k, w=want: (st, k) == w) if want else None
            s = train(_tiny(), self.h5, manifest_path=man, ckpt_path=ck, resume_dir=rdir, stop_hook=hook)
            self.assertEqual(bool(s["stopped"]), want is not None)
        self.assertFalse((rdir / RESUME_FILE).exists())
        b = torch.load(ck, map_location="cpu", weights_only=False)
        self.assertEqual(b["prober_opts"], P2)
        self.assertEqual(b["config"]["prober_opts"], P2)
        for part in self.blob["state"]:
            for k, v in self.blob["state"][part].items():
                self.assertLessEqual((v.double() - b["state"][part][k].double()).abs().max().item(), 1e-6, k)
        rows = mf.read_manifest(man)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["model"], "jepa_p2")
        self.assertEqual(rows[0]["config_hash"], self.rows[0]["config_hash"])
        self.assertEqual(_notes(rows[0])["chunks"], "3")
        self.assertEqual(_notes(rows[0])["prober_opts"], "thrust_gain,drag,motor_lag")


if __name__ == "__main__":
    unittest.main()
