"""L-42 (D-036 a ablations): the ``nominal_mhat`` eval model and the long-recipe P4 refit config.

(a) ``mass_from_history`` is L-23's scratch m_hat (mean over H of the summed commands, / g): it returns the
    vehicle's mass on a hover-thrust history, per window; (b) ``NominalMhatPhysics`` equals the exact model
    of the nominal platform with only the mass replaced by m_hat (inertia etc. nominal), and leaves its own
    nominal simulator in place; (c) ``latmpc.eval --ckpt nominal_mhat`` runs like ``--ckpt nominal`` on a
    tiny in-test dataset and appends one eval row with model ``nominal_mhat`` (no training run, its own
    config hash) that the paper's open-loop generator accepts; (d) ``configs/train_g1_cpu_long_p4.yaml`` is
    the long P2 config field for field plus ``zero_latent_residual``, its variant name is ``jepa_p4``, and a
    tiny stage-2-only refit with ``--jepa-from`` on a tiny P2 checkpoint records ``jepa_p4``. Everything
    goes to temp dirs; nothing touches runs/ or manifest.csv.
"""

import contextlib
import dataclasses
import io
import json
import tempfile
import unittest
from pathlib import Path

import torch
import yaml

from latmpc import manifest as mf
from latmpc.config import config_hash, load_yaml, to_dict
from latmpc.data.gen import DataGenConfig, generate
from latmpc.eval import main as eval_main
from latmpc.models.baselines import NominalMhatPhysics, NominalPhysics, mass_from_history
from latmpc.models.prober import check_prober_opts, variant_name
from latmpc.plan.mppi import ExactQuadModel
from latmpc.sim.quad import G, QuadSim, load_nominal
from latmpc.train import TrainConfig, load_model
from latmpc.train import main as train_main
from tests._release import needs

EXP = Path(__file__).resolve().parents[1]
LONG_P2 = EXP / "configs" / "train_g1_cpu_long_p2.yaml"
LONG_P4 = EXP / "configs" / "train_g1_cpu_long_p4.yaml"
P4 = dict(thrust_gain=True, drag=True, motor_lag=True, zero_latent_residual=True)
TINY = dict(batch=64, steps=12, warmup=3, total=12, prober_steps=8, n_proj=16)   # sizes only


def _notes(row):
    return dict(kv.split("=", 1) for kv in row["notes"].split("; ") if "=" in kv)


def _hover_state(B):
    x = torch.zeros(B, 18, dtype=torch.float64)
    x[:, 6:15] = torch.eye(3, dtype=torch.float64).reshape(9)
    return x


class TestMassFromHistory(unittest.TestCase):
    def test_hover_history_gives_the_mass(self):
        nom = load_nominal()
        masses = [0.65, nom.mass, 1.95]          # the ends of the +-50 % mass range and the nominal
        a = torch.stack([torch.full((10, 4), dataclasses.replace(nom, mass=m).hover_thrust(),
                                    dtype=torch.float64) for m in masses])
        mh = mass_from_history(a)
        self.assertEqual(tuple(mh.shape), (3,))
        for got, want in zip(mh.tolist(), masses):
            self.assertAlmostEqual(got, want, places=12)

    def test_mean_over_history_of_summed_commands(self):
        a = torch.rand(5, 10, 4, dtype=torch.float64, generator=torch.Generator().manual_seed(0)) * 8
        want = torch.stack([sum(a[b, h].sum() for h in range(10)) / 10 / G for b in range(5)])
        self.assertTrue(torch.allclose(mass_from_history(a), want, atol=1e-12))


class TestNominalMhatModel(unittest.TestCase):
    def setUp(self):
        self.nom = load_nominal()
        self.masses = [0.8, 1.6]
        B, H, U = 2, 10, 15
        g = torch.Generator().manual_seed(1)
        self.xh = _hover_state(B)[:, None].expand(B, H, 18).clone()
        hov = torch.tensor([dataclasses.replace(self.nom, mass=m).hover_thrust() for m in self.masses],
                           dtype=torch.float64)
        self.ah = hov[:, None, None].expand(B, H, 4).clone()
        self.af = hov[:, None, None] + 0.3 * torch.randn(B, U, 4, dtype=torch.float64, generator=g)

    def test_name_and_type(self):
        m = NominalMhatPhysics()
        self.assertEqual(m.name, "nominal_mhat")
        self.assertNotIn("-", m.name)            # paper.model_family splits manifest names at '-'
        self.assertIsInstance(m, NominalPhysics)
        self.assertEqual(m.cost_per_rollout_step()["params"], 0)

    def test_equals_nominal_with_mass_replaced(self):
        m = NominalMhatPhysics()
        out = m.rollout(self.xh, self.ah, self.af)
        for b, mass in enumerate(self.masses):
            ref = ExactQuadModel(dataclasses.replace(self.nom, mass=mass)).rollout(
                self.xh[b:b + 1], self.ah[b:b + 1], self.af[b:b + 1])
            self.assertTrue(torch.allclose(out[b:b + 1], ref, atol=1e-10), b)
        # the nominal model differs where the mass does
        nomout = NominalPhysics().rollout(self.xh, self.ah, self.af)
        self.assertGreater((nomout - out).abs().max().item(), 1e-3)

    def test_hover_history_holds_hover(self):
        """Hover commands for the true mass: m_hat = mass, so the model hovers in place."""
        U = 20
        m = NominalMhatPhysics()
        out = m.rollout(self.xh, self.ah, self.ah[:, :1].expand(2, U, 4))
        self.assertLess(out[..., 0:6].abs().max().item(), 1e-9)

    def test_nominal_sim_restored(self):
        m = NominalMhatPhysics()
        sim = m.sim
        m.rollout(self.xh, self.ah, self.af)
        self.assertIs(m.sim, sim)
        self.assertIsInstance(m.sim, QuadSim)
        self.assertIsNone(m.sim.n_params)        # still the single nominal parameter set

    def test_zero_history_does_not_raise(self):
        m = NominalMhatPhysics()
        out = m.rollout(self.xh, torch.zeros_like(self.ah), self.af)
        self.assertEqual(tuple(out.shape), (2, 15, 18))


class TestEvalNominalMhat(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = cls.d = Path(cls.tmp.name)
        cls.man = d / "manifest.csv"
        cls.h5 = generate(DataGenConfig(name="t", n_episodes=10, episode_s=4.5, p_mppi=0.0),
                          d / "data.h5", manifest_path=cls.man)
        with contextlib.redirect_stderr(io.StringIO()):
            for ck in ("nominal", "nominal_mhat"):
                rc = eval_main(["--ckpt", ck, "--data", str(cls.h5), "--K", "60", "--max-windows", "24",
                                "--manifest", str(cls.man), "--out", str(d / "eval")])
                assert rc == 0, rc
        cls.rows = {r["model"]: r for r in mf.read_manifest(cls.man) if r["kind"] == "eval"}

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_row_like_nominal(self):
        self.assertEqual(set(self.rows), {"nominal", "nominal_mhat"})
        r, n = self.rows["nominal_mhat"], self.rows["nominal"]
        self.assertEqual(r["U"], "60")
        self.assertEqual(_notes(r)["train_run"], "none")
        self.assertEqual(_notes(r)["windows"], _notes(n)["windows"])
        self.assertNotEqual(r["config_hash"], n["config_hash"])      # the ckpt string enters the hash
        self.assertGreater(float(r["rmse_pos"]), 0.0)
        self.assertNotEqual(r["rmse_pos"], n["rmse_pos"])

    def test_results_json(self):
        res = json.loads(Path(_notes(self.rows["nominal_mhat"])["results"]).read_text(encoding="utf-8"))
        self.assertEqual(res["model"], "nominal_mhat")
        self.assertEqual(res["config"]["ckpt"], "nominal_mhat")
        self.assertEqual(res["train_run_id"], "")
        self.assertEqual(len(res["curves"]["pos_rmse"]), 60)
        self.assertAlmostEqual(res["at_K"]["pos_rmse"], float(self.rows["nominal_mhat"]["rmse_pos"]), places=9)

    @needs("latmpc/analysis/paper.py")
    def test_paper_generator_accepts_row(self):
        """The registry entry openloop_nominal_mhat_pos_k60 queries kind=eval;model=nominal_mhat."""
        from latmpc.analysis import paper as P
        row = self.rows["nominal_mhat"]
        val, runs = P.openloop_pos_k60([row], "openloop_nominal_mhat_pos_k60")
        self.assertEqual(runs, [row["run_id"]])
        self.assertEqual(val, f"{float(row['rmse_pos']):.3g}")


class TestLongP4Config(unittest.TestCase):
    def test_loads_with_p4(self):
        c = load_yaml(LONG_P4, TrainConfig)
        c.validate()
        self.assertEqual(c.prober_opts, P4)
        self.assertEqual(variant_name(c.prober_opts), "jepa_p4")
        self.assertEqual(check_prober_opts(c.prober_opts), P4)
        self.assertEqual((c.name, c.model, c.jepa_from), ("g1long", "jepa", ""))

    def test_equals_long_p2_plus_zero_latent_residual(self):
        p2, p4 = to_dict(load_yaml(LONG_P2, TrainConfig)), to_dict(load_yaml(LONG_P4, TrainConfig))
        self.assertEqual(set(p2), set(p4))
        for k in p2:
            if k != "prober_opts":
                self.assertEqual(p4[k], p2[k], k)
        self.assertEqual(p4["prober_opts"], dict(p2["prober_opts"], zero_latent_residual=True))
        raw2 = yaml.safe_load(LONG_P2.read_text(encoding="utf-8"))
        raw4 = yaml.safe_load(LONG_P4.read_text(encoding="utf-8"))
        self.assertEqual(set(raw4), set(raw2))
        self.assertNotIn("jepa_from", raw4)
        self.assertNotEqual(config_hash(load_yaml(LONG_P4, TrainConfig)), config_hash(load_yaml(LONG_P2, TrainConfig)))

    def test_tiny_refit_on_p2_checkpoint_records_jepa_p4(self):
        """The header's runner command on a tiny P2 checkpoint: --jepa-from + prober_opts -> jepa_p4."""
        with tempfile.TemporaryDirectory() as t:
            d = Path(t)
            h5 = generate(DataGenConfig(name="t", n_episodes=6, episode_s=2.5, p_mppi=0.0),
                          d / "data.h5", manifest_path=d / "data-manifest.csv")
            ymls = {}
            for tag, path in (("p2", LONG_P2), ("p4", LONG_P4)):
                ymls[tag] = d / f"long_{tag}_tiny.yaml"
                ymls[tag].write_text(yaml.safe_dump(to_dict(dataclasses.replace(load_yaml(path, TrainConfig), **TINY)),
                                                    sort_keys=False), encoding="utf-8")
            man, ck2, ck4 = d / "m.csv", d / "g1long-jepa_p2-s0.pt", d / "g1long-jepa_p4-s0.pt"
            with contextlib.redirect_stderr(io.StringIO()):
                self.assertEqual(train_main(["--config", str(ymls["p2"]), "--data", str(h5), "--model", "jepa",
                                             "--seed", "0", "--ckpt", str(ck2), "--manifest", str(man)]), 0)
                self.assertEqual(train_main(["--config", str(ymls["p4"]), "--data", str(h5), "--model", "jepa",
                                             "--jepa-from", str(ck2), "--seed", "0", "--ckpt", str(ck4),
                                             "--manifest", str(man)]), 0)
            rows = [r for r in mf.read_manifest(man) if r["kind"] == "train"]
            self.assertEqual([r["model"] for r in rows], ["jepa_p2", "jepa_p4"])
            n4 = _notes(rows[1])
            self.assertEqual(n4["jepa_from"], rows[0]["run_id"])
            self.assertEqual(n4["prober_opts"], "thrust_gain,drag,motor_lag,zero_latent_residual")
            b2 = torch.load(ck2, map_location="cpu", weights_only=False)
            b4 = torch.load(ck4, map_location="cpu", weights_only=False)
            self.assertEqual(b4["prober_opts"], P4)
            for k, v in b2["state"]["jepa"].items():               # stage 1 frozen: the P2 JEPA, unchanged
                self.assertTrue(torch.equal(v, b4["state"]["jepa"][k]), k)
            self.assertEqual(load_model(ck4).name, "jepa_p4")


if __name__ == "__main__":
    unittest.main()
