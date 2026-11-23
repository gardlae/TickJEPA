"""L-23 (D-036 pending): the prober options (thrust gain, drag, motor lag, zero latents), the config
and checkpoint plumbing, the stage-2-only refit and the action-response check.

The defaults must leave behaviour unchanged, so the first tests pin that. Tests that need the real data
or the L-07p checkpoints skip when those files are absent. Manifests go to temp dirs.
"""

import json
import math
import os
import tempfile
import unittest
from pathlib import Path

import torch

from latmpc import manifest as mf
from latmpc.analysis import openloop as ol
from latmpc.analysis import response as rsp
from latmpc.config import config_hash, load_yaml, to_dict
from latmpc.data.gen import DataGenConfig, generate
from latmpc.models.jepa import JEPA
from latmpc.models.prober import JEPAModel, PIProber, variant_name
from latmpc.sim.quad import G, QuadParams, QuadSim, load_nominal
from latmpc.train import TrainConfig, load_model
from latmpc.train import main as train_main

EXP = Path(__file__).resolve().parents[1]
CFG = EXP / "configs"
# The real data and L-07p checkpoint are not committed: set LATMPC_DATA_5K / LATMPC_G1CPU_CKPT to point
# elsewhere; the defaults are the README's paths under the experiment.
DATA = Path(os.environ.get("LATMPC_DATA_5K", EXP / "runs" / "data" / "data_5k.h5"))
CKPT = Path(os.environ.get("LATMPC_G1CPU_CKPT", EXP / "runs" / "train" / "g1cpu-jepa-s0.pt"))
P2 = dict(thrust_gain=True, drag=True, motor_lag=True)
P4 = dict(P2, zero_latent_residual=True)


def _notes(row):
    return dict(kv.split("=", 1) for kv in row["notes"].split("; ") if "=" in kv)


def _inputs(B=6, H=10, U=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    x = torch.zeros(B, 18)
    x[:, 0:3] = torch.randn(B, 3, generator=g)
    x[:, 3:6] = torch.randn(B, 3, generator=g)
    x[:, 6:15] = torch.eye(3).reshape(9) + 0.05 * torch.randn(B, 9, generator=g)
    x[:, 15:18] = 0.3 * torch.randn(B, 3, generator=g)
    xh = x[:, None].repeat(1, H, 1)
    ah = 3.2 + 0.5 * torch.rand(B, H, 4, generator=g)
    af = 3.2 + 0.8 * torch.rand(B, U, 4, generator=g)
    s = torch.randn(B, U + 1, 16, generator=g)
    return xh, ah, af, s


def _randomise(prober, seed=1):
    g = torch.Generator().manual_seed(seed)
    for p in prober.parameters():
        p.data = 0.1 * torch.randn(p.shape, generator=g)


class TestDefaultsUnchanged(unittest.TestCase):
    def test_default_integrate_is_the_plain_step_loop(self):
        xh, ah, af, s = _inputs()
        pr = PIProber()
        _randomise(pr)
        ref, x = [], xh[:, -1]
        for k in range(af.shape[1]):
            x = pr.step(x, af[:, k], s[:, k])
            ref.append(x)
        ref = torch.stack(ref, 1)
        self.assertTrue(torch.equal(pr.integrate(xh[:, -1], af, s), ref))
        self.assertTrue(torch.equal(pr.integrate(xh[:, -1], af, s, a_hist=ah), ref))
        self.assertEqual(pr.opts(), {})
        self.assertFalse(any(k.startswith(("gain", "drag")) for k in pr.state_dict()))   # same keys as before

    @unittest.skipUnless(CKPT.exists() and DATA.exists(),
                         f"L-07p checkpoint ({CKPT}) or data ({DATA}) absent; set LATMPC_G1CPU_CKPT / LATMPC_DATA_5K")
    def test_real_checkpoint_rollout_is_the_plain_step_loop(self):
        from latmpc.data.dataset import windows
        m = load_model(CKPT)
        self.assertEqual(m.name, "jepa")
        ds = windows(DATA, 10, 20, split="test")
        xh, ah, af, _ = (torch.stack(t) for t in zip(*[ds[i] for i in range(0, len(ds), max(1, len(ds) // 32))][:32]))
        with torch.no_grad():
            s = m.jepa.latents(xh, ah, af)[:, :-1]
            x, ref = xh[:, -1], []
            for k in range(af.shape[1]):
                x = m.prober.step(x, af[:, k], s[:, k])
                ref.append(x)
            self.assertTrue(torch.equal(m.rollout(xh, ah, af), torch.stack(ref, 1)))

    def test_names(self):
        self.assertEqual(variant_name({}), "jepa")
        self.assertEqual(variant_name(P2), "jepa_p2")
        self.assertEqual(variant_name(P4), "jepa_p4")
        self.assertEqual(variant_name({"drag": True}), "jepa_drag")
        self.assertEqual(variant_name({"motor_lag": True, "thrust_gain": True}), "jepa_gain_lag")
        self.assertEqual(JEPAModel().name, "jepa")
        self.assertEqual(JEPAModel(prober=PIProber(**P2)).name, "jepa_p2")
        with self.assertRaises(ValueError):
            variant_name({"dragg": True})

    def test_flagged_prober_needs_history(self):
        xh, ah, af, s = _inputs()
        with self.assertRaises(ValueError):
            PIProber(**P2).integrate(xh[:, -1], af, s)
        PIProber(drag=True).integrate(xh[:, -1], af, s)      # drag alone needs no history


class TestOptions(unittest.TestCase):
    def test_gain_is_one_at_init_and_trajectory_is_default(self):
        xh, ah, af, s = _inputs()
        pg = PIProber(thrust_gain=True)
        self.assertTrue(torch.equal(pg.gain(s[:, 0], ah), torch.ones(len(xh), 1)))
        base = PIProber().integrate(xh[:, -1], af, s)
        got = pg.integrate(xh[:, -1], af, s, a_hist=ah)
        torch.testing.assert_close(got, base, atol=1e-6, rtol=0)

    def test_gain_responds_to_history_thrust(self):
        xh, ah, af, s = _inputs()
        pr = PIProber(**P2)
        _randomise(pr)
        g1, g2 = pr.gain(s[:, 0], ah), pr.gain(s[:, 0], ah * 1.4)
        self.assertGreater(float((g1 - g2).abs().max()), 1e-4)
        self.assertTrue(bool((g1 > 0).all()))
        a1 = pr.integrate(xh[:, -1], af, s, a_hist=ah)
        a2 = pr.integrate(xh[:, -1], af, s, a_hist=ah * 1.4)
        self.assertGreater(float((a1 - a2).abs().max()), 1e-4)

    def test_p2_p4_rollouts_finite_and_p4_ignores_latents(self):
        xh, ah, af, s = _inputs()
        for opts in (P2, P4):
            pr = PIProber(**opts)
            _randomise(pr)
            out = pr.integrate(xh[:, -1], af, s, a_hist=ah)
            self.assertEqual(tuple(out.shape), (len(xh), af.shape[1], 18))
            self.assertTrue(bool(torch.isfinite(out).all()))
        pr = PIProber(**P4)
        _randomise(pr)
        s2 = s.clone()
        s2[:, 1:] = torch.randn_like(s2[:, 1:])                # later latents differ; s_t (index 0) is the same
        self.assertTrue(torch.equal(pr.integrate(xh[:, -1], af, s, a_hist=ah),
                                    pr.integrate(xh[:, -1], af, s2, a_hist=ah)))
        pr2 = PIProber(**P2)
        pr2.load_state_dict({k: v for k, v in pr.state_dict().items()})
        self.assertFalse(torch.equal(pr2.integrate(xh[:, -1], af, s, a_hist=ah),
                                     pr2.integrate(xh[:, -1], af, s2, a_hist=ah)))

    def _sim_params(self, **kw):
        return QuadParams(**{**vars(load_nominal()), **kw})

    def test_drag_matches_quadsim(self):
        nom = load_nominal()
        dt = 1e-3
        pr = PIProber(nom, dt=dt, drag=True)
        x = torch.zeros(1, 18, dtype=torch.float64)
        x[0, 3:6] = torch.tensor([2.0, -1.0, 3.0])
        R = torch.linalg.matrix_exp(torch.tensor([[0, -0.3, 0.2], [0.3, 0, -0.5], [-0.2, 0.5, 0]], dtype=torch.float64))
        x[0, 6:15] = R.reshape(9)
        a = torch.full((1, 4), 3.0, dtype=torch.float64)
        sim = QuadSim(self._sim_params(motor_tau=1e-6), dt_sim=dt)       # lag negligible: thrust = command
        sim.reset(x)
        sim.motor_thrust = a.clone()
        v_sim = sim.step(a, dt)[:, 3:6]
        pr = pr.double()
        v_pr = pr.integrate(x, a[:, None], torch.zeros(1, 1, 16, dtype=torch.float64))[:, 0, 3:6]
        torch.testing.assert_close(v_pr, v_sim, atol=2e-6, rtol=0)
        nodrag = PIProber(nom, dt=dt).double().integrate(x, a[:, None], torch.zeros(1, 1, 16, dtype=torch.float64))[:, 0, 3:6]
        self.assertGreater(float((nodrag - v_sim).detach().abs().max()), 1e-5)       # the drag term is not negligible here

    def test_motor_lag_matches_quadsim(self):
        nom = load_nominal()
        pr = PIProber(nom, motor_lag=True).double()
        sp = self._sim_params(drag=(0.0, 0.0, 0.0))
        H = 10
        rng = torch.Generator().manual_seed(3)
        # equal thrust on the four motors: no torque, so the body stays upright and the Euler step is exact
        ah = (3.0 + torch.rand(2, H, 1, generator=rng, dtype=torch.float64)).repeat(1, 1, 4)
        af = (3.0 + 2 * torch.rand(2, 5, 1, generator=rng, dtype=torch.float64)).repeat(1, 1, 4)
        x0 = torch.zeros(2, 18, dtype=torch.float64)
        x0[:, 6], x0[:, 10], x0[:, 14] = 1.0, 1.0, 1.0
        xh = x0[:, None].repeat(1, H, 1)
        sim = QuadSim([sp, sp], dt_sim=5e-3)
        sim.reset(x0)
        e = torch.exp(-0.05 / sim.motor_tau)
        f = sim.motor_thrust
        for k in range(H):                                              # ExactQuadModel's lag start
            ak = sim.clamp_action(ah[:, k])
            f = ak + (f - ak) * e
        sim.motor_thrust = f
        torch.testing.assert_close(pr.lag_init(ah), f, atol=1e-12, rtol=0)
        # vertical, upright, no rotation: the step-average lagged thrust gives the exact velocity change
        v_sim = sim.step(af[:, 0], 0.05)[:, 3:6]
        v_pr = pr.integrate(xh[:, -1], af[:, :1], torch.zeros(2, 1, 16, dtype=torch.float64), a_hist=ah)[:, 0, 3:6]
        torch.testing.assert_close(v_pr, v_sim, atol=2e-5, rtol=0)
        # without the lag the first-step velocity change differs (the lag matters for this command jump)
        v_nl = PIProber(nom).double().integrate(xh[:, -1], af[:, :1], torch.zeros(2, 1, 16, dtype=torch.float64))[:, 0, 3:6]
        self.assertGreater(float((v_nl - v_sim).abs().max()), 1e-3)


class TestConfigAndCheckpoint(unittest.TestCase):
    def test_old_config_hashes_are_stable(self):
        pins = {"train_g1_cpu": "88fd694844e0", "train_g1_gpu": "9ae1ba11256a", "train_smoke": "1d96e9f43153"}
        for n, h in pins.items():
            self.assertEqual(config_hash(load_yaml(CFG / f"{n}.yaml", TrainConfig)), h, n)

    def test_hash_changes_only_when_the_new_fields_are_set(self):
        base = load_yaml(CFG / "train_g1_cpu.yaml", TrainConfig)
        h0 = config_hash(base)
        import dataclasses as dc
        self.assertEqual(config_hash(dc.replace(base, prober_opts={}, jepa_from="")), h0)
        self.assertNotEqual(config_hash(dc.replace(base, prober_opts=P2)), h0)
        a, b = (config_hash(dc.replace(base, jepa_from=r)) for r in ("run-a", "run-b"))
        self.assertTrue(len({h0, a, b}) == 3)
        self.assertIn("prober_opts", to_dict(base))            # the field is still in the stored config

    def test_new_configs_load(self):
        p2 = load_yaml(CFG / "train_g1_cpu_p2.yaml", TrainConfig)
        p4 = load_yaml(CFG / "train_g1_cpu_p4.yaml", TrainConfig)
        p2.validate(), p4.validate()
        self.assertEqual(p2.prober_opts, P2)
        self.assertEqual(p4.prober_opts, P4)
        base = load_yaml(CFG / "train_g1_cpu.yaml", TrainConfig)
        for c in (p2, p4):
            for k in ("batch", "steps", "prober_steps", "prober_lr", "clip", "weight_decay", "lam_sig", "H", "U"):
                self.assertEqual(getattr(c, k), getattr(base, k), k)
        with self.assertRaises(ValueError):
            TrainConfig(prober_opts={"nope": True}).validate()

    def test_state_dict_round_trip_of_a_flagged_prober(self):
        pr = PIProber(**P4)
        _randomise(pr)
        pr2 = PIProber(**P4)
        pr2.load_state_dict(pr.state_dict())
        xh, ah, af, s = _inputs()
        self.assertTrue(torch.equal(pr.integrate(xh[:, -1], af, s, a_hist=ah), pr2.integrate(xh[:, -1], af, s, a_hist=ah)))


class TestRefitAndResponse(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        cls.d = d
        cls.man = d / "manifest.csv"
        cls.h5 = generate(DataGenConfig(name="t", n_episodes=10, episode_s=4.5, p_mppi=0.0), d / "data.h5",
                          manifest_path=cls.man)
        (d / "base.yaml").write_text("name: t\nbatch: 64\nsteps: 20\nwarmup: 2\ntotal: 20\nprober_steps: 20\n"
                                     "n_proj: 64\n", encoding="utf-8")
        (d / "p2.yaml").write_text("name: t2\nbatch: 64\nsteps: 15\nwarmup: 2\ntotal: 15\nprober_steps: 15\n"
                                   "n_proj: 64\nprober_opts:\n  thrust_gain: true\n  drag: true\n  motor_lag: true\n",
                                   encoding="utf-8")
        cls.src = d / "src.pt"
        train_main(["--config", str(d / "base.yaml"), "--data", str(cls.h5), "--model", "jepa",
                    "--ckpt", str(cls.src), "--manifest", str(cls.man)])
        cls.out = d / "p2.pt"
        train_main(["--config", str(d / "p2.yaml"), "--data", str(cls.h5), "--jepa-from", str(cls.src),
                    "--ckpt", str(cls.out), "--manifest", str(cls.man)])
        cls.rows = [r for r in mf.read_manifest(cls.man) if r["kind"] == "train"]

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_refit_row_and_checkpoint(self):
        self.assertEqual(len(self.rows), 2)
        src_row, row = self.rows
        n = _notes(row)
        self.assertEqual(row["model"], "jepa_p2")
        self.assertEqual(src_row["model"], "jepa")
        self.assertEqual(n["jepa_from"], src_row["run_id"])
        self.assertEqual(n["prober_opts"], "thrust_gain,drag,motor_lag")
        self.assertIn("prober_loss_first", n)
        self.assertIn("prober_loss_final", n)
        self.assertEqual(n["ckpt"], str(self.out))
        cfg = load_yaml(self.d / "p2.yaml", TrainConfig)
        import dataclasses as dc
        self.assertEqual(row["config_hash"], config_hash(dc.replace(cfg, jepa_from=src_row["run_id"])))
        self.assertNotEqual(row["config_hash"], config_hash(cfg))
        self.assertNotIn("jepa_from", _notes(src_row))

    def test_jepa_is_frozen_and_checkpoint_reloads_as_the_variant(self):
        a = torch.load(self.src, weights_only=False)
        b = torch.load(self.out, weights_only=False)
        for k, v in a["state"]["jepa"].items():
            self.assertTrue(torch.equal(v, b["state"]["jepa"][k]), k)     # weights and norm buffers
        self.assertEqual(b["prober_opts"], P2)
        self.assertEqual(b["jepa_from"], a["run_id"])
        m = load_model(self.out)
        self.assertEqual(m.name, "jepa_p2")
        self.assertTrue(m.prober.thrust_gain and m.prober.drag and m.prober.motor_lag)
        xh, ah, af, s = _inputs()
        out = m.rollout(xh, ah, af)
        self.assertTrue(bool(torch.isfinite(out).all()))
        # an old checkpoint (no prober_opts key) still loads as the paper-form model
        old = dict(torch.load(self.src, weights_only=False))
        old.pop("prober_opts"), old.pop("jepa_from")
        old["config"] = {k: v for k, v in old["config"].items() if k not in ("prober_opts", "jepa_from")}
        torch.save(old, self.d / "old.pt")
        mo = load_model(self.d / "old.pt")
        self.assertEqual(mo.name, "jepa")
        self.assertFalse(mo.prober.flagged)

    def test_refit_inherits_the_source_seed_and_warns_on_a_mismatch(self):
        src3 = self.d / "src3.pt"
        train_main(["--config", str(self.d / "base.yaml"), "--data", str(self.h5), "--model", "jepa",
                    "--seed", "3", "--ckpt", str(src3), "--manifest", str(self.man)])
        out3 = self.d / "p2_s3.pt"
        train_main(["--config", str(self.d / "p2.yaml"), "--data", str(self.h5), "--jepa-from", str(src3),
                    "--ckpt", str(out3), "--manifest", str(self.man)])
        blob = torch.load(out3, map_location="cpu", weights_only=False)
        self.assertEqual(int(blob["config"]["seed"]), 3)      # no --seed: the source's seed
        with self.assertWarns(UserWarning):
            train_main(["--config", str(self.d / "p2.yaml"), "--data", str(self.h5), "--jepa-from", str(src3),
                        "--seed", "5", "--ckpt", str(self.d / "p2_s5.pt"), "--manifest", str(self.man)])

    def test_jepa_from_rejects_non_jepa(self):
        pred = self.d / "pred.pt"
        train_main(["--config", str(self.d / "base.yaml"), "--data", str(self.h5), "--model", "pred",
                    "--ckpt", str(pred), "--manifest", str(self.man)])
        with self.assertRaises(ValueError):
            train_main(["--config", str(self.d / "p2.yaml"), "--data", str(self.h5), "--jepa-from", str(pred),
                        "--ckpt", str(self.d / "x.pt"), "--manifest", str(self.man)])

    def test_response_ratio_is_one_for_the_true_model_and_report_has_no_verdict(self):
        class TrueModel:
            name = "truth"

            def __init__(self, params):
                self.params, self.n = params, 0

            def rollout(self, xh, ah, af):
                return rsp.true_rollout_fn(self.params)(xh, ah, af)

        ds, idx, xh, ah, af = rsp.select_windows(self.h5, 40)
        params = rsp.episode_params(self.h5, ds, idx)
        nom = load_nominal()
        self.assertEqual(len(params), len(idx))
        truth = rsp.truth_responses(params, xh, ah, af, nom.a_min, nom.a_max)
        got = rsp.model_responses(TrueModel(params), xh, ah, af, nom.a_min, nom.a_max)
        for k in truth:
            self.assertGreater(float(truth[k].abs().max()), 0.0, k)
            torch.testing.assert_close(got[k], truth[k])
        stats = rsp.ratio_stats(got["collective10"], truth["collective10"], torch.tensor([p.mass for p in params]).numpy())
        self.assertAlmostEqual(stats["ratio_median"], 1.0, places=6)
        self.assertEqual(stats["sign_agree"], 1.0)

    def test_response_cli_writes_json_and_md(self):
        out = self.d / "resp"
        rsp.main(["--ckpt", "nominal", "--data", str(self.h5), "--n", "60", "--out", str(out)])
        js = json.loads((out / "response-nominal.json").read_text())
        self.assertTrue((out / "response-nominal.md").exists())
        self.assertEqual(set(js["metrics"]), {"collective10", "collective20", "roll5", "roll10"})
        self.assertIn("all", js["metrics"]["collective10"])
        text = json.dumps(js).lower()
        for bad in ('"pass"', '"verdict"', '"passed"'):
            self.assertNotIn(bad, text)
        self.assertEqual(sum(1 for r in mf.read_manifest(self.man)), len(mf.read_manifest(self.man)))  # no row written by the CLI
        self.assertEqual([r["kind"] for r in mf.read_manifest(self.man)].count("eval"), 0)
        c = js["metrics"]["collective10"]["all"]
        self.assertTrue(0.3 < c["ratio_median"] < 3.0)          # nominal physics responds to thrust, roughly like the truth


class TestOpenloopKeepsVariantsApart(unittest.TestCase):
    def test_variant_is_its_own_group_and_not_the_g1_jepa_row(self):
        def entry(model, pos):
            return ol.Entry(model, "0", "r-" + model, "t", f"{model}.pt", "d.h5", 10,
                            {"pos_rmse": [pos] * 60, "att_rms_deg": [1.0] * 60})
        es = [entry("jepa", 13.0), entry("jepa_p2", 2.4), entry("pred", 1.7)]
        groups = ol.by_model(es)
        self.assertEqual(list(groups), ["jepa", "pred", "jepa_p2"])
        self.assertEqual([e.run_id for e in groups["jepa"]], ["r-jepa"])
        ev = ol.g1_evidence(groups)
        self.assertEqual(ev["per_seed"][0]["jepa_pos"], 13.0)          # the published-prober row, not the variant
        self.assertEqual(ev["mean"]["jepa_pos"], 13.0)
        self.assertNotIn("jepa_p2", json.dumps(ev))


if __name__ == "__main__":
    unittest.main()
