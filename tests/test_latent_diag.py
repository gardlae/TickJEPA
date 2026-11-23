"""latent_diag: JEPA latent-health diagnostic on tiny randomly initialised checkpoints (CPU).

The dataset is the tiny generated one the train/eval tests use (10 episodes x 4.5 s, geometric
controller). Checkpoints are written in train.py's format to a temp dir; the generator's data row
goes to a temp manifest. The diagnostic itself must never call the manifest writer.
"""

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from latmpc import manifest as mf
from latmpc.analysis import latent_diag as ld
from latmpc.config import config_hash, to_dict
from latmpc.data.dataset import windows
from latmpc.data.gen import DataGenConfig, generate
from latmpc.models.jepa import JEPA, sigreg
from latmpc.models.prober import JEPAModel, PIProber
from latmpc.train import TrainConfig, build_model, load_model


def save_ckpt(path: Path, model: str = "jepa", seed: int = 0, collapse: bool = False) -> Path:
    """A randomly initialised model saved as train.py saves it (no training)."""
    torch.manual_seed(seed)
    cfg = TrainConfig(name="t", model=model, n_proj=32)
    net, prober = build_model(model, cfg)
    if collapse:                                  # every latent is exactly zero
        torch.nn.init.zeros_(net.enc.convs[-1].weight)
        torch.nn.init.zeros_(net.enc.convs[-1].bias)
    state = {"jepa": net.state_dict(), "prober": prober.state_dict()} if model == "jepa" else {"pred": net.state_dict()}
    torch.save({"model": model, "config": to_dict(cfg), "config_hash": config_hash(cfg), "run_id": f"test-{model}",
                "state": state, "loss_hist": [], "prober_loss_hist": [], "data": ""}, path)
    return path


class TestStats(unittest.TestCase):
    def test_participation_ratio(self):
        a, b = 1.0, 2.0                           # covariance diag(2a^2, 2b^2) / 3 exactly
        Z = torch.tensor([[a, 0.0], [-a, 0.0], [0.0, b], [0.0, -b]])
        self.assertAlmostEqual(ld.participation_ratio(Z), (a * a + b * b) ** 2 / (a ** 4 + b ** 4), places=10)
        u = torch.randn(500, 1, generator=torch.Generator().manual_seed(0))
        self.assertAlmostEqual(ld.participation_ratio(u * torch.randn(1, 16)), 1.0, places=6)   # rank 1
        iso = torch.randn(20000, 16, generator=torch.Generator().manual_seed(1))
        self.assertGreater(ld.participation_ratio(iso), 15.5)                                     # isotropic
        self.assertIsNone(ld.participation_ratio(torch.zeros(10, 16)))
        # not mean-zero: the mean is removed first (numpy.cov's covariance); without centring the
        # mean direction would dominate (PR near 1 here)
        g = torch.Generator().manual_seed(2)
        Zm = torch.randn(400, 6, generator=g) * torch.tensor([3.0, 2.0, 1.0, 0.5, 0.2, 0.1]) + 5.0
        lam = np.linalg.eigvalsh(np.cov(Zm.double().numpy(), rowvar=False))
        want = lam.sum() ** 2 / (lam ** 2).sum()
        self.assertGreater(want, 1.5)
        self.assertAlmostEqual(ld.participation_ratio(Zm), want, places=8)

    def test_std_stats(self):
        Z = torch.randn(1000, 4, generator=torch.Generator().manual_seed(0)) * torch.tensor([1.0, 2.0, 3.0, 4.0])
        s = ld.std_stats(Z)
        want = Z.double().std(0).numpy()
        np.testing.assert_allclose(s["per_dim"], want)
        self.assertEqual((s["min"], s["max"]), (float(want.min()), float(want.max())))
        self.assertAlmostEqual(s["median"], float(np.sort(want)[1:3].mean()))                    # even count

    def test_pick(self):
        np.testing.assert_array_equal(ld.pick(10, 0), np.arange(10))
        np.testing.assert_array_equal(ld.pick(10, 20), np.arange(10))
        self.assertEqual(list(ld.pick(11, 3)), [0, 5, 10])
        with self.assertRaises(ValueError):
            ld.pick(0, 5)


class TestDiagnose(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        d = Path(cls.tmp.name)
        cls.d = d
        cls.h5 = generate(DataGenConfig(name="t", n_episodes=10, episode_s=4.5, p_mppi=0.0),
                          d / "data.h5", manifest_path=d / "m.csv")
        cls.ck = save_ckpt(d / "jepa.pt")
        cls.collapsed = save_ckpt(d / "collapsed.pt", collapse=True)
        cls.pred = save_ckpt(d / "pred.pt", model="pred")
        cls.rep = ld.diagnose(cls.ck, cls.h5, n=40, seed=0, probe_steps=3, probe_batch=32)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_latent_stats_match_direct_computation(self):
        r = self.rep
        ds = windows(self.h5, 10, 20, split="test")
        idx = ld.pick(len(ds), 40)
        self.assertEqual((r["n_windows"], r["n_available"], r["latent_dim"]), (40, len(ds), 16))
        jepa = load_model(self.ck).jepa                       # loaded as eval.py loads it
        with torch.no_grad():
            Z = jepa.encode_state(torch.stack([ds[int(i)][0] for i in idx]))
        np.testing.assert_allclose(r["std"]["per_dim"], Z.double().std(0).numpy(), rtol=1e-6)
        self.assertGreater(r["std"]["min"], 0.0)
        self.assertTrue(1.0 <= r["participation_ratio"] <= 16.0)
        self.assertAlmostEqual(r["participation_ratio"], ld.participation_ratio(Z), places=6)
        g = torch.Generator().manual_seed(0)
        self.assertAlmostEqual(r["sigreg"]["latents"]["scaled"], float(sigreg(Z, 32, 17, generator=g)), places=4)
        self.assertAlmostEqual(r["sigreg"]["latents"]["scaled"], 2 * 40 * r["sigreg"]["latents"]["unscaled"],
                               places=4)
        self.assertEqual((r["sigreg"]["B"], r["sigreg"]["n_proj"]), (40, 32))
        self.assertGreater(r["sigreg"]["constant"]["scaled"], r["sigreg"]["gaussian"]["scaled"])
        self.assertEqual((r["train_run_id"], r["split"], r["H"], r["U"]), ("test-jepa", "test", 10, 20))

    def test_collapsed_latent(self):
        r = ld.diagnose(self.collapsed, self.h5, n=40, seed=0, probe_steps=0)
        self.assertEqual((r["std"]["max"], r["participation_ratio"]), (0.0, None))
        self.assertEqual(r["sigreg"]["latents"], r["sigreg"]["constant"])      # zero latents: same value
        self.assertIsNone(r["prober_control"])
        self.assertIn("Skipped", ld.render_md(r))
        self.assertIn("participation ratio (D = 16) | n/a", ld.render_md(r))

    def test_prober_control(self):
        pc = self.rep["prober_control"]
        for k in ("loss_untrained", "loss_jepa", "loss_zero", "train_loss_final_jepa", "train_loss_final_zero"):
            self.assertTrue(np.isfinite(pc[k]), k)
        self.assertEqual((pc["steps"], pc["batch"], pc["heldout_windows"]), (3, 32, 40))
        self.assertEqual(pc["train_windows"], len(windows(self.h5, 10, 20, split="train")))
        self.assertNotEqual(pc["loss_jepa"], pc["loss_zero"])                  # the latents reach psi
        self.assertIn("Beating this control rules out total collapse only", ld.render_md(self.rep))

    def test_heldout_loss_is_eq17_of_the_eval_rollout(self):
        """heldout_loss = Eq. 17 of ``JEPAModel.rollout`` (the eval and MPPI path: psi sees the
        latents s_0..s_{U-1}), whatever the batching; the latents of ``src`` reach psi."""
        jepa = load_model(self.ck).jepa
        ds = windows(self.h5, 10, 20, split="test")
        held = tuple(torch.stack(t) for t in zip(*[ds[int(i)] for i in ld.pick(len(ds), 40)]))
        p = PIProber()
        g = torch.Generator().manual_seed(1)
        with torch.no_grad():                    # psi's last layer starts at zero: give it weights
            p.out.weight.copy_(0.05 * torch.randn(p.out.weight.shape, generator=g))
            p.out.bias.copy_(0.05 * torch.randn(p.out.bias.shape, generator=g))
        xh, ah, af, xf = held
        want = float(((JEPAModel(jepa, p).rollout(xh, ah, af) - xf) ** 2).sum(-1).mean())
        for batch in (512, 7):
            self.assertAlmostEqual(ld.heldout_loss(jepa, p, *held, batch=batch) / want, 1.0, places=5)
        zero = ld.ZeroLatents(16)
        want0 = float(((p.integrate(xh[:, -1], af, torch.zeros(len(xh), 20, 16)) - xf) ** 2).sum(-1).mean())
        self.assertAlmostEqual(ld.heldout_loss(zero, p, *held) / want0, 1.0, places=5)
        self.assertGreater(abs(want - want0) / want0, 1e-3)

    def test_prober_control_is_paired(self):
        """Same init, batches and evaluation: a JEPA whose latents are zero gives the control's loss."""
        zeros = lambda self, xh, ah, af: xh.new_zeros(xh.shape[0], af.shape[1] + 1, 16)
        with mock.patch.object(JEPA, "latents", zeros):
            pc = ld.diagnose(self.ck, self.h5, n=40, seed=0, probe_steps=3, probe_batch=32)["prober_control"]
        self.assertEqual(pc["loss_jepa"], pc["loss_zero"])
        self.assertEqual(pc["train_loss_final_jepa"], pc["train_loss_final_zero"])

    def test_deterministic(self):
        again = ld.diagnose(self.ck, self.h5, n=40, seed=0, probe_steps=3, probe_batch=32)
        for k in ("std", "participation_ratio", "sigreg", "prober_control"):
            self.assertEqual(again[k], self.rep[k], k)

    def test_cli_outputs_and_no_manifest(self):
        tracked = mf.DEFAULT_MANIFEST.read_bytes()

        def forbidden(*a, **kw):
            raise AssertionError("latent_diag must not write the manifest")

        args = ["--ckpt", str(self.ck), "--data", str(self.h5), "--n", "30", "--probe-steps", "2",
                "--probe-batch", "16"]
        with mock.patch.object(mf, "append_row", forbidden):
            js, md = self.d / "out" / "diag.json", self.d / "out" / "diag.md"
            self.assertEqual(ld.main(args + ["--out", str(js)]), 0)
            self.assertEqual(ld.main(args + ["--out", str(md)]), 0)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                self.assertEqual(ld.main(args), 0)
        r = json.loads(js.read_text())
        self.assertEqual(r["n_windows"], 30)
        for k in ("std", "participation_ratio", "sigreg", "prober_control", "git_commit", "train_run_id"):
            self.assertIn(k, r)
        txt = md.read_text()
        for s in ("# JEPA latent diagnostic", "per-dimension std, min / median / max", "participation ratio",
                  "SIGReg, 2N-scaled", "fitted on zero latents", "test-jepa"):
            self.assertIn(s, txt)
        self.assertEqual(buf.getvalue(), txt)
        self.assertEqual(mf.DEFAULT_MANIFEST.read_bytes(), tracked)

    def test_rejects_other_checkpoints(self):
        for ck in ("nominal", self.pred):
            with self.subTest(ck=ck), self.assertRaises(ValueError):
                ld.diagnose(ck, self.h5, n=10, probe_steps=0)


if __name__ == "__main__":
    unittest.main()
