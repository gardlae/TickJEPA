"""L-06a: JEPA + SIGReg + PI prober behind the DynamicsModel protocol (CPU).

DESIGN §4 model invariants: rollout shapes, SIGReg at its null value on N(0, I) (about 1 when
2N-scaled, ~0 unscaled) and large on collapsed inputs, stop-gradient keeps encoder/predictor (and latents) unchanged during prober
training. Plus a short training smoke on windows built in-test from QuadSim.
"""

import unittest

import numpy as np
import torch
from torch.utils.data import DataLoader

from latmpc.data.dataset import WindowDataset
from latmpc.models import JEPA, DynamicsModel, JEPAModel, PIProber, fit_jepa, fit_prober, lr_at, sigreg
from latmpc.sim import QuadSim, load_nominal
from latmpc.utils import hat, mat_to_vec9, seed_all, so3_exp

H, U = 10, 20
NOM = load_nominal()


def rand_state(B, gen):
    R = so3_exp(0.3 * torch.randn(B, 3, generator=gen))
    return torch.cat((torch.randn(B, 3, generator=gen), torch.randn(B, 3, generator=gen),
                      mat_to_vec9(R), 0.2 * torch.randn(B, 3, generator=gen)), -1)


def make_windows(n_eps=12, T=45, seed=0):
    """Short QuadSim rollouts (hover thrust + random per-motor offsets held 0.25 s)."""
    g = torch.Generator().manual_seed(seed)
    sim = QuadSim(NOM, dt_sim=5e-3)
    x0 = torch.zeros(n_eps, 18, dtype=torch.float64)
    x0[:, 6] = x0[:, 10] = x0[:, 14] = 1.0
    x = sim.reset(x0)
    hover = NOM.hover_thrust()
    off = torch.zeros(n_eps, 4, dtype=torch.float64)
    xs, acts = [x], []
    for k in range(T):
        if k % 5 == 0:
            off = 0.6 * torch.randn(n_eps, 4, generator=g, dtype=torch.float64)
        a = (hover + off).clamp(NOM.a_min, NOM.a_max)
        x = sim.step(a, 0.05)
        acts.append(a)
        xs.append(x)
    X = torch.stack(xs, 1)[:, :T].numpy()
    A = torch.stack(acts, 1).numpy()
    return WindowDataset([(str(e), X[e], A[e]) for e in range(n_eps)], H, U)


class TestSigreg(unittest.TestCase):
    def test_generator_draw_cpu_backcompat(self):
        """L-07a: with a CPU generator the directions are the old inline torch.randn(D, n_proj, generator=g)."""
        z = torch.randn(7, 5, 6, generator=torch.Generator().manual_seed(3))
        T, B, D = z.shape
        xi = torch.randn(D, 16, generator=torch.Generator().manual_seed(11))
        xi = xi / xi.norm(dim=0, keepdim=True).clamp_min(1e-12)
        h = z @ xi
        t = torch.linspace(0.0, 3.0, 17)
        arg = h[..., None] * t
        c, s = torch.cos(arg).mean(1), torch.sin(arg).mean(1)
        phi0 = torch.exp(-0.5 * t * t)
        integ = phi0 * ((c - phi0) ** 2 + s ** 2)
        ref = (3.0 / 16) * (integ.sum(-1) - 0.5 * (integ[..., 0] + integ[..., -1]))
        got = sigreg(z, n_proj=16, generator=torch.Generator().manual_seed(11), n_scaled=False)
        self.assertTrue(torch.allclose(got, ref.mean(), atol=1e-7))
        # 2026-11-09: the default is the Epps-Pulley statistic, 2B times the unscaled value
        scaled = sigreg(z, n_proj=16, generator=torch.Generator().manual_seed(11))
        self.assertTrue(torch.allclose(scaled, 2 * B * ref.mean(), rtol=1e-6, atol=1e-7))

    def test_generator_draw_uses_generator_device(self):
        z = torch.randn(4, 6)
        g = torch.Generator().manual_seed(0)
        real, seen = torch.randn, []

        def spy(*a, **kw):
            seen.append(kw.get("device"))
            return real(*a, **kw)

        torch.randn = spy
        try:
            sigreg(z, n_proj=8, generator=g)
        finally:
            torch.randn = real
        self.assertEqual(seen, [g.device])            # not S.device

    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_generator_cuda_matches_cpu(self):
        z = torch.randn(32, 6, generator=torch.Generator().manual_seed(1))
        a = sigreg(z, n_proj=8, generator=torch.Generator().manual_seed(2))
        b = sigreg(z.cuda(), n_proj=8, generator=torch.Generator().manual_seed(2))
        self.assertTrue(torch.allclose(a, b.cpu(), atol=1e-5))

    def test_gaussian_small_collapsed_large(self):
        """Unscaled value (n_scaled=False): ~0 on N(0, I), large when collapsed."""
        g = torch.Generator().manual_seed(0)
        z = torch.randn(512, 16, generator=g)
        s_gauss = float(sigreg(z, generator=torch.Generator().manual_seed(1), n_scaled=False))
        s_const = float(sigreg(torch.ones(512, 16) * 0.7, generator=torch.Generator().manual_seed(1),
                               n_scaled=False))
        u = torch.randn(16, generator=g)
        s_rank1 = float(sigreg(torch.randn(512, 1, generator=g) * u,
                               generator=torch.Generator().manual_seed(1), n_scaled=False))
        self.assertLess(s_gauss, 3e-3)
        self.assertGreater(s_const, 20 * s_gauss)
        self.assertGreater(s_rank1, 20 * s_gauss)
        self.assertGreater(s_const, 0.05)

    def test_scaled_null_value_is_batch_invariant(self):
        """Default (Epps-Pulley, 2B-scaled): on N(0, I) the value sits at its null expectation,
        2 int_0^3 w(t) (1 - exp(-t^2)) dt ~ 1.05 by the same trapezoid rule, whatever B; collapsed
        input grows like B (a constant input gives the same unscaled value at every B)."""
        t = torch.linspace(0.0, 3.0, 17, dtype=torch.float64)
        f = torch.exp(-0.5 * t * t) * (1 - torch.exp(-t * t))
        null = float(2 * (3.0 / 16) * (f.sum() - 0.5 * (f[0] + f[-1])))     # E[scaled] = 2 * trap * B * (1/B)
        self.assertAlmostEqual(null, 1.053, places=2)
        g = torch.Generator().manual_seed(0)
        vals = {}
        for B in (256, 2048):
            z = torch.randn(4, B, 16, generator=g)     # 4 time steps x 256 projections; float32 halves peak memory (PR #26 review)
            vals[B] = float(sigreg(z, generator=torch.Generator().manual_seed(1)))
            self.assertLess(abs(vals[B] - null) / null, 0.25, (B, vals[B], null))
        c512 = float(sigreg(torch.ones(512, 16) * 0.7, generator=torch.Generator().manual_seed(1)))
        c2048 = float(sigreg(torch.ones(2048, 16) * 0.7, generator=torch.Generator().manual_seed(1)))
        self.assertAlmostEqual(c2048 / c512, 4.0, places=4)
        self.assertGreater(c512, 50 * max(vals.values()))

    def test_loss_uses_the_2b_scaled_statistic(self):
        """PR #26 review: JEPA.loss (the training path) must apply the 2B factor; a call site that
        dropped it passed every other test."""
        seed_all(0)
        ds = make_windows(n_eps=6)
        jepa = JEPA(n_proj=32)
        xb = next(iter(DataLoader(ds, batch_size=48, shuffle=False)))
        out = jepa.loss(*xb, generator=torch.Generator().manual_seed(5))
        with torch.no_grad():
            s = jepa.latents(*xb[:3])[:, 1:].transpose(0, 1)
        ref = sigreg(s, jepa.n_proj, jepa.n_knots, generator=torch.Generator().manual_seed(5), n_scaled=False)
        B = xb[0].shape[0]
        self.assertTrue(torch.allclose(out["sigreg"].detach(), 2 * B * ref, rtol=1e-5, atol=1e-8),
                        (float(out["sigreg"].detach()), float(2 * B * ref)))
        self.assertTrue(torch.allclose(out["loss"].detach(), out["pred"].detach() + jepa.lam_sig * out["sigreg"].detach()))

    def test_time_stack_and_grad(self):
        z = torch.randn(5, 64, 16, requires_grad=True)
        s = sigreg(z, n_proj=32)
        s.backward()
        self.assertEqual(s.dim(), 0)
        self.assertTrue(torch.isfinite(z.grad).all())

    def test_schedule(self):
        self.assertEqual(lr_at(0), 0.0)
        self.assertAlmostEqual(lr_at(4000), 5e-3)
        self.assertAlmostEqual(lr_at(20000), 1e-4)


class TestRollout(unittest.TestCase):
    def setUp(self):
        seed_all(0)
        self.m = JEPAModel()
        g = torch.Generator().manual_seed(1)
        B = 5
        self.xh = torch.stack([rand_state(B, g) for _ in range(H)], 1)
        self.ah = 3.2 + torch.randn(B, H, 4, generator=g)
        self.af = 3.2 + torch.randn(B, U, 4, generator=g)

    def test_protocol_and_shapes(self):
        self.assertIsInstance(self.m, DynamicsModel)
        y = self.m.rollout(self.xh, self.ah, self.af)
        self.assertEqual(tuple(y.shape), (5, U, 18))
        R = y[..., 6:15].reshape(5, U, 3, 3)
        err = (R.transpose(-1, -2) @ R - torch.eye(3)).abs().max()
        self.assertLess(float(err), 1e-4)
        self.assertTrue(torch.isfinite(y).all())

    def test_action_alignment(self):
        """a_fut[j] is applied over step j: it changes s~_{j+1} and nothing earlier (critic, L-06a)."""
        jepa = self.m.jepa
        with torch.no_grad():
            base = jepa.latents(self.xh, self.ah, self.af)
            for j in (0, U - 1):
                af = self.af.clone()
                af[:, j] += 1.0
                pert = jepa.latents(self.xh, self.ah, af)
                torch.testing.assert_close(pert[:, :j + 1], base[:, :j + 1])
                self.assertGreater(float((pert[:, j + 1] - base[:, j + 1]).abs().max()), 1e-6)

    def test_batched_equals_single_and_float64_input(self):
        y = self.m.rollout(self.xh, self.ah, self.af)
        y1 = self.m.rollout(self.xh[2:3], self.ah[2:3], self.af[2:3])
        torch.testing.assert_close(y[2:3], y1, atol=1e-5, rtol=1e-5)
        y64 = self.m.rollout(self.xh.double(), self.ah.double(), self.af.double())
        self.assertEqual(y64.dtype, torch.float64)

    def test_untrained_prober_is_nominal_physics(self):
        """Zero-initialised psi: hover thrust, level, at rest stays at rest."""
        x = torch.zeros(1, 18)
        x[:, 6] = x[:, 10] = x[:, 14] = 1.0
        a = torch.full((1, 4), NOM.hover_thrust())
        with torch.no_grad():
            y = PIProber(NOM).integrate(x, a[:, None].expand(1, 5, 4), torch.zeros(1, 5, 16))
        self.assertLess(float((y[..., 3:6]).abs().max()), 1e-5)
        self.assertLess(float((y[..., 15:18]).abs().max()), 1e-6)

    def test_cost_and_params(self):
        c = self.m.cost_per_rollout_step()
        self.assertGreater(c["flops"], 0)
        self.assertEqual(c["params"], c["params_jepa"] + c["params_prober"])
        print(f"\n[L-06a] params {c['params_detail']} prober {c['params_prober']} "
              f"flops/step {c['flops']} once {c['flops_once']}")
        # target ~9K for encoders + predictor; report actual, sanity band only.
        self.assertTrue(3000 < c["params_jepa"] < 15000)


class TestTraining(unittest.TestCase):
    def test_smoke_losses_drop_and_stop_gradient(self):
        seed_all(0)
        ds = make_windows()
        xs = torch.cat([ds.x[e] for e in range(len(ds.x))])
        as_ = torch.cat([ds.a[e] for e in range(len(ds.a))])
        jepa = JEPA(n_proj=64)
        jepa.set_norm_from(xs, as_)
        dl = DataLoader(ds, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(0))
        hist = fit_jepa(jepa, dl, steps=40, peak_lr=5e-3, warmup=5, seed=0)
        self.assertLess(np.mean(hist[-5:]), np.mean(hist[:5]))

        batch = next(iter(dl))
        snap = {k: v.clone() for k, v in jepa.state_dict().items()}
        with torch.no_grad():
            lat0 = jepa.latents(*batch[:3]).clone()
        jepa.zero_grad(set_to_none=True)
        prober = PIProber(NOM)
        phist = fit_prober(jepa, prober, dl, steps=25, lr=3e-3)
        self.assertLess(np.mean(phist[-5:]), np.mean(phist[:5]))
        for k, v in jepa.state_dict().items():
            self.assertTrue(torch.equal(v, snap[k]), k)
        self.assertTrue(all(p.grad is None for p in jepa.parameters()))
        with torch.no_grad():
            self.assertTrue(torch.equal(lat0, jepa.latents(*batch[:3])))
        self.assertTrue(any(p.grad is not None for p in prober.parameters()))


if __name__ == "__main__":
    unittest.main()
