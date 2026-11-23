"""L-06b: PredictiveGRU and NominalPhysics behind the DynamicsModel protocol (CPU).

DESIGN §4 model invariants for the baselines: rollout shapes; NominalPhysics equals the
simulator for nominal parameters; the attitude stays a rotation; phys_reg changes the
loss; a short training run lowers the loss.
"""

import unittest

import torch
from torch.utils.data import DataLoader

from latmpc.data.dataset import WindowDataset
from latmpc.models import DynamicsModel
from latmpc.models.baselines import (NominalPhysics, PredictiveGRU, apply_delta, fit_predictive,
                                     state_delta)
from latmpc.sim import QuadSim, load_nominal
from latmpc.utils import mat_to_vec9, seed_all, so3_exp, vec9_to_mat

H, U = 10, 20
NOM = load_nominal()


def rand_state(B, gen, dtype=torch.float32):
    R = so3_exp(0.3 * torch.randn(B, 3, generator=gen, dtype=torch.float64))
    x = torch.cat((torch.randn(B, 3, generator=gen, dtype=torch.float64),
                   torch.randn(B, 3, generator=gen, dtype=torch.float64),
                   mat_to_vec9(R), 0.2 * torch.randn(B, 3, generator=gen, dtype=torch.float64)), -1)
    return x.to(dtype)


def sim_traj(params, n, T, seed, dt_sim=1e-3):
    """QuadSim from level hover with hover + random per-motor offsets held 0.25 s.
    Returns X (n, T+1, 18) float64 and A (n, T, 4); A[:, k] takes X[:, k] to X[:, k+1]."""
    g = torch.Generator().manual_seed(seed)
    sim = QuadSim(params, dt_sim=dt_sim)
    x0 = torch.zeros(n, 18, dtype=torch.float64)
    x0[:, 6] = x0[:, 10] = x0[:, 14] = 1.0
    xs, acts = [sim.reset(x0)], []
    off = torch.zeros(n, 4, dtype=torch.float64)
    for k in range(T):
        if k % 5 == 0:
            off = 0.6 * torch.randn(n, 4, generator=g, dtype=torch.float64)
        a = (NOM.hover_thrust() + off).clamp(NOM.a_min, NOM.a_max)
        acts.append(a)
        xs.append(sim.step(a, 0.05))
    return torch.stack(xs, 1), torch.stack(acts, 1)


def split_window(X, A, H, U):
    """Window anchored at index H (the dataset convention, padded with a hover action)."""
    i = H
    # a_hist[j] produced x_hist[j] = X[i-H+1+j]  ->  A[i-H+j]
    return X[:, i - H + 1:i + 1], A[:, i - H:i], A[:, i:i + U], X[:, i + 1:i + U + 1]


class TestPredictiveGRU(unittest.TestCase):
    def setUp(self):
        seed_all(0)

    def test_shapes_protocol_params(self):
        g = torch.Generator().manual_seed(0)
        for flag, name in ((False, "pred"), (True, "pred_phys")):
            m = PredictiveGRU(phys_reg=flag)
            self.assertIsInstance(m, DynamicsModel)
            self.assertEqual(m.name, name)
            B = 7
            out = m.rollout(rand_state(B * H, g).reshape(B, H, 18), 6.4 + torch.randn(B, H, 4, generator=g),
                            6.4 + torch.randn(B, U, 4, generator=g))
            self.assertEqual(tuple(out.shape), (B, U, 18))
            self.assertEqual(out.dtype, torch.float32)
            self.assertFalse(out.requires_grad)
            c = m.cost_per_rollout_step()
            self.assertEqual(c["params"], 5772)
            self.assertGreater(c["flops"], 0)
        # comparable to JEPA's 5,656 (L-06a): within 10 %
        self.assertLess(abs(5772 - 5656) / 5656, 0.10)
        # float64 inputs come back as float64
        out64 = m.rollout(rand_state(2 * H, g, torch.float64).reshape(2, H, 18),
                          torch.full((2, H, 4), 3.2, dtype=torch.float64),
                          torch.full((2, U, 4), 3.2, dtype=torch.float64))
        self.assertEqual(out64.dtype, torch.float64)

    def test_attitude_stays_rotation(self):
        g = torch.Generator().manual_seed(1)
        m = PredictiveGRU()
        with torch.no_grad():  # large rotation increments
            m.head.weight.mul_(20.0)
            m.d_std.fill_(0.3)
        B, K = 16, 60
        out = m.rollout(rand_state(B * H, g).reshape(B, H, 18), 6.4 + torch.randn(B, H, 4, generator=g),
                        6.4 + 3 * torch.randn(B, K, 4, generator=g))
        R = vec9_to_mat(out[..., 6:15]).double()
        err = (R.transpose(-1, -2) @ R - torch.eye(3, dtype=torch.float64)).abs().amax()
        self.assertLess(float(err), 1e-4)
        self.assertTrue(torch.allclose(torch.linalg.det(R), torch.ones(()).double(), atol=1e-4))

    def test_delta_round_trip(self):
        g = torch.Generator().manual_seed(2)
        x0, x1 = rand_state(9, g, torch.float64), rand_state(9, g, torch.float64)
        self.assertTrue(torch.allclose(apply_delta(x0, state_delta(x0, x1)), x1, atol=1e-10))

    def test_phys_reg_changes_loss_and_grad(self):
        X, A = sim_traj(NOM, 8, H + U + 1, seed=3)
        xh, ah, af, xf = (t.float() for t in split_window(X, A, H, U))
        m = PredictiveGRU(phys_reg=True)
        m.set_norm_from(list(X.float()), list(A.float()))
        with torch.no_grad():
            lp = m.loss(xh, ah, af, xf)
            lo = m.loss(xh, ah, af, xf, phys_reg=False)
        self.assertGreater(float(lp["phys"]), 0.0)
        self.assertAlmostEqual(float(lp["loss"]), float(lo["loss"] + m.lam_phys * lp["phys"]), places=4)
        self.assertNotAlmostEqual(float(lp["loss"]), float(lo["loss"]), places=4)
        grads = []
        for flag in (True, False):
            m.zero_grad()
            m.loss(xh, ah, af, xf, phys_reg=flag)["loss"].backward()
            grads.append(m.head.weight.grad.clone())
        self.assertFalse(torch.allclose(grads[0], grads[1]))
        # exact kinematics (sim data) give a small residual relative to an untrained model
        d_true = state_delta(torch.cat((xh[:, -1:], xf[:, :-1]), 1).double(), xf.double()).float()
        r_true = m.phys_residual(xh[:, -1], xf, d_true)
        self.assertLess(float(r_true), 0.1 * float(lp["phys"]))

    def test_training_smoke_lowers_loss(self):
        X, A = sim_traj(NOM, 12, 45, seed=4, dt_sim=5e-3)
        Xn, An = X[:, :45].float(), A.float()
        ds = WindowDataset([(str(e), Xn[e].numpy(), An[e].numpy()) for e in range(12)], H, U)
        for flag in (False, True):
            seed_all(0)
            m = PredictiveGRU(phys_reg=flag)
            m.set_norm_from(ds.x, ds.a)
            dl = DataLoader(ds, batch_size=64, shuffle=True, generator=torch.Generator().manual_seed(0))
            hist = fit_predictive(m, dl, 80, warmup=8, total=80)
            first, last = sum(hist[:5]) / 5, sum(hist[-5:]) / 5
            self.assertLess(last, 0.5 * first, (flag, first, last))


class TestNominalPhysics(unittest.TestCase):
    def test_shapes_protocol_nominal_params(self):
        m = NominalPhysics()
        self.assertIsInstance(m, DynamicsModel)
        self.assertEqual(m.name, "nominal")
        self.assertEqual(m.params, NOM)
        g = torch.Generator().manual_seed(0)
        B = 5
        out = m.rollout(rand_state(B * H, g).reshape(B, H, 18), torch.full((B, H, 4), 3.2),
                        torch.full((B, U, 4), 3.2))
        self.assertEqual(tuple(out.shape), (B, U, 18))
        c = m.cost_per_rollout_step()
        self.assertEqual(c["params"], 0)
        self.assertGreater(c["flops"], 0)

    def test_matches_sim_for_nominal_params(self):
        X, A = sim_traj(NOM, 4, H + U + 1, seed=5)              # plant at 1 ms RK4
        xh, ah, af, xf = split_window(X, A, H, U)
        pred = NominalPhysics().rollout(xh, ah, af)
        self.assertLess(float((pred[..., 0:3] - xf[..., 0:3]).abs().max()), 1e-5)
        self.assertLess(float((pred - xf).abs().max()), 1e-4)
        # a vehicle with different true params is NOT matched: params stay nominal
        import dataclasses
        heavy = dataclasses.replace(NOM, mass=NOM.mass * 1.3)
        Xh, Ah = sim_traj(heavy, 4, H + U + 1, seed=5)
        xh2, ah2, af2, xf2 = split_window(Xh, Ah, H, U)
        pred2 = NominalPhysics().rollout(xh2, ah2, af2)
        self.assertGreater(float((pred2[..., 0:3] - xf2[..., 0:3]).abs().max()), 1e-2)


if __name__ == "__main__":
    unittest.main()
