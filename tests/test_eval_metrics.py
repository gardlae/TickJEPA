"""Open-loop metric definitions (SkyJEPA Eq. 28-30) and teacher-forced alignment at EVERY k.

The L-06d review (2026-11-09) confirmed eval.py's alignment by a numerical probe but found
that the tests pinned it only at k = 1. These tests pin it at every k: the simulator's own
equations, stepped with time-varying commands, must be reproduced exactly by one-step
teacher-forced predictions, and one-step shifts of the history or of the action must not be.
Fast and CPU-only (no training).
"""
import unittest

import numpy as np
import torch

from latmpc.data.dataset import WindowDataset
from latmpc.eval import _state_err, ratios, teacher_forced
from latmpc.plan.mppi import ExactQuadModel
from latmpc.sim import QuadSim, load_nominal

H, K, T = 10, 30, 60


def _trajectory():
    """x[k+1] = f(x[k], a[k]) with the plant's own equations (dataset convention)."""
    nom = load_nominal()
    sim = QuadSim(nom, dt_sim=5e-3)
    x0 = torch.zeros(1, 18, dtype=torch.float64)
    x0[0, 6:15] = torch.eye(3, dtype=torch.float64).reshape(-1)
    x = sim.reset(x0)
    hov, t = nom.hover_thrust(), np.arange(T) * 0.05
    xs, acts = [x[0].clone()], []
    for k in range(T - 1):
        a = torch.tensor([[hov + 0.3 * np.sin(1.7 * t[k] + j) for j in range(4)]], dtype=torch.float64)
        acts.append(a[0].clone())
        x = sim.step(a, 0.05)
        xs.append(x[0].clone())
    acts.append(acts[-1].clone())   # the last action is never used by a window
    return nom, torch.stack(xs).numpy(), torch.stack(acts).numpy()


class TestTeacherForcedAlignment(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.nom, X, A = _trajectory()
        ds = WindowDataset([("e0", X, A)], H=H, U=K, dtype=torch.float64)
        cls.xh, cls.ah, cls.af, cls.xf = (torch.stack(t) for t in zip(*[ds[i] for i in range(len(ds))]))
        cls.model = ExactQuadModel(cls.nom, dt_sim=5e-3)
        cls.tf = teacher_forced(cls.model, cls.xh, cls.ah, cls.af, cls.xf)

    def test_exact_model_reproduces_every_step(self):
        e = _state_err(self.tf, self.xf)                          # (B, K)
        self.assertEqual(tuple(e.shape), (self.xh.shape[0], K))
        self.assertLess(float(e.max()), 1e-9)                     # every k, not just k = 1

    def test_explicit_windows_match(self):
        """teacher_forced(...)[:, k-1] is the one-step rollout of the true window ending at k-1."""
        xs, acts = torch.cat((self.xh, self.xf), 1), torch.cat((self.ah, self.af), 1)
        for k in (1, 2, 7, K):
            pred = self.model.rollout(xs[:, k - 1:k - 1 + H], acts[:, k - 1:k - 1 + H], self.af[:, k - 1:k])
            torch.testing.assert_close(pred[:, 0], self.tf[:, k - 1], rtol=0, atol=1e-12)

    def test_shifted_windows_are_detectably_wrong(self):
        """An off-by-one in the action or in the history gives a large error: the check discriminates."""
        xs, acts = torch.cat((self.xh, self.xf), 1), torch.cat((self.ah, self.af), 1)
        k = 7
        target = self.xf[:, k - 1:k]
        wrong_action = self.model.rollout(xs[:, k - 1:k - 1 + H], acts[:, k - 1:k - 1 + H], self.af[:, k:k + 1])
        wrong_history = self.model.rollout(xs[:, k - 2:k - 2 + H], acts[:, k - 2:k - 2 + H], self.af[:, k - 1:k])
        for name, pred in (("action +1", wrong_action), ("history -1", wrong_history)):
            self.assertGreater(float(_state_err(pred, target).max()), 1e-6, name)


class TestRatios(unittest.TestCase):
    def test_eq_29_30(self):
        cr, er = ratios(np.array([1.0, 2.0, 3.0, 8.0]), np.array([1.0, 1.0, 1.5, 2.0]))
        np.testing.assert_allclose(cr, [1, 2, 2, 4])
        np.testing.assert_allclose(er, [1, 1, 1, 5])          # e_0 = 0

    def test_state_err_is_eq_28(self):
        x, xh = torch.zeros(1, 1, 18, dtype=torch.float64), torch.zeros(1, 1, 18, dtype=torch.float64)
        xh[..., 0] = 3.0                                      # one coordinate off by 3
        self.assertAlmostEqual(float(_state_err(xh, x)), 3.0 / np.sqrt(18.0), places=12)


if __name__ == "__main__":
    unittest.main()
