"""L-01: seeding and SO(3) helpers (CPU, float64)."""

import math
import random
import unittest

import numpy as np
import torch

from latmpc import utils
from latmpc.utils import (hat, mat_to_vec9, orthonormalise, rotation_angle_deg, seed_all,
                          so3_exp, so3_log, vec9_to_mat, vee)

DT = torch.float64


def _random_rotvecs(n, gen, max_angle=math.pi - 1e-3):
    axis = torch.randn(n, 3, dtype=DT, generator=gen)
    axis = axis / axis.norm(dim=-1, keepdim=True)
    ang = torch.rand(n, 1, dtype=DT, generator=gen) * max_angle
    return axis * ang


def _ortho_err(R):
    eye = torch.eye(3, dtype=R.dtype)
    return (R.transpose(-1, -2) @ R - eye).flatten(-2).norm(dim=-1).max().item()


class TestSeedAll(unittest.TestCase):
    def test_same_seed_same_draws(self):
        def draw():
            return (random.random(), np.random.rand(3).tolist(), torch.rand(3).tolist())

        seed_all(123)
        a = draw()
        seed_all(123)
        b = draw()
        seed_all(124)
        c = draw()
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)


class TestHatVee(unittest.TestCase):
    def test_inverse_and_cross_product(self):
        g = torch.Generator().manual_seed(0)
        w = torch.randn(4, 5, 3, dtype=DT, generator=g)
        u = torch.randn(4, 5, 3, dtype=DT, generator=g)
        W = hat(w)
        self.assertEqual(W.shape, (4, 5, 3, 3))
        torch.testing.assert_close(vee(W), w, rtol=0, atol=0)
        torch.testing.assert_close(W + W.transpose(-1, -2), torch.zeros_like(W), rtol=0, atol=0)
        torch.testing.assert_close((W @ u[..., None]).squeeze(-1), torch.linalg.cross(w, u))

    def test_shape_errors(self):
        with self.assertRaises(ValueError):
            hat(torch.zeros(2, 4))
        with self.assertRaises(ValueError):
            vee(torch.zeros(2, 3, 4))


class TestExpLog(unittest.TestCase):
    def test_exp_is_rotation(self):
        g = torch.Generator().manual_seed(1)
        R = so3_exp(_random_rotvecs(1000, g, max_angle=3 * math.pi))
        self.assertLess(_ortho_err(R), 1e-12)
        torch.testing.assert_close(torch.linalg.det(R), torch.ones(1000, dtype=DT))

    def test_exp_matches_matrix_exp(self):
        g = torch.Generator().manual_seed(2)
        w = _random_rotvecs(200, g, max_angle=math.pi)
        torch.testing.assert_close(so3_exp(w), torch.linalg.matrix_exp(hat(w)),
                                   rtol=0, atol=1e-12)

    def test_round_trip_random(self):
        g = torch.Generator().manual_seed(3)
        w = _random_rotvecs(2000, g).reshape(20, 100, 3)  # batched leading dims
        torch.testing.assert_close(so3_log(so3_exp(w)), w, rtol=0, atol=1e-10)

    def test_round_trip_edge_angles(self):
        g = torch.Generator().manual_seed(4)
        axis = torch.randn(1, 3, dtype=DT, generator=g)
        axis = axis / axis.norm()
        angles = [0.0, 1e-12, 1e-8, 1e-5, 9.99e-5, 1.0001e-4, 1e-3, 0.5, 2.0,
                  math.pi - 1e-2 - 1e-9, math.pi - 1e-2 + 1e-9, math.pi - 1e-4,
                  math.pi - 1e-6]
        w = axis * torch.tensor(angles, dtype=DT)[:, None]
        w_back = so3_log(so3_exp(w))
        self.assertFalse(torch.isnan(w_back).any().item())
        # Error near pi grows like eps/(pi - theta) in the sign/axis read-out;
        # 1e-9 absolute is far below anything a controller would notice.
        torch.testing.assert_close(w_back, w, rtol=0, atol=1e-9)

    def test_identity_and_exact_pi(self):
        I = torch.eye(3, dtype=DT).expand(2, 3, 3)
        torch.testing.assert_close(so3_log(I), torch.zeros(2, 3, dtype=DT), rtol=0, atol=0)
        g = torch.Generator().manual_seed(5)
        axes = torch.randn(50, 3, dtype=DT, generator=g)
        axes = axes / axes.norm(dim=-1, keepdim=True)
        for w in (axes * math.pi, torch.eye(3, dtype=DT) * math.pi):
            R = so3_exp(w)
            w_back = so3_log(R)
            # At pi, +n and -n are both valid; check angle and exp(log R) = R.
            torch.testing.assert_close(w_back.norm(dim=-1), w.norm(dim=-1), rtol=0, atol=1e-7)
            torch.testing.assert_close(so3_exp(w_back), R, rtol=0, atol=1e-12)

    def test_float32_no_nan(self):
        g = torch.Generator().manual_seed(6)
        w = _random_rotvecs(500, g).float()
        w = torch.cat((w, torch.zeros(1, 3), torch.tensor([[0.0, 0.0, math.pi]])))
        out = so3_log(so3_exp(w))
        self.assertFalse(torch.isnan(out).any().item())
        torch.testing.assert_close(so3_exp(out), so3_exp(w), rtol=0, atol=1e-5)

    def test_rotation_angle_deg(self):
        R = so3_exp(torch.tensor([[0.0, 0.0, math.radians(30.0)]], dtype=DT))
        I = torch.eye(3, dtype=DT)[None]
        torch.testing.assert_close(rotation_angle_deg(I, R), torch.tensor([30.0], dtype=DT))


class TestOrthonormalise(unittest.TestCase):
    def test_projects_noisy_and_reflections(self):
        g = torch.Generator().manual_seed(7)
        R = so3_exp(_random_rotvecs(500, g))
        noisy = R + 1e-3 * torch.randn(500, 3, 3, dtype=DT, generator=g)
        flipped = R.clone()
        flipped[:, :, 2] *= -1  # det -1 input must still come back det +1
        for M in (noisy, flipped, torch.randn(500, 3, 3, dtype=DT, generator=g)):
            P = orthonormalise(M)
            self.assertLess(_ortho_err(P), 1e-9)
            torch.testing.assert_close(torch.linalg.det(P), torch.ones(500, dtype=DT),
                                       rtol=0, atol=1e-12)
        torch.testing.assert_close(orthonormalise(R), R, rtol=0, atol=1e-12)
        self.assertLess((orthonormalise(noisy) - R).abs().max().item(), 5e-3)

    def test_drift_over_many_steps(self):
        # Repeated multiplication accumulates drift; re-projection removes it.
        dR = so3_exp(torch.tensor([0.01, -0.02, 0.005], dtype=DT))
        R = torch.eye(3, dtype=DT)
        for _ in range(10_000):
            R = orthonormalise(R @ dR)
        self.assertLess(_ortho_err(R), 1e-9)


class TestVec9(unittest.TestCase):
    def test_row_major(self):
        M = torch.arange(9, dtype=DT).reshape(3, 3).expand(2, 4, 3, 3)
        v = mat_to_vec9(M)
        self.assertEqual(v.shape, (2, 4, 9))
        self.assertEqual(v[0, 0].tolist(), list(range(9)))  # R[0,0], R[0,1], R[0,2], ...
        torch.testing.assert_close(vec9_to_mat(v), M, rtol=0, atol=0)


class TestTimer(unittest.TestCase):
    def test_elapsed(self):
        with utils.Timer() as t:
            sum(range(1000))
        self.assertIsNotNone(t.elapsed_s)
        self.assertGreaterEqual(t.elapsed_s, 0.0)


if __name__ == "__main__":
    unittest.main()


class TestExpGradient(unittest.TestCase):
    """so3_exp must have finite, correct gradients at 0, tiny and generic angles
    (the prober's kinematic integrator backpropagates through it at hover)."""

    def test_gradient_finite_at_zero(self):
        w = torch.zeros(3, dtype=torch.float64, requires_grad=True)
        utils.so3_exp(w).sum().backward()
        self.assertTrue(torch.isfinite(w.grad).all())

    def test_gradcheck(self):
        for w0 in ([0.0, 0.0, 0.0], [1e-7, -2e-7, 3e-8], [0.3, -1.1, 0.7]):
            w = torch.tensor(w0, dtype=torch.float64, requires_grad=True)
            self.assertTrue(torch.autograd.gradcheck(utils.so3_exp, (w,), eps=1e-9, atol=1e-6))
