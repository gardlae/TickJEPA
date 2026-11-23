"""L-02: batched quadrotor simulator and Table I randomisation (CPU, float64).

DESIGN §4 sim invariants: hover within 1 cm over 10 s (drag off); energy conserved to
1e-6 relative over 1 s (drag off, no thrust); ||R^T R - I|| < 1e-9 over 1e4 steps.
"""

import dataclasses
import math
import time
import unittest

import numpy as np
import torch

from latmpc.sim import DEFAULT_RANGES, QuadParams, QuadSim, load_nominal
from latmpc.sim.quad import G
from latmpc.utils import mat_to_vec9, so3_exp

DT = torch.float64
NOM = load_nominal()
NO_DRAG = dataclasses.replace(NOM, drag=(0.0, 0.0, 0.0))


def _x0(B, R=None, p=None, v=None, w=None):
    x = torch.zeros(B, 18, dtype=DT)
    x[:, 6:15] = torch.eye(3, dtype=DT).reshape(9) if R is None else mat_to_vec9(R)
    for sl, val in ((slice(0, 3), p), (slice(3, 6), v), (slice(15, 18), w)):
        if val is not None:
            x[:, sl] = val
    return x


def _ortho_err(x):
    R = x[:, 6:15].reshape(-1, 3, 3)
    eye = torch.eye(3, dtype=x.dtype)
    return (R.transpose(1, 2) @ R - eye).flatten(1).norm(dim=-1).max().item()


class TestNominalParams(unittest.TestCase):
    def test_yaml_values(self):
        self.assertEqual(NOM.mass, 1.3)
        self.assertAlmostEqual(NOM.a_max, 4 * 1.3 * G / 4, places=3)  # T/W 4:1
        self.assertEqual(NOM.a_min, 0.0)
        s = 1.3 / 0.68
        for got, ref in zip(NOM.inertia, (0.007, 0.007, 0.012)):
            self.assertAlmostEqual(got, ref * s, places=6)
        self.assertEqual((NOM.arm, NOM.kf, NOM.km, NOM.motor_tau), (0.17, 8.54858e-06, 0.016, 0.0125))


class TestInvariants(unittest.TestCase):
    def test_hover_10s_within_1cm(self):
        yaws = torch.linspace(0, 2 * math.pi, 5, dtype=DT)[:-1]
        R = so3_exp(torch.stack((0 * yaws, 0 * yaws, yaws), -1))
        sim = QuadSim(NO_DRAG)
        sim.reset(_x0(4, R=R, p=torch.tensor([1.0, -2.0, 3.0], dtype=DT)))
        self.assertTrue(torch.allclose(sim.motor_thrust, torch.full((4, 4), NOM.mass * G / 4, dtype=DT)))
        hover = torch.full((4,), NOM.mass * G / 4, dtype=DT)
        max_dev = 0.0
        for _ in range(200):  # 200 x 50 ms = 10 s
            x = sim.step(hover, 0.05)
            max_dev = max(max_dev, (x[:, 0:3] - torch.tensor([1.0, -2.0, 3.0], dtype=DT)).norm(dim=-1).max().item())
        self.assertLess(max_dev, 0.01)

    def test_energy_conserved_no_thrust_no_drag(self):
        g = torch.Generator().manual_seed(0)
        B = 4
        R = so3_exp(torch.randn(B, 3, generator=g, dtype=DT))
        v = torch.randn(B, 3, generator=g, dtype=DT) * 2.0
        w = torch.randn(B, 3, generator=g, dtype=DT) * 3.0
        sim = QuadSim(NO_DRAG)
        sim.reset(_x0(B, R=R, v=v, w=w))
        sim.motor_thrust.zero_()
        J = torch.tensor(NOM.inertia, dtype=DT)

        def energy(x):
            return (0.5 * NOM.mass * (x[:, 3:6] ** 2).sum(-1) + NOM.mass * G * x[:, 2]
                    + 0.5 * (J * x[:, 15:18] ** 2).sum(-1))

        e0 = energy(sim.state)
        x = sim.step(torch.zeros(4, dtype=DT), 1.0)
        rel = ((energy(x) - e0).abs() / e0.abs()).max().item()
        self.assertLess(rel, 1e-6)
        self.assertGreater((x[:, 15:18] - w).abs().max().item(), 1e-3)  # it really tumbled

    def test_world_angular_momentum_conserved_asymmetric_inertia(self):
        """Catches a gyroscopic-term sign error (the energy test cannot)."""
        P = dataclasses.replace(NO_DRAG, inertia=(0.01, 0.02, 0.03))
        g = torch.Generator().manual_seed(1)
        B = 4
        R = so3_exp(torch.randn(B, 3, generator=g, dtype=DT))
        w = torch.randn(B, 3, generator=g, dtype=DT) * 3.0
        sim = QuadSim(P)
        sim.reset(_x0(B, R=R, w=w))
        sim.motor_thrust.zero_()
        J = torch.tensor(P.inertia, dtype=DT)

        def L_world(x):
            Rm = x[:, 6:15].reshape(B, 3, 3)
            return (Rm @ (J * x[:, 15:18]).unsqueeze(-1)).squeeze(-1)

        L0 = L_world(sim.state)
        x = sim.step(torch.zeros(4, dtype=DT), 1.0)
        self.assertLess((L_world(x) - L0).norm(dim=-1).max().item(), 1e-9)

    def test_step_rejects_non_multiple_dt_and_bad_shape(self):
        sim = QuadSim(NOM)
        sim.reset(_x0(2))
        with self.assertRaises(ValueError):
            sim.step(torch.zeros(4, dtype=DT), 0.0073 + 0.0004)
        with self.assertRaises(ValueError):
            sim.step(torch.zeros(2, 3, dtype=DT), 0.01)

    def test_orthonormal_1e4_steps_tumbling(self):
        g = torch.Generator().manual_seed(1)
        B = 16
        sim = QuadSim(NOM)
        x = sim.reset(_x0(B, w=torch.randn(B, 3, generator=g, dtype=DT) * 5.0))
        worst = _ortho_err(x)
        for _ in range(200):  # 200 x 50 substeps = 1e4 steps of 1 ms
            a = torch.rand(B, 4, generator=g, dtype=DT) * NOM.a_max
            x = sim.step(a, 0.05)
            worst = max(worst, _ortho_err(x))
        self.assertTrue(torch.isfinite(x).all())
        self.assertGreater(x[:, 15:18].norm(dim=-1).min().item(), 0.1)
        self.assertLess(worst, 1e-9)


class TestMotorsAndTorques(unittest.TestCase):
    def test_motor_lag_step_response(self):
        params = [dataclasses.replace(NOM, motor_tau=t) for t in (0.01, 0.03, 0.1)]
        sim = QuadSim(params)
        sim.reset(_x0(3))
        sim.motor_thrust.zero_()
        c = 8.0
        tau = torch.tensor([0.01, 0.03, 0.1], dtype=DT)[:, None]
        for k in range(1, 21):
            sim.step(torch.full((4,), c, dtype=DT), 0.005)
            expect = c * (1 - torch.exp(-k * 0.005 / tau))
            self.assertLess((sim.motor_thrust - expect).abs().max().item(), 1e-12)

    def _omega_after(self, delta):
        sim = QuadSim(NO_DRAG)
        sim.reset(_x0(1))
        a = torch.full((4,), NOM.mass * G / 4, dtype=DT) + torch.tensor(delta, dtype=DT)
        return sim.step(a, 0.02)[0, 15:18]

    def test_roll_pitch_yaw_signs(self):
        w = self._omega_after([0.5, 0.5, 0.0, 0.0])   # left motors up -> +roll
        self.assertGreater(w[0].item(), 1e-3)
        self.assertLess(w[1:].abs().max().item(), 1e-3 * abs(w[0].item()))
        w = self._omega_after([0.5, 0.0, 0.0, 0.5])   # front motors up -> nose up = -pitch
        self.assertLess(w[1].item(), -1e-3)
        self.assertLess(w[[0, 2]].abs().max().item(), 1e-3 * abs(w[1].item()))
        w = self._omega_after([0.5, 0.0, 0.5, 0.0])   # clockwise motors 0, 2 up -> +yaw
        self.assertGreater(w[2].item(), 1e-4)
        self.assertLess(w[:2].abs().max().item(), 1e-3 * abs(w[2].item()))
        # Magnitude: yaw torque km * 1.0 N over J_zz, with lag (initial rate check, loose).
        self.assertLess(w[2].item(), NOM.km * 1.0 / NOM.inertia[2] * 0.02)

    def test_clamp(self):
        sim = QuadSim(NOM)
        sim.reset(_x0(2))
        a = torch.tensor([[-5.0, 100.0, 3.0, NOM.a_max], [0.0, -1.0, 13.0, 1e9]], dtype=DT)
        sim.step(a, 1.0)  # 80 time constants
        expect = a.clamp(NOM.a_min, NOM.a_max)
        self.assertTrue(torch.allclose(sim.motor_thrust, expect, atol=1e-12))
        self.assertTrue(torch.equal(sim.clamp_action(a), expect))


class TestBatchingAndShapes(unittest.TestCase):
    def test_shapes(self):
        sim = QuadSim(NOM)
        self.assertEqual(tuple(sim.reset(_x0(7)).shape), (7, 18))
        self.assertEqual(tuple(sim.step(torch.zeros(7, 4, dtype=DT), 0.05).shape), (7, 18))
        self.assertEqual(tuple(sim.step(torch.zeros(4, dtype=DT), 0.01).shape), (7, 18))
        self.assertEqual(tuple(sim.reset(_x0(1)[0]).shape), (1, 18))
        self.assertEqual(sim.state.dtype, DT)
        with self.assertRaises(ValueError):
            sim.step(torch.zeros(4, dtype=DT), 1e-4)
        with self.assertRaises(ValueError):
            QuadSim([NOM, NOM]).reset(_x0(3))

    def test_substep_count_equivalence(self):
        a = torch.full((2, 4), 4.0, dtype=DT)
        s1, s2 = QuadSim(NOM), QuadSim(NOM)
        x0 = _x0(2, v=torch.tensor([1.0, 0.5, -0.2], dtype=DT), w=torch.tensor([0.3, -0.2, 0.1], dtype=DT))
        s1.reset(x0)
        s2.reset(x0)
        x1 = s1.step(a, 0.05)
        for _ in range(50):
            x2 = s2.step(a, 0.001)
        self.assertTrue(torch.equal(x1, x2))

    def test_batched_params_differ_per_env(self):
        light, heavy = NO_DRAG, dataclasses.replace(NO_DRAG, mass=2.0)
        sim = QuadSim([light, heavy])
        sim.reset(_x0(2))
        self.assertAlmostEqual(sim.motor_thrust[1, 0].item(), 2.0 * G / 4)
        x = sim.step(torch.full((4,), light.mass * G / 4, dtype=DT), 0.5)
        self.assertLess(abs(x[0, 2].item()), 1e-9)          # light one hovers
        self.assertLess(x[1, 2].item(), -0.1)               # heavy one sinks
        # Randomised params, same state and command -> different trajectories.
        sim = QuadSim(QuadSim.randomize(NOM, {}, 2, seed=3))
        x = sim.reset(_x0(2).clone())
        x = sim.step(torch.full((2, 4), 3.0, dtype=DT), 0.2)
        self.assertFalse(torch.equal(x[0], x[1]))


class TestRandomize(unittest.TestCase):
    def test_deterministic(self):
        a = QuadSim.randomize(NOM, {}, 50, seed=7)
        b = QuadSim.randomize(NOM, {}, 50, seed=7)
        c = QuadSim.randomize(NOM, {}, 50, seed=8)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertEqual(len(a), 50)
        self.assertIsInstance(a[0], QuadParams)

    def test_default_ranges_table_I(self):
        ps = QuadSim.randomize(NOM, {}, 2000, seed=0)
        col = lambda f: torch.tensor([getattr(p, f) for p in ps], dtype=DT)
        for f in ("mass", "kf", "km"):
            r = col(f) / getattr(NOM, f)
            self.assertTrue(0.5 <= r.min() and r.max() <= 1.5, f)
            self.assertTrue(r.min() < 0.55 and r.max() > 1.45, f)  # actually spans the range
        r = col("inertia") / torch.tensor(NOM.inertia, dtype=DT)
        self.assertTrue(0.7 <= r.min() and r.max() <= 1.3)
        self.assertFalse(torch.allclose(r[:, 0], r[:, 1]))     # per-axis draws
        t = col("motor_tau")
        self.assertTrue(0.01 <= t.min() and t.max() <= 0.1)
        d = col("drag")
        self.assertTrue(0.1 <= d.min() and d.max() <= 0.5)
        for f in ("arm", "a_min", "a_max"):                     # fixed unless overridden
            self.assertTrue(torch.all(col(f) == getattr(NOM, f)), f)
        self.assertEqual(set(DEFAULT_RANGES), {"mass", "inertia", "motor_tau", "drag", "kf", "km"})

    def test_ranges_override(self):
        base = QuadSim.randomize(NOM, {}, 20, seed=1)
        fixed_mass = QuadSim.randomize(NOM, {"mass": None}, 20, seed=1)
        self.assertTrue(all(p.mass == NOM.mass for p in fixed_mass))
        # Other fields keep their draws (independent per-field streams).
        self.assertEqual([p.drag for p in base], [p.drag for p in fixed_mass])
        narrow = QuadSim.randomize(NOM, {"motor_tau": (0.05, 0.05)}, 5, seed=1)
        self.assertTrue(all(p.motor_tau == 0.05 for p in narrow))
        amax = QuadSim.randomize(NOM, {"a_max": ("abs", 10.0, 11.0)}, 20, seed=1)
        self.assertTrue(all(10.0 <= p.a_max <= 11.0 for p in amax))
        rel = QuadSim.randomize(NOM, {"mass": ("rel", 0.9, 1.1)}, 20, seed=1)
        self.assertTrue(all(0.9 * 1.3 <= p.mass <= 1.1 * 1.3 for p in rel))
        with self.assertRaises(ValueError):
            QuadSim.randomize(NOM, {"masss": (0.5, 1.5)}, 2, seed=0)
        with self.assertRaises(ValueError):
            QuadSim.randomize(NOM, {"mass": ("rel", 2.0, 1.0)}, 2, seed=0)

    def test_no_global_rng_use(self):
        torch.manual_seed(0)
        before = torch.rand(1)
        torch.manual_seed(0)
        QuadSim.randomize(NOM, {}, 10, seed=5)
        self.assertTrue(torch.equal(torch.rand(1), before))


class TestThroughput(unittest.TestCase):
    def test_batch_1024_faster_than_10x_real_time(self):
        """B = 1024 envs x 1024 sim steps of 1 ms (1.024 s of sim time per env).

        "Batch of 1,024 steps at > 10x real time" is read as the aggregate factor
        B * sim_time / wall > 10 (env-seconds simulated per wall second). The per-env
        factor sim_time / wall is printed for reference, not asserted.
        """
        B, n = 1024, 1024
        sim = QuadSim(QuadSim.randomize(NOM, {}, B, seed=0))
        sim.reset(_x0(B))
        a = sim.motor_thrust.clone()
        sim.step(a, 0.01)  # warm-up, excluded
        t0 = time.perf_counter()
        for _ in range(n):
            sim.step(a, 1e-3)
        wall = time.perf_counter() - t0
        sim_t = n * 1e-3
        per_env, aggregate = sim_t / wall, B * sim_t / wall
        print(f"\n[L-02 throughput] B={B}, {n} x 1 ms steps, torch threads={torch.get_num_threads()}: "
              f"wall {wall:.3f} s, per-env RTF {per_env:.2f}x, aggregate RTF {aggregate:.0f}x")
        self.assertTrue(torch.isfinite(sim.state).all())
        self.assertGreater(aggregate, 10.0)


class TestInertiaTriangle(unittest.TestCase):
    """D-024 b: reject-and-resample inertia so Ixx+Iyy >= Izz and permutations hold."""

    @staticmethod
    def _ok(J):
        return all(J[i] <= J[(i + 1) % 3] + J[(i + 2) % 3] for i in range(3))

    def test_default_violates_about_a_quarter(self):
        ps = QuadSim.randomize(NOM, {}, 2000, seed=0)
        frac = np.mean([not self._ok(p.inertia) for p in ps])
        self.assertTrue(0.15 < frac < 0.35, frac)          # the documented ~25 %

    def test_no_violation_and_rejected_fraction(self):
        info = {}
        ps = QuadSim.randomize(NOM, {}, 2000, seed=0, inertia_triangle=True, info=info)
        self.assertTrue(all(self._ok(p.inertia) for p in ps))
        self.assertEqual(info["inertia_draws"], 2000)
        frac = info["inertia_rejected"] / (info["inertia_draws"] + info["inertia_rejected"])
        print(f"\n[inertia triangle] rejected {info['inertia_rejected']} of "
              f"{info['inertia_draws'] + info['inertia_rejected']} attempts = {frac:.3f}")
        self.assertTrue(0.15 < frac < 0.40, frac)
        for p in ps:                                       # still inside Table I
            for j, jn in zip(p.inertia, NOM.inertia):
                self.assertTrue(0.7 * jn - 1e-12 <= j <= 1.3 * jn + 1e-12)

    def test_deterministic_and_other_fields_unchanged(self):
        a = QuadSim.randomize(NOM, {}, 40, seed=5, inertia_triangle=True)
        b = QuadSim.randomize(NOM, {}, 40, seed=5, inertia_triangle=True)
        base = QuadSim.randomize(NOM, {}, 40, seed=5)
        self.assertEqual(a, b)
        for pa, pb in zip(a, base):
            self.assertEqual((pa.mass, pa.drag, pa.kf, pa.km, pa.motor_tau),
                             (pb.mass, pb.drag, pb.kf, pb.km, pb.motor_tau))
            if self._ok(pb.inertia):                       # valid draws are kept as drawn
                self.assertEqual(pa.inertia, pb.inertia)
        # per-domain: n = 1 draws with seed s equal the first of any longer call is NOT promised;
        # a single call is deterministic in its seed.
        self.assertEqual(QuadSim.randomize(NOM, {}, 1, seed=9, inertia_triangle=True),
                         QuadSim.randomize(NOM, {}, 1, seed=9, inertia_triangle=True))


if __name__ == "__main__":
    unittest.main()
