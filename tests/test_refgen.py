"""L-03: GP reference generator + differential flatness (DESIGN §3.2, §4).

DESIGN §4 refgen invariant: the flat reference fed open-loop to the nominal sim
tracks within tolerance for 2 s; same seed -> same trajectory.

Open-loop tracking setup (stated, not hidden): the nominal sim (drag ON, motor
lag ON) starts at x_ref[0] with its motor state set to a_ref[0]; the
lag-compensated command a_cmd = a_ref + tau * d/dt a_ref is applied. Tolerances:
* default kernels, command held at sim rate (1 ms): 1 mm. Scratch measurement
  with a numpy port of the sim: ~2e-5 m; the remaining error is the 1 ms hold of
  a command that varies continuously.
* default kernels, command zero-order-held at the model step (50 ms, the DESIGN §1
  hold): 2 cm. Holding the start-of-interval value lags the command by ~25 ms;
  scratch measurement over seeds 0-29: 0.8-6.6 mm, so 2 cm is ~3x the worst seed.
* aggressive kernels (periods 3-6 s, |omega| up to ~3 rad/s, thrust 1.3-7 N, GP yaw,
  anisotropic drag) at sim rate: 5 cm (measured ~3.3 cm). Open loop the vehicle is
  unstable (attitude errors integrate twice into position), so small per-step
  errors grow; the negative control below shows that the tolerance discriminates.
"""

import dataclasses
import math
import unittest

import numpy as np
import torch

from latmpc.sim import QuadSim, load_nominal
from latmpc.sim.quad import G
from latmpc.sim.refgen import CALIBRATED_KERNELS, DEFAULT_KERNELS, RefTraj, gp_reference, kernel_fourier_weights

NOM = load_nominal()
ANISO = dataclasses.replace(NOM, drag=(0.1, 0.45, 0.3))
WITH_YAW = {**DEFAULT_KERNELS, "yaw": ((7.0, 1.3, 0.8),)}
FAST = {"x": ((3.0, 1.3, 1.0),), "y": ((4.0, 1.3, 1.0),), "z": ((5.0, 1.3, 0.3),),
        "yaw": ((6.0, 1.3, 1.0),)}
FIELDS = ("t", "p", "v", "a", "j", "s", "yaw", "x_ref", "a_ref", "a_cmd", "omega_dot", "thrust")


def _open_loop(refs, params, step, cmd="a_cmd"):
    """Max position error over 2 s; refs share t; one batched sim, one params per ref."""
    sim = QuadSim(list(params))
    x0 = torch.as_tensor(np.stack([r.x_ref[0] for r in refs]), dtype=torch.float64)
    sim.reset(x0)
    sim.motor_thrust = torch.as_tensor(np.stack([r.a_ref[0] for r in refs]), dtype=torch.float64)
    k = int(round(step / refs[0].dt))
    n = int(round(2.0 / step))
    cmds = np.stack([getattr(r, cmd) for r in refs])            # (B,T,4)
    p_ref = np.stack([r.p for r in refs])
    err = np.zeros(len(refs))
    for i in range(n):
        x = sim.step(torch.as_tensor(cmds[:, i * k]), step).numpy()
        err = np.maximum(err, np.linalg.norm(x[:, 0:3] - p_ref[:, (i + 1) * k], axis=-1))
    return err


class TestKernel(unittest.TestCase):
    def test_fourier_series_reproduces_kernel(self):
        tau = np.linspace(-40.0, 40.0, 801)
        for P, l in ((37.0, 1.3), (61.0, 3.0), (13.0, 4.0), (5.0, 0.5)):
            c = kernel_fourier_weights(l)
            series = (c[:, None] * np.cos(2 * math.pi * np.arange(len(c))[:, None] * tau / P)).sum(0)
            exact = np.exp(-2.0 * np.sin(math.pi * tau / P) ** 2 / l ** 2)
            self.assertLess(np.abs(series - exact).max(), 1e-12)

    def test_default_kernels_match_design(self):
        periods = {ax: tuple(k.period for k in ks) for ax, ks in DEFAULT_KERNELS.items()}
        self.assertEqual(periods, {"x": (37.0, 61.0, 13.0), "y": (17.0, 23.0, 52.0),
                                   "z": (19.0, 29.0, 53.0)})
        for ks in DEFAULT_KERNELS.values():
            self.assertEqual(tuple(k.length_scale for k in ks), (1.3, 3.0, 4.0))


class TestDeterminismAndShapes(unittest.TestCase):
    def test_same_seed_bit_identical_different_seed_differs(self):
        before = np.random.get_state()[1].copy()
        a, b, c = gp_reference(7, 60, WITH_YAW), gp_reference(7, 60, WITH_YAW), gp_reference(8, 60, WITH_YAW)
        self.assertTrue(np.array_equal(before, np.random.get_state()[1]))  # no global RNG use
        for f in FIELDS:
            self.assertTrue(np.array_equal(getattr(a, f), getattr(b, f)), f)
        for f in ("p", "x_ref", "a_ref"):
            self.assertFalse(np.allclose(getattr(a, f), getattr(c, f)), f)

    def test_shapes_dtypes_grid(self):
        T = 25
        r = gp_reference(0, T, p0=(1.0, 2.0, 3.0))
        self.assertIsInstance(r, RefTraj)
        shapes = {"t": (T,), "yaw": (T,), "thrust": (T,), "x_ref": (T, 18), "a_ref": (T, 4),
                  "a_cmd": (T, 4)}
        for f in FIELDS:
            arr = getattr(r, f)
            self.assertEqual(arr.dtype, np.float64, f)
            self.assertEqual(arr.shape, shapes.get(f, (T, 3)), f)
        np.testing.assert_allclose(r.t, 0.05 * np.arange(T), rtol=0, atol=1e-15)
        np.testing.assert_allclose(r.p[0], (1.0, 2.0, 3.0), atol=1e-12)
        np.testing.assert_array_equal(r.x_ref[:, 0:6], np.concatenate((r.p, r.v), -1))
        self.assertEqual(r.yaw.max(), 0.0)  # default: no yaw kernel -> psi = 0

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            gp_reference(0, 0)
        with self.assertRaises(ValueError):
            gp_reference(0, 10, {"w": ((1.0, 1.0, 1.0),)})


class TestFlatness(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.h = 1e-3
        cls.refs = {"default": gp_reference(3, 2001, dt=cls.h),
                    "fast_aniso": gp_reference(3, 2001, FAST, params=ANISO, dt=cls.h)}

    def test_kinematic_consistency_vs_finite_differences(self):
        h = self.h
        for name, r in self.refs.items():
            R = r.x_ref[:, 6:15].reshape(-1, 3, 3)
            om = r.x_ref[:, 15:18]
            dR = (R[2:] - R[:-2]) / (2 * h)
            W = np.swapaxes(R[1:-1], 1, 2) @ dR
            om_fd = 0.5 * np.stack((W[:, 2, 1] - W[:, 1, 2], W[:, 0, 2] - W[:, 2, 0],
                                    W[:, 1, 0] - W[:, 0, 1]), -1)
            pairs = ((r.p, r.v), (r.v, r.a), (r.a, r.j), (r.j, r.s), (om, r.omega_dot))
            for x, dx in pairs + ((None, None),):
                if x is None:
                    x_fd, ref = om_fd, om[1:-1]
                else:
                    x_fd, ref = (x[2:] - x[:-2]) / (2 * h), dx[1:-1]
                # central differences: error O(h^2 |x'''|); 1e-4 absolute is far above that
                self.assertLess(np.abs(x_fd - ref).max(), 1e-4 * max(1.0, np.abs(ref).max()), name)

    def test_rotation_orthonormal_and_newton_euler(self):
        for name, r in self.refs.items():
            P = ANISO if name == "fast_aniso" else NOM
            R = r.x_ref[:, 6:15].reshape(-1, 3, 3)
            self.assertLess(np.abs(np.swapaxes(R, 1, 2) @ R - np.eye(3)).max(), 1e-12)
            self.assertLess(np.abs(np.linalg.det(R) - 1.0).max(), 1e-12)
            # yaw convention: body y is orthogonal to x_c = (cos psi, sin psi, 0); body x leans along x_c
            c, s = np.cos(r.yaw), np.sin(r.yaw)
            self.assertLess(np.abs(R[:, 0, 1] * c + R[:, 1, 1] * s).max(), 1e-12)
            self.assertGreater((R[:, 0, 0] * c + R[:, 1, 0] * s).min(), 0.0)
            # translational dynamics of the sim hold exactly with the flat thrust
            v_b = np.einsum("tji,tj->ti", R, r.v)
            drag_w = np.einsum("tij,tj->ti", R, np.asarray(P.drag) * v_b)
            resid = P.mass * r.a - (r.thrust[:, None] * R[:, :, 2] - drag_w - P.mass * G * np.eye(3)[2])
            self.assertLess(np.abs(resid).max(), 1e-9, name)
            self.assertLess(np.abs(r.a_ref.sum(-1) - r.thrust).max(), 1e-9, name)


class TestOpenLoopTracking(unittest.TestCase):
    """DESIGN §4: the flat reference fed open-loop to the nominal sim tracks for 2 s.

    Note (L-03 critic): the default kernels are close to hover (max |a| ~ 0.17 m/s^2,
    max |omega| ~ 0.01 rad/s), so on them even `a_ref` without the motor-lag inverse
    stays under 1 mm. Only the FAST case (and its negative control) exercises the lag
    compensation in `a_cmd`.
    """

    def test_open_loop_sim_rate(self):
        refs = [gp_reference(1, 2001, None, dt=1e-3), gp_reference(1, 2001, WITH_YAW, dt=1e-3),
                gp_reference(1, 2001, FAST, params=ANISO, dt=1e-3)]
        err = _open_loop(refs, [NOM, NOM, ANISO], 1e-3)
        print(f"\n[refgen] open-loop 2 s max |p err| (default, +yaw, fast+aniso): {err}")
        self.assertLess(err[0], 1e-3)
        self.assertLess(err[1], 1e-3)
        self.assertLess(err[2], 0.05)
        # Negative control: same aggressive ref without the motor-lag inverse drifts far off.
        bad = _open_loop(refs[2:], [ANISO], 1e-3, cmd="a_ref")
        self.assertGreater(bad[0], 0.2)

    def test_open_loop_model_step_zoh(self):
        refs = [gp_reference(s, 41) for s in (1, 2)]
        err = _open_loop(refs, [NOM, NOM], 0.05)
        print(f"\n[refgen] open-loop 2 s, 50 ms ZOH, default kernels: {err}")
        self.assertLess(err.max(), 0.02)


class TestLimits(unittest.TestCase):
    def test_default_kernels_inside_actuator_limits(self):
        for seed in range(20):
            r = gp_reference(seed, 1200)  # 60 s
            self.assertTrue(r.within_limits(NOM, "a_ref"), seed)
            self.assertTrue(r.within_limits(NOM, "a_cmd"), seed)


class TestCalibratedKernels(unittest.TestCase):
    """D-024 c. Documented result (results/ref_calibration.md, 100 seeds, 10 s):
    mean speed 2.945 m/s, p95 |a| 3.396 m/s^2 (targets 2 and 5 are not jointly reachable
    by amplitude alone). Here 30 seeds, tolerance 15 % around the documented values."""

    def test_default_kernels_unchanged(self):
        self.assertEqual([k.sigma for k in DEFAULT_KERNELS["x"]], [1.0] * 3)
        self.assertEqual([k.sigma for k in DEFAULT_KERNELS["z"]], [0.5] * 3)

    def test_same_periods_scaled_sigmas(self):
        for ax in "xyz":
            for d, c in zip(DEFAULT_KERNELS[ax], CALIBRATED_KERNELS[ax]):
                self.assertEqual((d.period, d.length_scale), (c.period, c.length_scale))
        self.assertAlmostEqual(CALIBRATED_KERNELS["x"][0].sigma, 6.2793)
        self.assertAlmostEqual(CALIBRATED_KERNELS["z"][0].sigma / CALIBRATED_KERNELS["x"][0].sigma, 0.25, places=3)

    def test_speed_and_acceleration_targets(self):
        refs = [gp_reference(s, 200, CALIBRATED_KERNELS) for s in range(30)]
        speed = np.mean([np.linalg.norm(r.v, axis=-1).mean() for r in refs])
        acc95 = np.percentile(np.concatenate([np.linalg.norm(r.a, axis=-1) for r in refs]), 95)
        print(f"\n[calibrated kernels, 30 seeds] mean speed {speed:.3f} m/s, p95 |a| {acc95:.3f} m/s^2")
        self.assertLess(abs(speed / 2.000 - 1), 0.15)      # speed-only calibration (100 seeds: 2.000)
        self.assertLess(abs(acc95 / 2.307 - 1), 0.15)


if __name__ == "__main__":
    unittest.main()
