"""PREREG A4 / D-064: ``QuadSimNP`` (the LIVE plant process's numpy integrator) against ``QuadSim``.

The LIVE plant on the Orin ran 2.3x slower than real time (torch's per-op cost on the Jetson; D-064). The numpy twin
must fly the same plant: same start, same clamp, same trajectory to ~1e-14 over long runs, on the nominal plant and
on Table I draws (A1's randomised arm), with saturating commands; and the LIVE loop must use it and say so.
"""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import torch

from latmpc.sim import QuadSim, load_nominal
from latmpc.sim.quad import DEFAULT_RANGES
from latmpc.sim.quad_np import QuadSimNP

LM = Path(__file__).resolve().parents[1]


def _x0(p=(0.3, -0.2, 1.5), v=(0.5, 0.1, -0.2), yaw=0.4, w=(0.2, -0.1, 0.3)):
    c, s = np.cos(yaw), np.sin(yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return np.concatenate((p, v, R.reshape(9), w)).astype(np.float64)


def _fly(params, acts, x0, dt_sim=1e-3):
    sim, sn = QuadSim(params, dt_sim=dt_sim), QuadSimNP(params, dt_sim=dt_sim)
    xt, xn = sim.reset(torch.as_tensor(x0))[0].numpy(), sn.reset(x0)
    worst = float(np.max(np.abs(xn - xt)))
    for a in acts:
        xt = sim.step(torch.as_tensor(a), 0.01)[0].numpy()
        xn = sn.step(a, 0.01)
        worst = max(worst, float(np.max(np.abs(xn - xt) / (1.0 + np.abs(xt)))))
    return worst, xt, xn, sim, sn


class TestQuadSimNP(unittest.TestCase):
    def test_matches_quadsim_on_nominal_and_table1_plants(self):
        nom = load_nominal()
        plants = [nom] + QuadSim.randomize(nom, DEFAULT_RANGES, 3, seed=11)
        rng = np.random.default_rng(0)
        for i, p in enumerate(plants):
            hov = p.hover_thrust()
            acts = hov * (1.0 + 0.2 * rng.standard_normal((600, 4)))
            acts[100:110] = p.a_max * 1.5            # saturate high and low: the clamp must agree
            acts[200:205] = p.a_min - 1.0
            with self.subTest(plant=i):
                worst, xt, xn, sim, sn = _fly(p, acts, _x0())
                self.assertLess(worst, 1e-11)
                np.testing.assert_allclose(sn.motor_thrust, sim.motor_thrust[0].numpy(), rtol=1e-12, atol=1e-12)
                R = xn[6:15].reshape(3, 3)
                np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)

    def test_hover_from_rest_and_start_state(self):
        p = load_nominal()
        x0 = _x0(v=(0, 0, 0), w=(0, 0, 0))
        worst, xt, xn, sim, sn = _fly(p, [np.full(4, p.hover_thrust())] * 300, x0)
        self.assertLess(worst, 1e-12)
        sn2 = QuadSimNP(p)
        np.testing.assert_array_equal(sn2.reset(x0), QuadSim(p).reset(torch.as_tensor(x0))[0].numpy())
        np.testing.assert_array_equal(sn2.reset(x0[None]), sn2.state)                  # (1,18) accepted

    def test_clamp_and_argument_checks(self):
        p = load_nominal()
        sn = QuadSimNP(p)
        with self.assertRaises(RuntimeError):
            sn.step(np.zeros(4), 0.01)                    # before reset
        sn.reset(_x0())
        sim = QuadSim(p)
        sim.reset(torch.as_tensor(_x0()))
        a = np.array([-1.0, 0.5 * p.a_max, 2.0 * p.a_max, p.a_min])
        np.testing.assert_array_equal(sn.clamp_action(a), sim.clamp_action(torch.as_tensor(a))[0].numpy())
        for bad in (lambda: sn.step(np.zeros(4), 0.0105), lambda: sn.step(np.zeros(4), 1e-4),
                    lambda: sn.step(np.zeros(3), 0.01), lambda: sn.reset(np.stack((_x0(), _x0()))),
                    lambda: QuadSimNP([p, p])):
            with self.assertRaises((ValueError, TypeError)):
                bad()

    def test_live_plant_process_uses_it_and_rows_say_so(self):
        """A LIVE episode's plant process integrates with QuadSimNP; the row notes plant_impl and sim_overruns."""
        from latmpc import manifest as M
        from latmpc.runtime import loop
        cfg = LM / "configs" / "prereg" / "base_episode.yaml"
        with tempfile.TemporaryDirectory() as d, mock.patch("torch.cuda.is_available", return_value=False):
            with open(os.devnull, "w") as dn, mock.patch("sys.stdout", dn):
                loop.run_from_config(cfg, Path(d) / "m.csv",
                                     overrides=["T_s=0.3", 'clock={"mode": "LIVE"}', 'model={"kind": "nominal"}',
                                                'policy={"kind": "fixed", "S": 16, "U": 10}', "mppi.S=16"])
            [row] = M.read_manifest(Path(d) / "m.csv")
        self.assertRegex(row["notes"], r"; loop_unix1=[0-9.]+; plant_impl=numpy; sim_overruns=\d+; ")
        src = (LM / "latmpc" / "runtime" / "loop.py").read_text()
        worker = src[src.index("def _sim_worker"):src.index("def _budget_of")]
        self.assertIn("QuadSimNP(params, dt_sim=dt_sim)", worker)
        self.assertNotIn("QuadSim(params", worker)

    @unittest.skipUnless(os.environ.get("LATMPC_SLOW") == "1", "timing check (LATMPC_SLOW=1)")
    def test_faster_than_quadsim(self):
        p = load_nominal()
        sim, sn = QuadSim(p), QuadSimNP(p)
        sim.reset(torch.as_tensor(_x0()))
        sn.reset(_x0())
        a = np.full(4, p.hover_thrust())
        import time
        t = time.perf_counter()
        for _ in range(50):
            sim.step(torch.as_tensor(a), 0.01)
        tt = time.perf_counter() - t
        t = time.perf_counter()
        for _ in range(50):
            sn.step(a, 0.01)
        self.assertLess(time.perf_counter() - t, tt)


if __name__ == "__main__":
    unittest.main()
