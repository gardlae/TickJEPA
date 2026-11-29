"""L-37: the hover first-plan warm start. The G1 amendment and the closed-loop smoke are in test_l37_gates.py."""

import unittest

import numpy as np
import torch

from latmpc.plan import MPPI, MPPIConfig
from latmpc.runtime import clock as ck
from latmpc.runtime.loop import run_episode, seed_hover_warm_start
from latmpc.sim import load_nominal
from latmpc.sim.refgen import gp_reference

NOM = load_nominal()


# --------------------------------------------------------------------------- warm start (loop.py)


class Recorder:
    """A DynamicsModel that records the a_fut of its first rollout call (the first plan's samples)."""
    name = "recorder"

    def __init__(self):
        self.first = None

    def rollout(self, x_hist, a_hist, a_fut):
        if self.first is None:
            self.first = a_fut.detach().clone()
        return x_hist[:, -1:].expand(-1, a_fut.shape[1], -1).contiguous()

    def cost_per_rollout_step(self):
        return {"flops": 0, "params": 0}


CFG = MPPIConfig(S=8, U=4, lam=100.0, chunk=8, use_cuda_graphs=False, cost_norm=False,
                 sigma=(1e-9, 1e-9, 1e-9, 1e-9), noise_space="motor")


class TestWarmStart(unittest.TestCase):
    def setUp(self):
        self.ref = gp_reference(1, 100, params=NOM, dt=0.01)
        a = self.ref.a_ref.copy()
        a[:] = 1.6 * NOM.hover_thrust()                 # a feed-forward far from hover (as a nominal a_ref on a light plant)
        self.ref_ff = dataclass_replace_ref(self.ref, a)

    def _first(self, **kw):
        m = Recorder()
        run_episode(m, CFG, None, ck.ConstantClock(ck.Trace.zeros(1)), self.ref_ff, NOM, T_s=0.1, dt_sim=5e-3, **kw)
        return m.first[0].mean(0)                       # (U, 4) mean over samples ~ the nominal sequence

    def test_default_is_reference_feed_forward(self):
        a = self._first()
        np.testing.assert_allclose(a.numpy(), 1.6 * NOM.hover_thrust(), rtol=1e-6)

    def test_hover_option(self):
        a = self._first(warm_start="hover")
        np.testing.assert_allclose(a.numpy(), NOM.hover_thrust(), rtol=1e-6)

    def test_explicit_ref_equals_default_bitwise(self):
        r0 = run_episode(Recorder(), CFG, None, ck.ConstantClock(ck.Trace.zeros(1)), self.ref, NOM, T_s=0.2, dt_sim=5e-3)
        r1 = run_episode(Recorder(), CFG, None, ck.ConstantClock(ck.Trace.zeros(1)), self.ref, NOM, T_s=0.2, dt_sim=5e-3,
                         warm_start="ref")
        self.assertTrue(np.array_equal(r0.x, r1.x))

    def test_bad_option(self):
        with self.assertRaises(ValueError):
            run_episode(Recorder(), CFG, None, ck.ConstantClock(ck.Trace.zeros(1)), self.ref, NOM, T_s=0.1,
                        warm_start="ff")

    def test_seed_helper_nominal(self):
        p = MPPI(Recorder(), CFG)
        h = np.full(4, NOM.hover_thrust())
        seed_hover_warm_start(p, h, CFG.U)
        u = p._nominal(torch.zeros(1, 10, 4, dtype=torch.float64), torch.ones(CFG.U, 4, dtype=torch.float64), True, CFG.U)
        np.testing.assert_allclose(u.numpy(), np.tile(h, (CFG.U, 1)))


def dataclass_replace_ref(ref, a_ref):
    import dataclasses
    return dataclasses.replace(ref, a_ref=a_ref)


if __name__ == "__main__":
    unittest.main()
