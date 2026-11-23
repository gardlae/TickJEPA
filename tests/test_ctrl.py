"""L-04: SE(3) geometric controller (CPU, float64).

Hover holds, a 1 m position step converges, the mixer matches quad.py's motor
numbering (restoring torque has the right sign), and GP references are tracked
across Table I vehicles.
"""

import math
import unittest

import numpy as np
import torch

from latmpc.ctrl import GeoGains, GeometricController
from latmpc.sim import QuadSim, load_nominal
from latmpc.sim.quad import _MIX, G
from latmpc.sim.refgen import gp_reference
from latmpc.utils import mat_to_vec9, so3_exp

NOM = load_nominal()
CTRL_DT = 0.01


def hover_state(p=(0.0, 0.0, 0.0)):
    x = torch.zeros(18, dtype=torch.float64)
    x[0:3] = torch.tensor(p, dtype=torch.float64)
    x[6:15] = torch.eye(3, dtype=torch.float64).reshape(9)
    return x


def run_fixed_ref(x0, x_ref, n_ticks, params=NOM):
    sim = QuadSim(params)
    ctrl = GeometricController(params)
    x = sim.reset(x0[None])
    xr = x_ref[None]
    z3 = torch.zeros(1, 3, dtype=torch.float64)
    xs, acts = [x], []
    for _ in range(n_ticks):
        a = ctrl(x, xr, z3, z3)
        x = sim.step(a, CTRL_DT)
        xs.append(x)
        acts.append(a)
    return torch.cat(xs), torch.cat(acts)


class TestGeometric(unittest.TestCase):
    def test_hover(self):
        xs, acts = run_fixed_ref(hover_state(), hover_state(), 300)
        self.assertLess(xs[:, 0:3].norm(dim=-1).max().item(), 0.01)
        np.testing.assert_allclose(acts[-1].numpy(), NOM.hover_thrust(), atol=1e-6)

    def test_position_step(self):
        xs, acts = run_fixed_ref(hover_state((1.0, -1.0, 0.5)), hover_state(), 500)
        err = xs[:, 0:3].norm(dim=-1)
        self.assertLess(err[-1].item(), 0.02)            # 5 s after a 1.5 m step
        self.assertLess(err.max().item(), 1.6)           # no large overshoot beyond the start
        self.assertTrue(bool(((acts >= NOM.a_min) & (acts <= NOM.a_max)).all()))

    def test_mixer_sign_matches_sim(self):
        # Rolled +10 deg about body x and pitched: the first command must produce a
        # restoring torque through the SIM's mixer (quad._MIX, arm/sqrt2, km).
        for axis in (0, 1):
            rv = torch.zeros(3, dtype=torch.float64)
            rv[axis] = math.radians(10.0)
            x0 = hover_state()
            x0[6:15] = mat_to_vec9(so3_exp(rv))
            ctrl = GeometricController(NOM)
            z3 = torch.zeros(1, 3, dtype=torch.float64)
            f = ctrl(x0[None], hover_state()[None], z3, z3)[0].numpy()
            d = NOM.arm / math.sqrt(2.0)
            u = (np.asarray(_MIX) * np.array([1.0, d, d, NOM.km])[:, None]) @ f
            self.assertLess(u[1 + axis], 0.0, f"axis {axis}: torque {u} not restoring")
            self.assertAlmostEqual(u[3], 0.0, places=9)

    def test_tracks_gp_reference_randomised(self):
        ps = QuadSim.randomize(NOM, {}, 4, seed=3)
        n = 300
        refs = [gp_reference(10 + i, n + 1, params=p, dt=CTRL_DT) for i, p in enumerate(ps)]
        Xr = torch.as_tensor(np.stack([r.x_ref for r in refs]))
        Ar = torch.as_tensor(np.stack([r.a for r in refs]))
        Wr = torch.as_tensor(np.stack([r.omega_dot for r in refs]))
        x0 = Xr[:, 0].clone()
        x0[:, 0:3] += 0.2
        sim = QuadSim(ps)
        ctrl = GeometricController(ps, GeoGains())
        x = sim.reset(x0)
        for k in range(n):
            x = sim.step(ctrl(x, Xr[:, k], Ar[:, k], Wr[:, k]), CTRL_DT)
        err = (x[:, 0:3] - Xr[:, n, 0:3]).norm(dim=-1)
        self.assertLess(err.max().item(), 0.03)  # 3 s after a 0.35 m offset


if __name__ == "__main__":
    unittest.main()
