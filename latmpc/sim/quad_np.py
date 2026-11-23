"""One-env numpy twin of :class:`latmpc.sim.quad.QuadSim` for the LIVE plant process (PREREG A4, D-064).

On the Jetson's torch build one small float64 op costs about 4-6 us (1 us on the laptop), so ``QuadSim.step``'s ten
RK4 substeps of a 10 ms tick took 23 ms on an Orin core at 15W-jc: the LIVE plant ran 2.3x slower than real time
(D-064). This class runs the same integrator in numpy (4.5 ms per tick there). It is built from a ``QuadSim``
(the same parameter values, the same orthonormalised start state and hover thrust, the same motor-lag factor computed
by torch) and follows ``QuadSim.step``'s operations in the same order; the summation order inside the 3- and 4-term
matrix products may differ, so it agrees to about 1e-14 rather than bit for bit (``tests/test_quad_np.py``).
Single env, float64, CPU. REPLAY / CONSTANT / QUANTILE episodes and every other user keep ``QuadSim``.
"""

from __future__ import annotations

import numpy as np
import torch

from latmpc.sim.quad import QuadParams, QuadSim


def _np(t: torch.Tensor) -> np.ndarray:
    return t.detach().cpu().numpy().astype(np.float64)


class QuadSimNP:
    """``reset(x0) -> (18,)``, ``clamp_action(a) -> (4,)``, ``step(a_cmd, dt) -> (18,)``, as ``QuadSim`` for B = 1."""

    def __init__(self, params: QuadParams, dt_sim: float = 1e-3):
        if not isinstance(params, QuadParams):
            raise TypeError("QuadSimNP takes one QuadParams (single env)")
        self._sim = QuadSim(params, dt_sim=dt_sim)     # validates params and dt_sim
        self.params, self.dt_sim = params, self._sim.dt_sim
        self._p = None

    def reset(self, x0) -> np.ndarray:
        sim = self._sim
        x0 = torch.as_tensor(np.asarray(x0, dtype=np.float64))
        if x0.dim() == 2 and x0.shape[0] != 1:
            raise ValueError(f"QuadSimNP is single-env: x0 must be (18,) or (1,18), got {tuple(x0.shape)}")
        sim.reset(x0)                                  # QuadSim's checks, orthonormalise and hover thrust
        self._mix_T, self._mix_scale = _np(sim._mix_T), _np(sim._mix_scale)[0]
        self._drag, self._inertia, self._inv_inertia = _np(sim.drag)[0], _np(sim.inertia)[0], _np(sim.inv_inertia)[0]
        self._inv_mass = float(_np(sim.inv_mass)[0, 0])
        self._g, self._eye = _np(sim._g), _np(sim._eye)
        self._a_min, self._a_max = float(_np(sim.a_min)[0, 0]), float(_np(sim.a_max)[0, 0])
        self._e_half = float(_np(torch.exp(-0.5 * sim.dt_sim / sim.motor_tau))[0, 0])   # as QuadSim.step
        self._p, self._v, self._R, self._w = _np(sim._p)[0], _np(sim._v)[0], _np(sim._R)[0], _np(sim._w)[0]
        self.motor_thrust = _np(sim.motor_thrust)[0]
        return self.state

    @property
    def state(self) -> np.ndarray:
        if self._p is None:
            raise RuntimeError("call reset() first")
        return np.concatenate((self._p, self._v, self._R.reshape(9), self._w))

    def clamp_action(self, a) -> np.ndarray:
        if self._p is None:
            raise RuntimeError("call reset() first")
        return np.maximum(np.minimum(np.asarray(a, dtype=np.float64), self._a_max), self._a_min)

    def _deriv(self, v, R, w, f):
        u = (f @ self._mix_T) * self._mix_scale       # F_z, tau_x, tau_y, tau_z
        Fz, tau = u[0], u[1:4]
        z_b = R[:, 2]
        v_body = R.T @ v
        drag_w = R @ (self._drag * v_body)
        dv = (Fz * z_b - drag_w) * self._inv_mass - self._g
        x, y, z = w
        dR = R @ np.array(((0.0, -z, y), (z, 0.0, -x), (-y, x, 0.0)))
        Jw = self._inertia * w
        dw = (tau - np.cross(w, Jw)) * self._inv_inertia
        return v, dv, dR, dw

    def step(self, a_cmd, dt: float) -> np.ndarray:
        """Integrate ``dt`` seconds holding the clamped command (QuadSim.step's RK4 and Newton-Schulz step)."""
        if self._p is None:
            raise RuntimeError("call reset() first")
        n = int(round(dt / self.dt_sim))
        if n < 1:
            raise ValueError(f"dt={dt} is shorter than half of dt_sim={self.dt_sim}")
        if abs(n * self.dt_sim - dt) > 1e-9:
            raise ValueError(f"dt={dt} is not a whole number of dt_sim={self.dt_sim} substeps")
        a = np.asarray(a_cmd, dtype=np.float64).reshape(-1)
        if a.shape != (4,):
            raise ValueError(f"a_cmd must be (4,) or (1,4), got {np.shape(a_cmd)}")
        a = self.clamp_action(a)
        h = self.dt_sim
        e_half = self._e_half
        e_full = e_half * e_half
        p, v, R, w, f = self._p, self._v, self._R, self._w, self.motor_thrust
        h2, h6 = 0.5 * h, h / 6.0
        for _ in range(n):
            df = f - a
            f_mid = a + df * e_half
            f_end = a + df * e_full
            k1p, k1v, k1R, k1w = self._deriv(v, R, w, f)
            k2p, k2v, k2R, k2w = self._deriv(v + h2 * k1v, R + h2 * k1R, w + h2 * k1w, f_mid)
            k3p, k3v, k3R, k3w = self._deriv(v + h2 * k2v, R + h2 * k2R, w + h2 * k2w, f_mid)
            k4p, k4v, k4R, k4w = self._deriv(v + h * k3v, R + h * k3R, w + h * k3w, f_end)
            p = p + h6 * (k1p + 2.0 * (k2p + k3p) + k4p)
            v = v + h6 * (k1v + 2.0 * (k2v + k3v) + k4v)
            R = R + h6 * (k1R + 2.0 * (k2R + k3R) + k4R)
            w = w + h6 * (k1w + 2.0 * (k2w + k3w) + k4w)
            R = 0.5 * R @ (3.0 * self._eye - R.T @ R)   # Newton-Schulz polar step
            f = f_end
        self._p, self._v, self._R, self._w, self.motor_thrust = p, v, R, w, f
        return self.state
