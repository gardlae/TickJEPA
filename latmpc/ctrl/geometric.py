"""SE(3) geometric tracking controller (Lee, Leok, McClamroch, CDC 2010), data generation only.

DESIGN §2/§3.2: the controller that tracks the GP reference to make training data.
Batched torch, works in the dtype of the state (use float64).

Control law (world z up, FLU body, R body->world, omega in body; DESIGN §1)::

    e_p = p - p_d,  e_v = v - v_d
    f_w = m (-kx e_p - kv e_v + a_d + g e3) + R diag(drag) R^T v     # desired world force
    F   = f_w . (R e3)                                                # collective thrust
    b3c = f_w / |f_w|,  b1d = (cos psi_d, sin psi_d, 0)
    b2c = b3c x b1d / |.|,  b1c = b2c x b3c,  Rc = [b1c b2c b3c]
    e_R = 1/2 vee(Rc^T R - R^T Rc),  e_w = w - R^T Rc w_d
    tau = -kR e_R - kw e_w + w x J w - J (hat(w) R^T Rc w_d - R^T Rc w_dot_d)
    f   = clamp(M^-1 [F, tau], a_min, a_max)                          # X mixer of quad.py

Choices where the paper/DESIGN are silent, each [assume]
---------------------------------------------------------
* [assume] Gains are normalised so one set works across Table I randomisation:
  ``kx, kv`` multiply the mass (units 1/s^2, 1/s) and ``kR, kw`` multiply the
  diagonal inertia per axis (1/s^2, 1/s). Defaults in :class:`GeoGains`.
* [assume] Feed-forward comes from the reference (:class:`latmpc.sim.refgen.RefTraj`):
  ``a_d``, the reference yaw (read from the reference attitude), body rate ``w_d``
  and ``w_dot_d``. Lee et al. differentiate ``Rc`` instead; using the flat
  reference's ``w_d, w_dot_d`` is the usual simplification.
* [assume] The drag term uses the current ``R`` and ``v`` with the controller's
  ``drag`` parameters (the episode's own parameters in data generation).
* [assume] No motor-lag compensation and no integral term; individual motor
  thrusts are clamped to ``[a_min, a_max]`` after mixing (no thrust/torque
  prioritisation).
* The mixer is built exactly as ``QuadSim`` builds it (``quad._MIX``, ``arm/sqrt(2)``,
  ``km``), so motor numbering matches :mod:`latmpc.sim.quad`.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Sequence

import numpy as np
import torch
from torch import Tensor

from latmpc.sim.quad import _MIX, G, QuadParams
from latmpc.utils import hat, vee, vec9_to_mat


@dataclasses.dataclass
class GeoGains:
    """Normalised gains [assume]: position/velocity per unit mass, attitude/rate per unit inertia.

    Defaults picked by a small probe (L-04 build, 2026-11-06; not a manifest run): 64
    Table I vehicles (a quarter forced to motor_tau = 0.1 s), 0.5 m / 0.5 m/s / 20 deg /
    1 rad/s start perturbations, default GP references, 10 s at 100 Hz. (6, 4.5, 60, 12)
    left one tau = 0.1 s vehicle oscillating (1.9 m error at 2 s); (4, 3.5, 40, 10) gave
    every vehicle < 1.2 cm error after 3 s and < 3 mm at 10 s.
    """

    kx: float = 4.0     # 1/s^2
    kv: float = 3.5     # 1/s
    kR: float = 40.0    # 1/s^2 (times J per axis)
    kw: float = 10.0    # 1/s   (times J per axis)


class GeometricController:
    """Batched SE(3) controller for ``B`` vehicles (one :class:`QuadParams` each, or one shared)."""

    def __init__(self, params: QuadParams | Sequence[QuadParams], gains: GeoGains | None = None,
                 dtype: torch.dtype = torch.float64, device="cpu"):
        plist = [params] if isinstance(params, QuadParams) else list(params)
        if not plist:
            raise ValueError("need at least one QuadParams")
        self.gains = gains or GeoGains()
        self.dtype, self.device = dtype, torch.device(device)

        def t(a):
            return torch.as_tensor(np.asarray(a, dtype=np.float64), dtype=dtype, device=self.device)

        self.mass = t([p.mass for p in plist])[:, None]                     # (P,1)
        self.J = t([p.inertia for p in plist])                              # (P,3)
        self.drag = t([p.drag for p in plist])                              # (P,3)
        self.a_min = t([p.a_min for p in plist])[:, None]
        self.a_max = t([p.a_max for p in plist])[:, None]
        mix = np.asarray(_MIX, dtype=np.float64)
        Minv = []
        for p in plist:
            d = p.arm / math.sqrt(2.0)
            M = mix * np.array([1.0, d, d, p.km])[:, None]
            Minv.append(np.linalg.inv(M))
        self.Minv = t(np.stack(Minv))                                       # (P,4,4)
        self._e3 = t([0.0, 0.0, 1.0])

    def __call__(self, x: Tensor, x_ref: Tensor, acc_ref: Tensor, w_dot_ref: Tensor) -> Tensor:
        """Motor thrusts (B,4) for states ``x`` (B,18) tracking ``x_ref`` (B,18).

        ``acc_ref`` (B,3) is the reference acceleration and ``w_dot_ref`` (B,3)
        the reference body angular acceleration (both from RefTraj).
        """
        g = self.gains
        x = torch.as_tensor(x, dtype=self.dtype, device=self.device)
        xr = torch.as_tensor(x_ref, dtype=self.dtype, device=self.device)
        acc = torch.as_tensor(acc_ref, dtype=self.dtype, device=self.device)
        wdd = torch.as_tensor(w_dot_ref, dtype=self.dtype, device=self.device)
        p, v, R, w = x[:, 0:3], x[:, 3:6], vec9_to_mat(x[:, 6:15]), x[:, 15:18]
        pd, vd, Rd, wd = xr[:, 0:3], xr[:, 3:6], vec9_to_mat(xr[:, 6:15]), xr[:, 15:18]

        e_p, e_v = p - pd, v - vd
        v_body = (R.transpose(1, 2) @ v.unsqueeze(-1)).squeeze(-1)
        drag_w = (R @ (self.drag * v_body).unsqueeze(-1)).squeeze(-1)
        f_w = self.mass * (-g.kx * e_p - g.kv * e_v + acc + G * self._e3) + drag_w
        F = (f_w * R[:, :, 2]).sum(-1, keepdim=True)

        b3 = f_w / f_w.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        psi = torch.atan2(Rd[:, 1, 0], Rd[:, 0, 0])
        b1d = torch.stack((torch.cos(psi), torch.sin(psi), torch.zeros_like(psi)), -1)
        b2 = torch.linalg.cross(b3, b1d, dim=-1)
        b2 = b2 / b2.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        b1 = torch.linalg.cross(b2, b3, dim=-1)
        Rc = torch.stack((b1, b2, b3), -1)

        RtRc = R.transpose(1, 2) @ Rc
        e_R = 0.5 * vee(Rc.transpose(1, 2) @ R - R.transpose(1, 2) @ Rc)
        wd_b = (RtRc @ wd.unsqueeze(-1)).squeeze(-1)
        wdd_b = (RtRc @ wdd.unsqueeze(-1)).squeeze(-1)
        e_w = w - wd_b
        J = self.J
        Jw = J * w
        tau = (-g.kR * J * e_R - g.kw * J * e_w + torch.linalg.cross(w, Jw, dim=-1)
               - J * ((hat(w) @ wd_b.unsqueeze(-1)).squeeze(-1) - wdd_b))
        u = torch.cat((F, tau), -1)                                          # (B,4)
        f = (self.Minv @ u.unsqueeze(-1)).squeeze(-1)
        return torch.maximum(torch.minimum(f, self.a_max), self.a_min)
