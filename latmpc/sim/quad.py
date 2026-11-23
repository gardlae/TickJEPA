"""Batched rigid-body quadrotor simulator with motor lag (DESIGN §1, §3.1, §4).

Conventions (DESIGN §1)
-----------------------
* State ``x = [p(3), v(3), R(9, row-major, body->world), w(3, body)]``, shape (B, 18).
* World z up, gravity ``-g e3`` with g = 9.81; body frame FLU (x forward, y left, z up).
* Action ``a = [f0, f1, f2, f3]``: commanded motor thrusts in N, clamped to
  ``[a_min, a_max]`` per env before entering the motor lag.
* Integration: classical RK4 at ``dt_sim`` (default 1 ms). ``step(a_cmd, dt)``
  runs ``round(dt / dt_sim)`` substeps holding the (clamped) command.

Dtype: the simulator works in the dtype of the ``x0`` passed to :meth:`QuadSim.reset`.
Use float64 (the tests do); the orthonormality invariant (< 1e-9) assumes it.

Motor numbering and signs (X configuration, ``d = arm / sqrt(2)``)
------------------------------------------------------------------
=====  ================  ==================  ==========================  ==========
motor  position (body)   location            spin (seen from above)      yaw torque
=====  ================  ==================  ==========================  ==========
0      (+d, +d, 0)       front-left          clockwise                   +km f0
1      (-d, +d, 0)       rear-left           counter-clockwise           -km f1
2      (-d, -d, 0)       rear-right          clockwise                   +km f2
3      (+d, -d, 0)       front-right         counter-clockwise           -km f3
=====  ================  ==================  ==========================  ==========

A rotor's drag torque on the body opposes its spin, so a clockwise rotor
pushes the body counter-clockwise (+z yaw). Each motor's thrust acts along
body +z at its position, so the body wrench is::

    F_z   = f0 + f1 + f2 + f3
    tau_x = d (f0 + f1 - f2 - f3)     # left motors up -> +roll (right side down)
    tau_y = d (-f0 + f1 + f2 - f3)    # front motors up -> -pitch (nose up)
    tau_z = km (f0 - f1 + f2 - f3)

Dynamics
--------
::

    p' = v
    v' = (F_z R e3 - R diag(drag) R^T v) / m - g e3
    R' = R hat(w)
    w' = J^-1 (tau - w x J w),  J = diag(inertia)
    f' = (clamp(a_cmd) - f) / motor_tau     (internal motor-thrust state, per env)

The motor lag is linear with a held command, so its exact solution is used
at the RK4 stage times (t, t + h/2, t + h); the step response is therefore
exactly ``1 - exp(-t / tau)``. After each RK4 substep R is re-orthonormalised
with one Newton-Schulz polar iteration ``R <- R (3I - R^T R) / 2`` (quadratic
convergence; cheap matmuls instead of an SVD).

Motor state at reset: **hover** thrust ``m g / 4`` per motor (clamped to
``[a_min, a_max]``), per env. The state is the public attribute
``motor_thrust`` (B, 4); set it after ``reset`` for other initial conditions.

``kf`` (thrust per rotor speed squared) does not enter these dynamics because
the action is thrust, not rotor speed. It is carried (and randomised, Table I)
for conversions and for later models; ``a_max`` is a fixed platform limit
unless ``ranges`` overrides it.
"""

from __future__ import annotations

import dataclasses
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
import yaml
from torch import Tensor

from latmpc.config import from_dict
from latmpc.utils import hat, orthonormalise

G = 9.81

#: experiments/latent-mpc/configs/platform_nominal.yaml
NOMINAL_YAML = Path(__file__).resolve().parents[2] / "configs" / "platform_nominal.yaml"

#: Table I [S§V-B]. ("rel", lo, hi): multiply the nominal value by U(lo, hi);
#: Note [assume]: independent per-axis inertia draws give physically impossible
#: inertia (Ixx + Iyy < Izz) in about 25 % of draws (critic probe, 2026-11-05);
#: numerically harmless, and Table I gives per-axis ranges.
#: ("abs", lo, hi): draw U(lo, hi). Vector fields (inertia, drag) draw each axis
#: independently [assume]. Keys absent here (arm, a_min, a_max) stay nominal.
DEFAULT_RANGES: dict[str, tuple[str, float, float]] = {
    "mass": ("rel", 0.5, 1.5),
    "inertia": ("rel", 0.7, 1.3),
    "motor_tau": ("abs", 0.01, 0.1),
    "drag": ("abs", 0.1, 0.5),
    "kf": ("rel", 0.5, 1.5),
    "km": ("rel", 0.5, 1.5),
}

# Fixed order -> fixed per-field RNG stream index (adding/removing a range does
# not change the draws of the other fields).
_FIELDS = ("mass", "inertia", "arm", "kf", "km", "motor_tau", "drag", "a_min", "a_max")
_VECTOR_FIELDS = ("inertia", "drag")


def _inertia_ok(J) -> bool:
    """Triangle inequality of principal moments: each is <= the sum of the other two."""
    a, b, c = (float(v) for v in J)
    return a + b >= c and a + c >= b and b + c >= a


@dataclasses.dataclass
class QuadParams:
    """One platform (DESIGN §3.1). Batched sims take a sequence of these."""

    mass: float
    inertia: tuple[float, float, float]
    arm: float
    kf: float
    km: float
    motor_tau: float
    drag: tuple[float, float, float]
    a_min: float
    a_max: float

    @classmethod
    def from_yaml(cls, path: str | Path) -> "QuadParams":
        """Read the ``params:`` block of a platform YAML (other top-level keys are notes)."""
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
        if "params" not in data:
            raise ValueError(f"{path}: no 'params' block")
        return from_dict(cls, data["params"])

    def hover_thrust(self) -> float:
        return self.mass * G / 4.0


def load_nominal(path: str | Path | None = None) -> QuadParams:
    """Nominal platform from ``configs/platform_nominal.yaml`` (DESIGN §5.1)."""
    return QuadParams.from_yaml(NOMINAL_YAML if path is None else path)


# Sign matrix: [F_z, tau_x / d, tau_y / d, tau_z / km] = _MIX @ f (see module docstring).
_MIX = ((1.0, 1.0, 1.0, 1.0),
        (1.0, 1.0, -1.0, -1.0),
        (-1.0, 1.0, 1.0, -1.0),
        (1.0, -1.0, 1.0, -1.0))


class QuadSim:
    """Batched quadrotor simulator (torch). Params are stored as (P, ...) tensors,
    P = 1 (broadcast to any batch) or P = number of envs."""

    def __init__(self, params: QuadParams | Sequence[QuadParams], device="cpu", dt_sim=1e-3):
        if isinstance(params, QuadParams):
            plist = [params]
            self.n_params = None  # any batch size
        else:
            plist = list(params)
            if not plist or not all(isinstance(p, QuadParams) for p in plist):
                raise TypeError("params must be a QuadParams or a non-empty sequence of them")
            self.n_params = len(plist)
        for p in plist:
            if p.mass <= 0 or min(p.inertia) <= 0 or p.motor_tau <= 0 or p.a_max < p.a_min:
                raise ValueError(f"invalid params: {p}")
        if dt_sim <= 0:
            raise ValueError("dt_sim must be positive")
        self.params = plist
        self.device = torch.device(device)
        self.dt_sim = float(dt_sim)
        self._raw = {f: np.array([getattr(p, f) for p in plist], dtype=np.float64) for f in _FIELDS}
        self.dtype: torch.dtype | None = None
        self.motor_thrust: Tensor | None = None
        self._p = self._v = self._R = self._w = None

    # ------------------------------------------------------------------ setup

    def _build_param_tensors(self, dtype: torch.dtype) -> None:
        def t(a):
            return torch.as_tensor(a, dtype=dtype, device=self.device)

        r = self._raw
        self.dtype = dtype
        self.mass = t(r["mass"])[:, None]                     # (P,1)
        self.inertia = t(r["inertia"])                        # (P,3)
        self.inv_inertia = 1.0 / self.inertia
        self.inv_mass = 1.0 / self.mass
        self.drag = t(r["drag"])                              # (P,3)
        self.motor_tau = t(r["motor_tau"])[:, None]           # (P,1)
        self.a_min = t(r["a_min"])[:, None]
        self.a_max = t(r["a_max"])[:, None]
        d = t(r["arm"]) / math.sqrt(2.0)
        self._mix_scale = torch.stack((torch.ones_like(d), d, d, t(r["km"])), -1)  # (P,4)
        self._mix_T = t(_MIX).T.contiguous()                  # f @ _mix_T -> (B,4)
        self._g = t([0.0, 0.0, G])
        self._eye = torch.eye(3, dtype=dtype, device=self.device)

    def reset(self, x0: Tensor) -> Tensor:
        """Set the state (B,18) (or (18,)); motor thrust starts at hover. Returns x (B,18)."""
        x0 = torch.as_tensor(x0, device=self.device)
        if not x0.is_floating_point():
            x0 = x0.to(torch.float64)
        if x0.dim() == 1:
            x0 = x0[None]
        if x0.dim() != 2 or x0.shape[1] != 18:
            raise ValueError(f"x0 must be (B,18), got {tuple(x0.shape)}")
        B = x0.shape[0]
        if self.n_params is not None and self.n_params != B:
            raise ValueError(f"{self.n_params} param sets but batch {B}")
        if self.dtype != x0.dtype:
            self._build_param_tensors(x0.dtype)
        self.B = B
        self._p = x0[:, 0:3].clone()
        self._v = x0[:, 3:6].clone()
        self._R = orthonormalise(x0[:, 6:15].reshape(B, 3, 3))
        self._w = x0[:, 15:18].clone()
        hover = (self.mass * (G / 4.0)).clamp(self.a_min, self.a_max)
        self.motor_thrust = hover.expand(B, 4).clone()
        return self.state

    @property
    def state(self) -> Tensor:
        if self._p is None:
            raise RuntimeError("call reset() first")
        B = self._p.shape[0]
        return torch.cat((self._p, self._v, self._R.reshape(B, 9), self._w), -1)

    def clamp_action(self, a: Tensor) -> Tensor:
        return torch.maximum(torch.minimum(a, self.a_max), self.a_min)

    # ------------------------------------------------------------------ dynamics

    def _deriv(self, v: Tensor, R: Tensor, w: Tensor, f: Tensor):
        """Time derivatives of (p, v, R, w) given motor thrusts f (B,4)."""
        u = (f @ self._mix_T) * self._mix_scale               # (B,4): F_z, tau_x, tau_y, tau_z
        Fz = u[:, 0:1]
        tau = u[:, 1:4]
        z_b = R[:, :, 2]                                      # R e3
        v_body = (R.transpose(1, 2) @ v.unsqueeze(-1)).squeeze(-1)
        drag_w = (R @ (self.drag * v_body).unsqueeze(-1)).squeeze(-1)
        dv = (Fz * z_b - drag_w) * self.inv_mass - self._g
        dR = R @ hat(w)
        Jw = self.inertia * w
        dw = (tau - torch.linalg.cross(w, Jw, dim=-1)) * self.inv_inertia
        return v, dv, dR, dw

    def step(self, a_cmd: Tensor, dt: float) -> Tensor:
        """Integrate ``dt`` seconds holding the clamped command; returns x (B,18)."""
        if self._p is None:
            raise RuntimeError("call reset() first")
        n = int(round(dt / self.dt_sim))
        if n < 1:
            raise ValueError(f"dt={dt} is shorter than half of dt_sim={self.dt_sim}")
        if abs(n * self.dt_sim - dt) > 1e-9:
            raise ValueError(f"dt={dt} is not a whole number of dt_sim={self.dt_sim} substeps")
        a = torch.as_tensor(a_cmd, dtype=self.dtype, device=self.device)
        if a.shape not in ((4,), (self.B, 4)):
            raise ValueError(f"a_cmd must be (B,4) or (4,), got {tuple(a.shape)}")
        a = self.clamp_action(a.expand(self.B, 4) if a.dim() == 1 else a)
        h = self.dt_sim
        # Exact motor-lag decay factors at the RK4 stage times (h/2, h).
        e_half = torch.exp(-0.5 * h / self.motor_tau)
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
            R = 0.5 * R @ (3.0 * self._eye - R.transpose(1, 2) @ R)  # Newton-Schulz polar step
            f = f_end
        self._p, self._v, self._R, self._w, self.motor_thrust = p, v, R, w, f
        return self.state

    # ------------------------------------------------------------------ randomisation

    @staticmethod
    def randomize(nominal: QuadParams, ranges: dict, n: int, seed: int, *,
                  inertia_triangle: bool = False, info: dict | None = None) -> list[QuadParams]:
        """Table I domain randomisation: ``n`` uniform draws around ``nominal``.

        ``ranges`` overrides :data:`DEFAULT_RANGES` per field: a value
        ``(kind, lo, hi)`` with kind "rel" (factor on nominal) or "abs", a bare
        ``(lo, hi)`` (kind taken from the default, else "rel"), or ``None`` to
        keep the field nominal. Fields: mass, inertia, arm, kf, km, motor_tau,
        drag, a_min, a_max. ``a_max`` (and arm, a_min) stay nominal by default.

        Deterministic in ``seed`` with no global RNG state: each field has its
        own numpy Generator seeded by ``(seed, field index)``.

        ``inertia_triangle=True`` (D-024 b) rejects and resamples inertia draws
        violating the triangle inequality (Ixx+Iyy >= Izz and permutations), which
        about 25 % of independent per-axis draws do. Resamples of draw ``j`` come from
        the stream ``(seed, inertia index, 1, j)``, so the result is deterministic and
        independent of the other fields and of ``n`` beyond index ``j``. If ``info``
        is given it receives ``inertia_draws`` (first draws) and ``inertia_rejected``
        (rejected draws, counting repeats). Default off: old configs reproduce.
        """
        n = int(n)
        if n < 1:
            raise ValueError("n must be >= 1")
        spec: dict[str, Any] = dict(DEFAULT_RANGES)
        for k, val in (ranges or {}).items():
            if k not in _FIELDS:
                raise ValueError(f"unknown randomisation field {k!r}; known: {_FIELDS}")
            if val is None:
                spec[k] = None
                continue
            val = tuple(val)
            if len(val) == 2:
                kind = DEFAULT_RANGES[k][0] if k in DEFAULT_RANGES else "rel"
                val = (kind, *val)
            if len(val) != 3 or val[0] not in ("rel", "abs") or not val[1] <= val[2]:
                raise ValueError(f"bad range for {k!r}: {val}")
            spec[k] = (val[0], float(val[1]), float(val[2]))

        cols: dict[str, np.ndarray] = {}
        for i, field in enumerate(_FIELDS):
            nom = np.asarray(getattr(nominal, field), dtype=np.float64)
            shape = (n, 3) if field in _VECTOR_FIELDS else (n,)
            s = spec.get(field)
            if s is None:
                cols[field] = np.broadcast_to(nom, shape).copy()
                continue
            kind, lo, hi = s
            rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(seed), i])))
            u = rng.uniform(lo, hi, size=shape)
            col = nom * u if kind == "rel" else u
            if field == "inertia":
                n_rej = 0
                if inertia_triangle:
                    for j in range(n):
                        rj = None
                        while not _inertia_ok(col[j]):
                            if rj is None:
                                rj = np.random.Generator(np.random.PCG64(
                                    np.random.SeedSequence([int(seed), i, 1, j])))
                            n_rej += 1
                            u1 = rj.uniform(lo, hi, size=3)
                            col[j] = nom * u1 if kind == "rel" else u1
                if info is not None:
                    info["inertia_draws"] = info.get("inertia_draws", 0) + n
                    info["inertia_rejected"] = info.get("inertia_rejected", 0) + n_rej
            cols[field] = col

        out = []
        for j in range(n):
            kw = {}
            for field in _FIELDS:
                c = cols[field][j]
                kw[field] = tuple(float(x) for x in c) if field in _VECTOR_FIELDS else float(c)
            out.append(QuadParams(**kw))
        return out
