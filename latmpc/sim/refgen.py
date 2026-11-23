"""GP reference trajectories and their differentially flat state/thrust (DESIGN §3.2, §4).

``gp_reference(seed, T, kernels) -> RefTraj``: each world axis of the position
reference is one sample of a zero-mean Gaussian process whose covariance is a
sum of exp-sine-squared (periodic) kernels [S§V-B]::

    k(tau) = sum_i sigma_i^2 exp(-2 sin^2(pi tau / P_i) / l_i^2)

The full 18-number state ``x_ref`` and the feed-forward motor thrusts ``a_ref``
follow from differential flatness of the simulator's own model
(:mod:`latmpc.sim.quad`: thrust along body z, linear body drag, X mixer, km yaw).

Sampling (exact, smooth)
------------------------
A periodic kernel has the Fourier expansion (Jacobi-Anger, ``b = 1 / l^2``)::

    exp(-2 sin^2(pi tau / P) / l^2) = sum_{n>=0} c_n cos(2 pi n tau / P),
    c_0 = e^-b I_0(b),   c_n = 2 e^-b I_n(b)   (sum_n c_n = 1)

so ``f(t) = sum_n sigma sqrt(c_n) (alpha_n cos w_n t + beta_n sin w_n t)`` with
``alpha, beta ~ N(0, 1)`` is an exact GP sample (series truncated once the
neglected variance is below 1e-14 of sigma^2). Every time derivative is analytic,
so p, v, a, j, snap and higher derivatives are consistent to rounding, never
finite differences.

Flat map (no small-angle or drag-free approximation)
----------------------------------------------------
All quantities are propagated as Taylor jets (value and time derivatives,
Leibniz rule), so derivatives of R, omega and the torques are exact::

    f_w   = m (a + g e3) + R diag(drag) R^T v      # world force the rotors must make
    z_b   = f_w / |f_w|,  F = |f_w|                # thrust direction and total thrust
    y_b   = (z_b x x_c) / |z_b x x_c|,  x_c = (cos psi, sin psi, 0);  x_b = y_b x z_b
    hat(omega) = R^T R',  tau = J omega' + omega x J omega
    a_ref = M^-1 [F, tau]                          # the sim's X mixer (quad._MIX, arm, km)
    a_cmd = a_ref + motor_tau * d/dt a_ref         # lag-compensated command

With isotropic drag ``R diag(d) R^T v = d v`` and the map is explicit. With
anisotropic drag (Table I randomises drag per axis) the force depends on R; it
is solved by fixed-point iteration on the jets (converges geometrically because
the drag term is small next to m g; raises if it does not).

``lemniscate_reference(seed, T, speed=7.0, period=6.0, ramp_s=1.5) -> RefTraj`` (L-27, PREREG A4 draft): a
figure-eight of steady peak speed ``speed`` from rest, through the same flat map (section at the end).

Choices where DESIGN is silent, each [assume]
---------------------------------------------
* [assume] ``T`` counts model steps (DESIGN §1): samples at ``t_k = t0 + k dt``,
  ``k = 0..T-1``, ``dt = 0.05`` s by default (pass ``dt=1e-3`` for sim-rate refs).
* [assume] ``kernels`` is a mapping ``{"x": [...], "y": [...], "z": [...]}`` (and
  optionally ``"yaw"``) of :class:`PeriodicKernel` ``(period, length_scale, sigma)``
  or plain 3-tuples; ``None`` gives :data:`DEFAULT_KERNELS`. Missing axes are 0.
* [assume] The three length scales 1.3 / 3.0 / 4.0 pair in order with the three
  periods of each axis (x: 37 s / 1.3, 61 s / 3.0, 13 s / 4.0, ...).
* [assume] Amplitudes ``sigma`` (not given by the paper): 1.0 m per kernel in x
  and y, 0.5 m in z.
* [assume] Mean offset: the sample is shifted so ``p(t0) = p0`` (default origin);
  the reference starts at ``p0`` but generally with nonzero velocity.
* [assume] Yaw ``psi = 0`` by default; a ``"yaw"`` kernel list (sigma in rad)
  gives a smooth GP yaw, shifted so ``psi(t0) = 0``.
* [assume] ``a_ref`` is the four motor thrusts in N (the action space, DESIGN §1)
  the model needs to follow the reference exactly; ``a_cmd`` additionally undoes
  the first-order motor lag. Neither is clamped: check them with
  :meth:`RefTraj.within_limits` (default kernels stay far inside [a_min, a_max]).
* [assume] Outputs are numpy float64 arrays, unbatched (``(T, D)``), the layout of
  the HDF5 episode schema (DESIGN §3.2); use ``torch.as_tensor`` for the sim.
* Randomness: one numpy Generator per axis, seeded by ``SeedSequence([seed, axis])``
  (axis order x, y, z, yaw); no global RNG state is read or changed.
"""

from __future__ import annotations

import dataclasses
import math
from typing import Mapping, NamedTuple, Sequence

import numpy as np

from latmpc.sim.quad import _MIX, G, QuadParams, load_nominal

AXES = ("x", "y", "z", "yaw")


class PeriodicKernel(NamedTuple):
    """One exp-sine-squared term: ``sigma^2 exp(-2 sin^2(pi tau / period) / length_scale^2)``."""

    period: float        # s
    length_scale: float  # dimensionless (relative to the period)
    sigma: float         # m (position axes) or rad (yaw)


_LS = (1.3, 3.0, 4.0)
#: Periods [S§V-B]; length-scale pairing and sigmas are [assume] (module docstring).
DEFAULT_KERNELS: dict[str, tuple[PeriodicKernel, ...]] = {
    "x": tuple(PeriodicKernel(P, l, 1.0) for P, l in zip((37.0, 61.0, 13.0), _LS)),
    "y": tuple(PeriodicKernel(P, l, 1.0) for P, l in zip((17.0, 23.0, 52.0), _LS)),
    "z": tuple(PeriodicKernel(P, l, 0.5) for P, l in zip((19.0, 29.0, 53.0), _LS)),
}

#: D-024 (c) calibrated amplitudes, speed-only (chosen 2026-11-09 after review): DEFAULT_KERNELS
#: with sigma x 6.2793 (x, y) and x 3.1396 (z), from ``tools/calibrate_refs.py --mode speed``
#: (results/ref_calibration.md: mean speed 2.000 m/s, p95 |a| 2.31 m/s^2 over 100 seeds). Mean
#: speed matches SkyJEPA's real-flight tests (~2 m/s); the joint (2 m/s, 5 m/s^2) targets are not
#: reachable together, and the joint-fit scale (x 9.245 / 4.6225) made the data expert diverge or
#: tumble more (review experiment, 30 identical episodes). Periods and length scales unchanged.
#: [assume] the multipliers; DEFAULT_KERNELS is unchanged so old configs reproduce.
CALIBRATED_KERNELS: dict[str, tuple[PeriodicKernel, ...]] = {
    "x": tuple(PeriodicKernel(P, l, 6.2793) for P, l in zip((37.0, 61.0, 13.0), _LS)),
    "y": tuple(PeriodicKernel(P, l, 6.2793) for P, l in zip((17.0, 23.0, 52.0), _LS)),
    "z": tuple(PeriodicKernel(P, l, 1.5698) for P, l in zip((19.0, 29.0, 53.0), _LS)),
}

_MAX_HARMONICS = 200
_TAIL_TOL = 1e-14
# Derivative orders: the lag-compensated command needs d/dt of the torques, i.e.
# omega'' and therefore the 5th derivative of p (f_w up to its 3rd derivative).
_P_ORDER = 5
_JET = 3  # jet order of f_w, R


@dataclasses.dataclass(frozen=True)
class RefTraj:
    """A flat reference sampled at ``t`` (all numpy float64, unbatched)."""

    t: np.ndarray       # (T,) s since episode start
    p: np.ndarray       # (T,3) position, world
    v: np.ndarray       # (T,3) velocity
    a: np.ndarray       # (T,3) acceleration
    j: np.ndarray       # (T,3) jerk
    s: np.ndarray       # (T,3) snap
    yaw: np.ndarray     # (T,) heading psi (rad)
    x_ref: np.ndarray   # (T,18) [p, v, R row-major (body->world), omega_body]
    a_ref: np.ndarray   # (T,4) motor thrusts (N) that realise the reference exactly
    a_cmd: np.ndarray   # (T,4) a_ref + motor_tau * d/dt a_ref (first-order lag inverse)
    omega_dot: np.ndarray  # (T,3) body angular acceleration
    thrust: np.ndarray  # (T,) total thrust F (N)
    dt: float
    seed: int

    def within_limits(self, params: QuadParams, which: str = "a_ref") -> bool:
        arr = getattr(self, which)
        return bool(arr.min() >= params.a_min and arr.max() <= params.a_max)


# --------------------------------------------------------------------------- GP sampling


def _bessel_i(n: int, x: float) -> float:
    """Modified Bessel function I_n(x), x > 0, by its power series (fine for x <~ 50)."""
    total, k, lh = 0.0, 0, math.log(0.5 * x)
    while True:
        term = math.exp((2 * k + n) * lh - math.lgamma(k + 1) - math.lgamma(k + n + 1))
        total += term
        k += 1
        if term < 1e-18 * total or k > 500:
            return total


def kernel_fourier_weights(length_scale: float) -> np.ndarray:
    """Weights ``c_n`` (sum 1) of the exp-sine-squared kernel's cosine series."""
    if length_scale <= 0:
        raise ValueError("length_scale must be positive")
    b = 1.0 / (length_scale * length_scale)
    c, acc = [], 0.0
    for n in range(_MAX_HARMONICS):
        cn = math.exp(-b) * _bessel_i(n, b) * (1.0 if n == 0 else 2.0)
        c.append(cn)
        acc += cn
        if 1.0 - acc < _TAIL_TOL:
            break
    else:
        raise ValueError(f"length_scale {length_scale} needs more than {_MAX_HARMONICS} harmonics")
    return np.asarray(c, dtype=np.float64)


def _normalise_kernels(kernels) -> dict[str, tuple[PeriodicKernel, ...]]:
    if kernels is None:
        kernels = DEFAULT_KERNELS
    if not isinstance(kernels, Mapping):
        raise TypeError("kernels must be a mapping axis -> sequence of (period, length_scale, sigma)")
    out = {}
    for k, seq in kernels.items():
        if k not in AXES:
            raise ValueError(f"unknown kernel axis {k!r}; known: {AXES}")
        ks = tuple(PeriodicKernel(*map(float, kk)) for kk in seq)
        for kk in ks:
            if kk.period <= 0 or kk.length_scale <= 0 or kk.sigma < 0:
                raise ValueError(f"bad kernel {kk}")
        out[k] = ks
    return out


def _sample_axis(kerns: Sequence[PeriodicKernel], rng: np.random.Generator, t: np.ndarray,
                 order: int) -> np.ndarray:
    """(order+1, T) derivatives 0..order of one GP sample path at times t."""
    out = np.zeros((order + 1, t.shape[0]), dtype=np.float64)
    for kern in kerns:
        c = kernel_fourier_weights(kern.length_scale)
        ab = rng.standard_normal((c.shape[0], 2))  # drawn even if sigma == 0: stable streams
        amp = kern.sigma * np.sqrt(c)
        w = 2.0 * math.pi * np.arange(c.shape[0]) / kern.period          # (N,)
        ph = np.outer(t, w)                                              # (T,N)
        for d in range(order + 1):
            shift = d * 0.5 * math.pi
            basis = ab[:, 0] * np.cos(ph + shift) + ab[:, 1] * np.sin(ph + shift)
            out[d] += basis @ (amp * w ** d)
    return out


# --------------------------------------------------------------------------- Taylor jets
# A jet is an array (K+1, ...) of a quantity and its first K time derivatives.


def _binom(k: int, i: int) -> float:
    return float(math.comb(k, i))


def _jmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    K = min(a.shape[0], b.shape[0]) - 1
    out = []
    for k in range(K + 1):
        out.append(sum(_binom(k, i) * a[i] * b[k - i] for i in range(k + 1)))
    return np.stack(out)


def _jdiv(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """a / b for a scalar jet b (broadcast over a's trailing dims)."""
    K = min(a.shape[0], b.shape[0]) - 1
    w = []
    for k in range(K + 1):
        acc = a[k] - sum(_binom(k, i) * b[i] * w[k - i] for i in range(1, k + 1))
        w.append(acc / b[0])
    return np.stack(w)


def _jsqrt(x: np.ndarray) -> np.ndarray:
    s = [np.sqrt(x[0])]
    for k in range(1, x.shape[0]):
        acc = x[k] - sum(_binom(k, i) * s[i] * s[k - i] for i in range(1, k))
        s.append(acc / (2.0 * s[0]))
    return np.stack(s)


def _jmatmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    K = min(a.shape[0], b.shape[0]) - 1
    return np.stack([sum(_binom(k, i) * (a[i] @ b[k - i]) for i in range(k + 1))
                     for k in range(K + 1)])


def _jdot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return _jmul(a, b).sum(-1)


def _jcross(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    K = min(a.shape[0], b.shape[0]) - 1
    return np.stack([sum(_binom(k, i) * np.cross(a[i], b[k - i]) for i in range(k + 1))
                     for k in range(K + 1)])


def _jcos_sin(psi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Jets of cos(psi), sin(psi) from the jet of psi (c' = -s psi', s' = c psi')."""
    c, s = [np.cos(psi[0])], [np.sin(psi[0])]
    for k in range(1, psi.shape[0]):
        c.append(-sum(_binom(k - 1, i) * s[i] * psi[k - i] for i in range(k)))
        s.append(sum(_binom(k - 1, i) * c[i] * psi[k - i] for i in range(k)))
    return np.stack(c), np.stack(s)


def _jnormalise(a: np.ndarray, what: str) -> tuple[np.ndarray, np.ndarray]:
    n = _jsqrt(_jdot(a, a))
    if np.any(n[0] < 1e-6):
        raise ValueError(f"flat map singular: |{what}| ~ 0")
    return _jdiv(a, n[..., None]), n


def _rotation_jet(f_w: np.ndarray, cs: tuple[np.ndarray, np.ndarray]):
    """Jets of R (K+1,T,3,3) and |f_w| from the force jet (K+1,T,3) and cos/sin(psi)."""
    z_b, F = _jnormalise(f_w, "thrust")  # |thrust| ~ 0 means free fall: attitude undefined
    c, s = cs
    x_c = np.stack((c, s, np.zeros_like(c)), -1)
    y_b, _ = _jnormalise(_jcross(z_b, x_c), "z_b x x_c")  # z_b horizontal and along heading
    x_b = _jcross(y_b, z_b)
    return np.stack((x_b, y_b, z_b), -1), F  # columns are body axes in world


def _flat_force(m: float, acc: np.ndarray, v: np.ndarray, drag: np.ndarray, cs) -> tuple:
    """Force jet f_w = m (a + g e3) + R diag(drag) R^T v, solving for R if drag is anisotropic."""
    base = m * acc
    base[0, :, 2] += m * G
    d_iso = float(drag.mean())
    f_w = base + d_iso * v
    if np.allclose(drag, d_iso, rtol=0, atol=1e-15):
        return f_w, _rotation_jet(f_w, cs)
    for _ in range(100):
        R, F = _rotation_jet(f_w, cs)
        Rt = np.swapaxes(R, -1, -2)
        v_b = _jmul(Rt, v[..., None, :]).sum(-1)              # R^T v
        drag_w = _jmul(R, (drag * v_b)[..., None, :]).sum(-1)  # R diag(d) R^T v
        f_new = base + drag_w
        if np.max(np.abs(f_new - f_w)) < 1e-12 * max(1.0, np.max(np.abs(f_w))):
            return f_new, _rotation_jet(f_new, cs)
        f_w = f_new
    raise RuntimeError("anisotropic-drag flat map did not converge")


def _mixer(params: QuadParams) -> np.ndarray:
    """M with [F, tau_x, tau_y, tau_z] = M f, built exactly as QuadSim does."""
    d = params.arm / math.sqrt(2.0)
    scale = np.array([1.0, d, d, params.km], dtype=np.float64)
    return np.asarray(_MIX, dtype=np.float64) * scale[:, None]


# --------------------------------------------------------------------------- entry point


def gp_reference(seed: int, T: int, kernels: Mapping | None = None, *,
                 params: QuadParams | None = None, dt: float = 0.05, t0: float = 0.0,
                 p0: Sequence[float] = (0.0, 0.0, 0.0)) -> RefTraj:
    """Sample a GP reference of ``T`` model steps and its flat state and thrusts.

    ``params`` (default: the nominal platform) sets mass, inertia, drag, arm,
    km and motor_tau used by the flat map. Deterministic in ``seed``.
    """
    T = int(T)
    if T < 1:
        raise ValueError("T must be >= 1")
    if dt <= 0:
        raise ValueError("dt must be positive")
    seed = int(seed)
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    kern = _normalise_kernels(kernels)
    params = load_nominal() if params is None else params
    t = float(t0) + float(dt) * np.arange(T, dtype=np.float64)

    pd = np.zeros((_P_ORDER + 1, T, 3), dtype=np.float64)
    psi = np.zeros((_JET + 1, T), dtype=np.float64)
    tt = np.concatenate(([float(t0)], t))  # row 0 gives the offset that puts the start at p0
    for i, ax in enumerate(AXES):
        ks = kern.get(ax, ())
        if not ks:
            continue
        order = _P_ORDER if ax != "yaw" else _JET
        rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, i])))
        path = _sample_axis(ks, rng, tt, order)
        offset = path[0, 0]
        path = path[:, 1:].copy()
        path[0] -= offset
        if ax == "yaw":
            psi = path
        else:
            pd[:, :, i] = path
    pd[0] += np.asarray(p0, dtype=np.float64)
    return _flat_traj(pd, psi, params, t, dt, seed)


def _flat_traj(pd: np.ndarray, psi: np.ndarray, params: QuadParams, t: np.ndarray, dt: float,
               seed: int) -> RefTraj:
    """The flat map (module docstring) of a position jet ``pd`` (_P_ORDER+1, T, 3) and a yaw jet ``psi``
    (_JET+1, T), shared by :func:`gp_reference` and :func:`lemniscate_reference`."""
    T = t.shape[0]
    drag = np.asarray(params.drag, dtype=np.float64)
    cs = _jcos_sin(psi)
    vel = pd[1:1 + _JET + 1]     # jet of v: v, a, j, s
    acc = pd[2:2 + _JET + 1]     # jet of a: a, j, s, crackle
    _, (R, F) = _flat_force(params.mass, acc, vel, drag, cs)

    # hat(omega) = R^T R'; jet of R' is R's jet shifted by one order.
    Rt = np.swapaxes(R, -1, -2)
    W = _jmatmul(Rt[:_JET], R[1:])                                  # orders 0..2
    om = 0.5 * np.stack((W[..., 2, 1] - W[..., 1, 2],
                         W[..., 0, 2] - W[..., 2, 0],
                         W[..., 1, 0] - W[..., 0, 1]), -1)         # (3,T,3): omega, omega', omega''
    J = np.asarray(params.inertia, dtype=np.float64)
    om_dot = om[1:]                                              # jet (2,T,3)
    Jw = J * om[:2]
    tau = J * om_dot + _jcross(om[:2], Jw)                       # orders 0..1
    u = np.concatenate((F[:2, :, None], tau), -1)                # (2,T,4)
    Minv = np.linalg.inv(_mixer(params))
    f_mot = u @ Minv.T                                           # (2,T,4)
    a_ref = f_mot[0]
    a_cmd = a_ref + params.motor_tau * f_mot[1]

    x_ref = np.concatenate((pd[0], pd[1], R[0].reshape(T, 9), om[0]), -1)
    return RefTraj(t=t, p=pd[0].copy(), v=pd[1].copy(), a=pd[2].copy(), j=pd[3].copy(),
                   s=pd[4].copy(), yaw=psi[0].copy(), x_ref=x_ref, a_ref=a_ref, a_cmd=a_cmd,
                   omega_dot=om[1].copy(), thrust=F[0].copy(), dt=float(dt), seed=seed)


# --------------------------------------------------------------------------- lemniscate (L-27, PREREG A4)
#
# The escalation reference (D-059 a, 2026-11-22): a Gerono figure-eight in the horizontal plane at the start
# altitude, x = A sin u, y = (A / 2) sin 2u, so |dp/du| = A sqrt(cos^2 u + cos^2 2u) peaks at sqrt(2) A
# (u = 0 mod pi). With A = speed / (sqrt(2) omega) and omega = 2 pi / period the steady peak speed is
# ``speed``. The phase u(t) = u0 + dir omega tau(t), where tau' is the C^4 smoothstep
# S(x) = 126 x^5 - 420 x^6 + 540 x^7 - 315 x^8 + 70 x^9 of x = t / ramp_s for t < ramp_s and 1 after: S and
# its first four derivatives vanish at 0 (the start is at rest: v = a = j = s = 0) and S' .. S'''' vanish at
# 1, so p is continuous through its 5th derivative (the order the flat map uses). tau = ramp_s int_0^x S for
# t < ramp_s and t - ramp_s / 2 after (int_0^1 S = 1/2). Heading theta, start phase u0 and direction dir
# come from SeedSequence([seed, LEMNISCATE_STREAM]) (no global RNG state); the curve is rotated by theta and
# shifted so p(0) = p0; yaw is 0. Every derivative is an exact jet (_jcos_sin), never a finite difference.

LEMNISCATE_STREAM = 0x4C454D          # "LEM": distinct from the GP axis streams [seed, 0..3]
#: The A4 design (D-059 a): steady peak speed (m/s), lap period (s), ramp from rest (s); the defaults of
#: :func:`lemniscate_reference` and of a ``reference: {kind: lemniscate}`` config block.
LEMNISCATE_DEFAULTS = {"speed": 7.0, "period": 6.0, "ramp_s": 1.5}
_SMOOTHSTEP4 = (0.0, 0.0, 0.0, 0.0, 0.0, 126.0, -420.0, 540.0, -315.0, 70.0)


def lemniscate_params(seed: int) -> tuple[float, float, float]:
    """(theta, u0, dir) of reference seed ``seed``: heading and start phase ~ U[0, 2 pi), dir in {-1, +1}."""
    seed = int(seed)
    if seed < 0:
        raise ValueError(f"seed must be >= 0, got {seed}")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence([seed, LEMNISCATE_STREAM])))
    theta = float(rng.uniform(0.0, 2.0 * math.pi))
    u0 = float(rng.uniform(0.0, 2.0 * math.pi))
    direction = 1.0 if int(rng.integers(0, 2)) == 1 else -1.0
    return theta, u0, direction


def _ramp_jet(t: np.ndarray, ramp_s: float, order: int) -> np.ndarray:
    """Jet (order+1, T) of tau(t): tau' = C^4 smoothstep of t / ramp_s, then 1 (ramp_s = 0: tau = t)."""
    out = np.zeros((order + 1, t.shape[0]), dtype=np.float64)
    if ramp_s == 0.0:
        out[0] = t
        out[1] = 1.0
        return out
    S = np.polynomial.Polynomial(_SMOOTHSTEP4)
    x = np.clip(t / ramp_s, 0.0, 1.0)
    inside = t < ramp_s
    out[0] = np.where(inside, ramp_s * S.integ(lbnd=0.0)(x), t - 0.5 * ramp_s)
    out[1] = np.where(inside, S(x), 1.0)
    for k in range(2, order + 1):
        out[k] = np.where(inside, S.deriv(k - 1)(x) / ramp_s ** (k - 1), 0.0)
    return out


def lemniscate_reference(seed: int, T: int, *, speed: float = 7.0, period: float = 6.0,
                         ramp_s: float = 1.5, params: QuadParams | None = None, dt: float = 0.05,
                         p0: Sequence[float] = (0.0, 0.0, 0.0)) -> RefTraj:
    """A figure-eight reference of ``T`` samples (``t = k dt``) and its flat state and thrusts (see above).

    ``speed`` (m/s) is the steady peak speed, ``period`` (s) one lap of the figure eight, ``ramp_s`` (s) the
    C^4 ramp from rest (0: no ramp, the reference starts at speed). ``params`` (default: the nominal
    platform) is the flat map's plant. Deterministic in ``seed``; ``RefTraj.seed`` is ``seed``.
    """
    T = int(T)
    if T < 1:
        raise ValueError("T must be >= 1")
    if dt <= 0:
        raise ValueError("dt must be positive")
    speed, period, ramp_s = float(speed), float(period), float(ramp_s)
    if not (speed > 0 and period > 0 and ramp_s >= 0 and math.isfinite(speed + period + ramp_s)):
        raise ValueError(f"need speed > 0, period > 0, ramp_s >= 0; got {speed}, {period}, {ramp_s}")
    theta, u0, direction = lemniscate_params(seed)
    params = load_nominal() if params is None else params
    t = float(dt) * np.arange(T, dtype=np.float64)
    omega = 2.0 * math.pi / period
    A = speed / (math.sqrt(2.0) * omega)

    u = direction * omega * _ramp_jet(t, ramp_s, _P_ORDER)
    u[0] += u0
    _, sin_u = _jcos_sin(u)
    _, sin_2u = _jcos_sin(2.0 * u)
    x, y = A * sin_u, 0.5 * A * sin_2u
    c, s = math.cos(theta), math.sin(theta)
    pd = np.zeros((_P_ORDER + 1, T, 3), dtype=np.float64)
    pd[:, :, 0] = c * x - s * y
    pd[:, :, 1] = s * x + c * y
    pd[0] -= pd[0, 0].copy()                       # p(0) = p0: the start of the curve, at the start altitude
    pd[0] += np.asarray(p0, dtype=np.float64)
    psi = np.zeros((_JET + 1, T), dtype=np.float64)
    return _flat_traj(pd, psi, params, t, dt, int(seed))
