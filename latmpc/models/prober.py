"""Physics-inspired prober and the JEPA DynamicsModel (SkyJEPA §IV-C, Eq. 14-17).

* :class:`PIProber` psi: latent -> (dv_dot (3), K (3x4)) (Eq. 14), MLP (64, 64), and the
  integrator of Eq. 15-16 on SO(3).
* :func:`fit_prober` stage 2: encoders and predictor frozen, latents detached
  (stop-gradient), loss Eq. 17 on the integrated states.
* :class:`JEPAModel` the DESIGN §3.3 ``DynamicsModel`` wrapper (``name = "jepa"``; a flagged
  prober renames it, see :func:`variant_name`).

Integrator (state x = [p, v, R(9, row-major), w(body)], DESIGN §1), for one step
with motor thrusts f = a_k (4,) and probe outputs from the latent that precedes the
step::

    v_dot = (sum f / m) R e3 - g e3 + dv_dot            (Eq. 15)
    w_dot = J^-1 (tau(f) - w x J w) + K f               (Eq. 15, K f = Delta tau)
    p' = p + v dt;  v' = v + v_dot dt;  R' = R exp([w]x dt);  w' = w + w_dot dt   (Eq. 16)

All of p, v, R, w on the right use the values at the start of the step (explicit
Euler, as Eq. 16). R' stays orthonormal up to float error because exp is exact.

[assume] list (paper silent)
----------------------------
* Eq. 14 indexes psi(s~_{t+k}); we apply psi to the latent that precedes the step
  (s_t for the first step, s~_{t+k-1} after), matching Eq. 15's all-at-time-t form.
* Eq. 15 writes only Delta tau = K a. We add the nominal rigid-body angular
  acceleration J^-1 (tau(f) - w x J w) from the X mixer of ``latmpc.sim.quad`` (motor
  numbering and signs as in its docstring) with the NOMINAL platform; K f is then the
  learned residual ("residual angular acceleration", §IV-C). Without the nominal
  term K f alone would have to learn the mixer.
* Nominal mass for the thrust term and nominal J, arm, km come from
  ``configs/platform_nominal.yaml`` via ``load_nominal()`` unless ``params`` is given.
  Thrust is not lagged (the motor lag is left for the residual to absorb).
* The last layer of psi is zero-initialised so an untrained prober is the nominal
  physics integrator. Hidden activation GELU.
* The prober loss is the unweighted sum of squares over the 18 state numbers (Eq. 17).
* **L-23 deviation from SkyJEPA's Eq. 14-15, behind flags (D-036 pending; every flag defaults to
  off, and with all of them off the code path and outputs are those above, bit for bit).**
  Evidence: ``notes/outputs/discussions/2026-11-09-g1-preview-diagnosis.md``. The paper's psi sees only the
  state latent, and in this project's data the platform mass is not in the states, only in the
  expert's thrust level. The flags add, per window, information the data do carry:

  - ``thrust_gain``: one scalar g_c = exp(psi_c(s_t, T_bar / (m_nom g) - 1)) per window, psi_c an
    MLP (64, 64) with a zero-initialised last layer (g_c = 1 at init). s_t is the encoder latent of the
    history (the first latent of ``JEPA.latents``), T_bar the mean over the H history steps of
    sum(a_hist) (hover-centred by the "- 1"). g_c is constant over the rollout and multiplies only the
    nominal thrust term: ``v_dot = g_c (sum f / m_nom) R e3 - g e3 + dv(s)``. It is a function of the
    history only (causal), so it cannot learn "thrust has no effect".
  - ``drag``: the nominal platform's body-frame linear drag, in ``latmpc.sim.quad``'s form,
    ``- R diag(drag) R^T v / m_nom``, evaluated on the MODEL's own integrated velocity at the start
    of the step (explicit Euler, like the rest of Eq. 15).
  - ``motor_lag``: a first-order lag state with the nominal ``motor_tau``, exact discrete decay
    ``e = exp(-MODEL_DT / tau)`` per step. Its state starts at the clamped hover thrust and is run
    over ``a_hist`` (``f <- a + (f - a) e``, commands clamped to [a_min, a_max]), as in
    ``latmpc.plan.mppi.ExactQuadModel``. In a step the force, the torque and K f use the STEP-AVERAGE
    lagged thrust, ``a + (f_state - a) (tau/dt) (1 - e)`` (exact for a held command), and the state
    then advances to ``a + (f_state - a) e``.
  - ``zero_latent_residual`` (variant P4): dv and K see zero latents; the gain still sees s_t.
  - Variants are named by :func:`variant_name`: ``jepa`` (all off), ``jepa_p2`` (thrust_gain + drag +
    motor_lag), ``jepa_p4`` (P2 + zero_latent_residual), else ``jepa_`` + the flags.
  - ``integrate`` needs ``a_hist`` (and s_t, taken from ``s_seq[:, 0]``) when thrust_gain or motor_lag
    is on; it raises without it. ``latmpc.runtime`` and ``latmpc.export`` call ``integrate`` without
    a_hist, so they accept only unflagged probers (they are out of L-23's scope).
* FLOPs: counted as 2 x multiply-accumulates of the layers, plus ~120 flops for the
  integrator per step; encoders are a one-off cost per rollout, reported separately.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable, Mapping

import torch
from torch import Tensor, nn

from latmpc.models.jepa import ACT_DIM, JEPA, LATENT_DIM
from latmpc.sim.quad import G, QuadParams, load_nominal
from latmpc.utils import hat, so3_exp, vec9_to_mat

MODEL_DT = 0.05
_MIX = torch.tensor(((1.0, 1.0, 1.0, 1.0),
                     (1.0, 1.0, -1.0, -1.0),
                     (-1.0, 1.0, 1.0, -1.0),
                     (1.0, -1.0, 1.0, -1.0)))  # [F_z, tau_x/d, tau_y/d, tau_z/km] = _MIX f

#: L-23 prober options (module docstring); all default off.
PROBER_FLAGS = ("thrust_gain", "drag", "motor_lag", "zero_latent_residual")
_P2 = frozenset(("thrust_gain", "drag", "motor_lag"))
_P4 = _P2 | {"zero_latent_residual"}
_SHORT = {"thrust_gain": "gain", "drag": "drag", "motor_lag": "lag", "zero_latent_residual": "zerolat"}


def check_prober_opts(opts: Mapping | None) -> dict[str, bool]:
    """Validate an options mapping; returns the enabled flags as a full {flag: bool} dict."""
    opts = dict(opts or {})
    unknown = sorted(set(opts) - set(PROBER_FLAGS))
    if unknown:
        raise ValueError(f"unknown prober options {unknown}; known: {PROBER_FLAGS}")
    return {f: bool(opts.get(f, False)) for f in PROBER_FLAGS}


def variant_name(opts: Mapping | None) -> str:
    """Model name of a prober option set: ``jepa`` (none), ``jepa_p2``, ``jepa_p4``, else
    ``jepa_`` + the enabled flags (gain, drag, lag, zerolat) joined by ``_`` in a fixed order."""
    on = frozenset(f for f, v in check_prober_opts(opts).items() if v)
    if not on:
        return "jepa"
    if on == _P2:
        return "jepa_p2"
    if on == _P4:
        return "jepa_p4"
    return "jepa_" + "_".join(_SHORT[f] for f in PROBER_FLAGS if f in on)


def _mlp(c: int, hidden: tuple[int, ...]) -> tuple[nn.Sequential, int]:
    layers = []
    for h in hidden:
        layers += [nn.Linear(c, h), nn.GELU()]
        c = h
    return nn.Sequential(*layers), c


class PIProber(nn.Module):
    """psi (Eq. 14) and the SO(3) integrator (Eq. 15-16). Keyword options (L-23, module docstring):
    ``thrust_gain``, ``drag``, ``motor_lag``, ``zero_latent_residual``; all False = the paper-form prober."""

    def __init__(self, params: QuadParams | None = None, hidden: tuple[int, ...] = (64, 64),
                 latent_dim: int = LATENT_DIM, dt: float = MODEL_DT, *, thrust_gain: bool = False,
                 drag: bool = False, motor_lag: bool = False, zero_latent_residual: bool = False,
                 gain_hidden: tuple[int, ...] = (64, 64)):
        super().__init__()
        p = load_nominal() if params is None else params
        self.dt = float(dt)
        self.thrust_gain, self.drag = bool(thrust_gain), bool(drag)
        self.motor_lag, self.zero_latent_residual = bool(motor_lag), bool(zero_latent_residual)
        layers, c = [], latent_dim
        for h in hidden:
            layers += [nn.Linear(c, h), nn.GELU()]
            c = h
        self.out = nn.Linear(c, 3 + 3 * ACT_DIM)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        self.mlp = nn.Sequential(*layers)
        d = p.arm / 2 ** 0.5
        self.mass = float(p.mass)
        self.register_buffer("inertia", torch.tensor(p.inertia, dtype=torch.float32))
        self.register_buffer("mix", _MIX.clone())
        self.register_buffer("mix_scale", torch.tensor([1.0, d, d, p.km], dtype=torch.float32))
        self.register_buffer("e3", torch.tensor([0.0, 0.0, 1.0]))
        # L-23 parts are created only when asked for, so a default prober's state dict is unchanged.
        if self.thrust_gain:
            self.gain_mlp, c = _mlp(latent_dim + 1, gain_hidden)
            self.gain_out = nn.Linear(c, 1)
            nn.init.zeros_(self.gain_out.weight)
            nn.init.zeros_(self.gain_out.bias)
        if self.drag:
            self.register_buffer("drag_vec", torch.tensor(p.drag, dtype=torch.float32))
        if self.motor_lag:
            self.tau, self.a_min, self.a_max = float(p.motor_tau), float(p.a_min), float(p.a_max)
            self.hover = min(max(self.mass * G / 4.0, self.a_min), self.a_max)

    @property
    def flagged(self) -> bool:
        return self.thrust_gain or self.drag or self.motor_lag or self.zero_latent_residual

    def opts(self) -> dict[str, bool]:
        """The enabled L-23 flags ({} for the paper-form prober); inverse of the keyword options."""
        return {f: True for f in PROBER_FLAGS if getattr(self, f)}

    def name(self) -> str:
        return variant_name(self.opts())

    def forward(self, s: Tensor) -> tuple[Tensor, Tensor]:
        """(..., D) -> dv_dot (..., 3), K (..., 3, 4) (Eq. 14)."""
        o = self.out(self.mlp(s))
        return o[..., :3], o[..., 3:].reshape(*o.shape[:-1], 3, ACT_DIM)

    def step(self, x: Tensor, f: Tensor, s: Tensor) -> Tensor:
        """One Eq. 15-16 step. x (B,18), f (B,4), s (B,D) -> x' (B,18)."""
        dt = self.dt
        p, v, R, w = x[:, 0:3], x[:, 3:6], vec9_to_mat(x[:, 6:15]), x[:, 15:18]
        dv, K = self.forward(s)
        u = (f @ self.mix.T) * self.mix_scale
        zb = R[:, :, 2]                                                  # R e3
        v_dot = (u[:, 0:1] / self.mass) * zb - G * self.e3 + dv          # Eq. 15
        Jw = self.inertia * w
        w_dot = (u[:, 1:4] - torch.linalg.cross(w, Jw, dim=-1)) / self.inertia \
            + (K @ f.unsqueeze(-1)).squeeze(-1)                          # nominal + Delta tau
        R1 = R @ so3_exp(w * dt)                                         # Eq. 16
        return torch.cat((p + v * dt, v + v_dot * dt, R1.reshape(-1, 9), w + w_dot * dt), -1)

    def gain(self, s0: Tensor, a_hist: Tensor) -> Tensor:
        """Per-window thrust gain g_c = exp(psi_c(s_t, T_bar / (m_nom g) - 1)) (B,1); 1 at init."""
        c = a_hist.sum(-1).mean(-1, keepdim=True) / (self.mass * G)
        return torch.exp(self.gain_out(self.gain_mlp(torch.cat((s0, c - 1.0), -1))))

    def lag_init(self, a_hist: Tensor) -> Tensor:
        """Motor thrust state after running the lag over a_hist from hover (as ExactQuadModel)."""
        e = math.exp(-self.dt / self.tau)
        f = torch.full_like(a_hist[:, 0], self.hover)
        for k in range(a_hist.shape[1]):
            ak = a_hist[:, k].clamp(self.a_min, self.a_max)
            f = ak + (f - ak) * e
        return f

    def integrate(self, x0: Tensor, a_fut: Tensor, s_seq: Tensor, a_hist: Tensor | None = None,
                  s0: Tensor | None = None) -> Tensor:
        """x0 (B,18), a_fut (B,U,4), s_seq (B,>=U,D) latents preceding each step -> (B,U,18).

        ``a_hist`` (B,H,4) and ``s0`` (B,D, the encoder latent of the history; default
        ``s_seq[:, 0]``) are used only by the L-23 options and may be omitted when they are off."""
        if self.thrust_gain or self.motor_lag:
            if a_hist is None:
                raise ValueError("this prober (thrust_gain / motor_lag) needs a_hist in integrate()")
        if not self.flagged:                       # paper-form path, unchanged
            out, x = [], x0
            for k in range(a_fut.shape[1]):
                x = self.step(x, a_fut[:, k], s_seq[:, k])
                out.append(x)
            return torch.stack(out, 1)
        dt = self.dt
        g = self.gain(s_seq[:, 0] if s0 is None else s0, a_hist) if self.thrust_gain else None
        f_lag = self.lag_init(a_hist) if self.motor_lag else None
        e = math.exp(-dt / self.tau) if self.motor_lag else 0.0
        const = self.forward(torch.zeros_like(s_seq[:, 0])) if self.zero_latent_residual else None
        out, x = [], x0
        for k in range(a_fut.shape[1]):
            a = a_fut[:, k]
            p, v, R, w = x[:, 0:3], x[:, 3:6], vec9_to_mat(x[:, 6:15]), x[:, 15:18]
            dv, K = const if const is not None else self.forward(s_seq[:, k])
            if self.motor_lag:
                ac = a.clamp(self.a_min, self.a_max)
                f = ac + (f_lag - ac) * (self.tau / dt) * (1.0 - e)      # step-average lagged thrust
                f_lag = ac + (f_lag - ac) * e
            else:
                f = a
            u = (f @ self.mix.T) * self.mix_scale
            thrust = u[:, 0:1] / self.mass
            if g is not None:
                thrust = thrust * g
            v_dot = thrust * R[:, :, 2] - G * self.e3 + dv
            if self.drag:
                vb = (R.transpose(1, 2) @ v.unsqueeze(-1)).squeeze(-1)
                v_dot = v_dot - (R @ (self.drag_vec * vb).unsqueeze(-1)).squeeze(-1) / self.mass
            Jw = self.inertia * w
            w_dot = (u[:, 1:4] - torch.linalg.cross(w, Jw, dim=-1)) / self.inertia \
                + (K @ f.unsqueeze(-1)).squeeze(-1)
            R1 = R @ so3_exp(w * dt)
            x = torch.cat((p + v * dt, v + v_dot * dt, R1.reshape(-1, 9), w + w_dot * dt), -1)
            out.append(x)
        return torch.stack(out, 1)

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def flops_per_step(self) -> int:
        macs = sum(m.in_features * m.out_features for n, m in self.named_modules()
                   if isinstance(m, nn.Linear) and not n.startswith("gain"))   # the gain MLP runs once per rollout
        return 2 * macs + 120


def fit_prober(jepa: JEPA, prober: PIProber, batches: Iterable, steps: int, *, lr: float = 2e-3,
               weight_decay: float = 1e-5, clip: float = 0.5, start_step: int = 0,
               state: dict | None = None, stop: Callable[[int], bool] | None = None) -> list[float]:
    """Stage 2: optimise only ``prober`` on Eq. 17; latents come from the frozen JEPA under
    ``torch.no_grad`` (stop-gradient). ``batches`` yields (x_hist, a_hist, a_fut, x_fut).

    L-20a resume (defaults keep the old behaviour): ``start_step``, ``state`` (in/out: ``opt``
    restored when present; ``step``, ``stopped`` and, after an early stop, ``opt`` written back) and
    ``stop(step)`` work as in :func:`latmpc.models.jepa.fit_jepa`."""
    if stop is not None and state is None:
        raise ValueError("stop needs a state dict")
    jepa.eval()
    for p_ in jepa.parameters():
        p_.requires_grad_(False)
    opt = torch.optim.Adam(prober.parameters(), lr=lr, weight_decay=weight_decay)
    if state is not None and state.get("opt") is not None:
        opt.load_state_dict(state["opt"])
    hist, step = [], int(start_step)
    while step < steps:
        for xh, ah, af, xf in batches:
            if step >= steps:
                break
            with torch.no_grad():
                s = jepa.latents(xh, ah, af)[:, :-1].detach()
            x_pred = prober.integrate(xh[:, -1], af, s, a_hist=ah)
            loss = ((x_pred - xf) ** 2).sum(-1).mean()                   # Eq. 17
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(prober.parameters(), clip)
            opt.step()
            hist.append(float(loss.detach()))
            step += 1
            if stop is not None and step < steps and stop(step):
                state.update(step=step, stopped=True, opt=opt.state_dict())
                return hist
    if state is not None:
        state.update(step=step, stopped=False)
    return hist


class JEPAModel:
    """DESIGN §3.3 model 1: JEPA latent rollout + PI prober -> metric states."""

    name = "jepa"       # instance attribute: variant_name(prober options) ("jepa" unless flagged)

    def __init__(self, jepa: JEPA | None = None, prober: PIProber | None = None,
                 params: QuadParams | None = None):
        p = load_nominal() if params is None else params
        self.jepa = JEPA() if jepa is None else jepa
        self.prober = PIProber(p) if prober is None else prober
        self.name = self.prober.name()
        self.action_bounds = (p.a_min, p.a_max)
        self.jepa.eval()
        self.prober.eval()

    @torch.no_grad()
    def rollout(self, x_hist: Tensor, a_hist: Tensor, a_fut: Tensor) -> Tensor:
        """(B,H,18),(B,H,4),(B,U,4) -> (B,U,18); computed in the model dtype, returned in
        the dtype of ``x_hist``."""
        dt_in = x_hist.dtype
        mdt = next(self.jepa.parameters()).dtype
        xh, ah, af = x_hist.to(mdt), a_hist.to(mdt), a_fut.to(mdt)
        s = self.jepa.latents(xh, ah, af)[:, :-1]
        return self.prober.integrate(xh[:, -1], af, s, a_hist=ah).to(dt_in)

    def cost_per_rollout_step(self) -> dict:
        j, H = self.jepa, 10
        per_step = (j.pred.flops_per_step() + self.prober.flops_per_step()
                    + j.act_enc.flops(H))               # action window re-encoded each step
        once = j.enc.flops(H)
        jp = j.n_params()
        return {"flops": int(per_step), "flops_once": int(once), "H_assumed": H,
                "params": int(jp["total"] + self.prober.n_params()),
                "params_jepa": int(jp["total"]), "params_prober": int(self.prober.n_params()),
                "params_detail": jp}
