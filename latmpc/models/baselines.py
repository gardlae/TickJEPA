"""Baseline dynamics models (DESIGN §3.3 models 2 and 3): PredictiveGRU and NominalPhysics.

Both implement the ``DynamicsModel`` protocol of :mod:`latmpc.models.api` with the
same alignment as ``latmpc.plan.mppi`` and ``latmpc.data.dataset``: ``x_hist[:, -1]``
is the current state, ``a_hist[:, j]`` produced ``x_hist[:, j]``, and ``a_fut[:, j]``
is applied during step ``j`` and produces output state ``j``.

PredictiveGRU ("Predictive", and "Pred. + Phys." with ``phys_reg=True``, SkyJEPA §VI-B)
----------------------------------------------------------------------------------
A state-space GRU that predicts the per-step state increment and is unrolled on its own
outputs (autoregressive) for U steps. One step from state x_k with action a_k::

    h_{k+1} = GRUCell([n_x(x_k), n_a(a_k)], h_k)          (input 22, hidden 32)
    d       = Linear(h_{k+1}) * d_std                     (12 = dp, dv, dtheta, dw)
    p' = p + dp;  v' = v + dv;  R' = R exp([dtheta]x);  w' = w + dw

The history warms up the hidden state: starting from h = 0, the cell is run on the
H-1 observed transitions ``(x_hist[:, j], a_hist[:, j+1])`` (the action applied from
x_hist[j], which produced x_hist[j+1]); the outputs of the warm-up are not used.

[assume] list (paper silent or our choice)
------------------------------------------
* Delta-x is parametrised in the tangent space: the attitude increment is a body-frame
  rotation vector dtheta and R' = R so3_exp(dtheta) (``latmpc.utils.so3_exp``), so the
  attitude stays a valid rotation without an SVD in the loop (an SVD backward is
  ill-conditioned at R^T R = I). The 9 R entries are never added to directly.
* Hidden size 32: 5,772 parameters (GRUCell 22->32: 5,376; head 32->12: 396), within
  2 % of JEPA's 5,656 (L-06a). Single GRU layer; h_0 = 0 before the warm-up.
* Normalisation buffers (``set_norm_from``): per-channel mean/std of training states
  and actions for the inputs, and per-channel RMS of the 12 one-step increments for the
  output scale ``d_std`` (clamped at 1e-4). Defaults are identity / thrust (a-6.4)/6.4.
* Prediction loss: mean over the U steps and the batch of the sum over 18 state numbers
  of ((x_hat - x) / x_std)^2, with x_std the input-normalisation std (R entries and
  all). Gradients flow through the whole autoregressive unroll (no teacher forcing).
* Kinematic regulariser (``phys_reg=True``, "Pred. + Phys."): for each predicted step,
  the position increment should equal the trapezoid integral of the velocities and the
  attitude increment that of the body rates::

      r_p = dp_k - dt (v_k + v_{k+1}) / 2,   r_R = dtheta_k - dt (w_k + w_{k+1}) / 2
      L_phys = mean_{k,B} ( ||r_p / s_dp||^2 + ||r_R / s_dth||^2 )

  with v, w the model's own (predicted) states and s_* the matching entries of d_std.
  Total loss = L_pred + lam_phys * L_phys, lam_phys = 1.0. SkyJEPA §VI-B names the
  "Pred. + Phys." baseline; this exact form is ours (paper not re-read for it here).
* FLOPs per rollout step: 2 x MACs of the GRU cell and head, plus ~80 for the input
  normalisation, so3_exp and the state update; the H-1 warm-up steps are a one-off cost.

NominalPhysics
--------------
The QuadSim equations (RK4, exact motor lag) with the NOMINAL platform from
``configs/platform_nominal.yaml`` (``load_nominal``), whatever the episode's true
parameters. It reuses ``latmpc.plan.mppi.ExactQuadModel`` (imported, not copied): the
motor thrust state is estimated by running the first-order lag over ``a_hist`` from hover.
[assume] ``dt_sim`` = 5 ms (10 RK4 substeps per 50 ms step), the same as ExactQuadModel's
default, for rollout cost; the plant uses 1 ms. No learning, no parameters.

NominalMhatPhysics (L-42, D-036 a ablation; manifest/eval model ``nominal_mhat``)
---------------------------------------------------------------------------------
NominalPhysics with the mass replaced, per window, by the history estimate of L-23's scratch
model (``diagnostics/2026-11-09-l23-step2/S1-bounds/bounds.py``, variant B7)::

    m_hat = mean_{h=1..H} ( sum_i a_hist[h, i] ) / g

i.e. the summed commanded motor thrust per history step, averaged over the H steps, over g
(the hover-thrust mass: a vehicle holding hover commands m g / 4 per motor gives m_hat = m).
Only ``mass`` changes, as in the scratch's ``nomlist`` (``dataclasses.replace(nom, mass=m_hat)``):
inertia, arm, kf, km, motor tau, drag and the action bounds stay nominal. [assume] Inertia is NOT
rescaled with m_hat: DESIGN §3.1's "inertia scales linearly with mass" describes how the nominal
platform file was built from its reference vehicle, not a model rule, and the scratch model kept
nominal inertia. The commands enter unclamped, as in the scratch. The rollout is otherwise
ExactQuadModel's (the motor state is the lag run over ``a_hist`` from the hover thrust of m_hat).
[assume] m_hat is floored at ``MHAT_FLOOR`` (1 g) so a window of all-zero commands (free fall) does
not give QuadSim a non-positive mass; the scratch had no floor (no such window in its data was
checked). No learning, no parameters.
"""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Callable, Iterable

import torch
from torch import Tensor, nn

from latmpc.models.jepa import A_MID, ACT_DIM, STATE_DIM, lr_at
from latmpc.plan.mppi import ExactQuadModel
from latmpc.sim.quad import G, QuadParams, QuadSim, load_nominal
from latmpc.utils import mat_to_vec9, so3_exp, so3_log, vec9_to_mat

MODEL_DT = 0.05
DELTA_DIM = 12          # dp(3), dv(3), dtheta(3), dw(3)
PRED_HIDDEN = 32


def state_delta(x0: Tensor, x1: Tensor) -> Tensor:
    """Tangent-space increment (..., 12) from x0 to x1: dp, dv, log(R0^T R1), dw."""
    R0, R1 = vec9_to_mat(x0[..., 6:15]), vec9_to_mat(x1[..., 6:15])
    dth = so3_log(R0.transpose(-1, -2) @ R1)
    return torch.cat((x1[..., 0:6] - x0[..., 0:6], dth, x1[..., 15:18] - x0[..., 15:18]), -1)


def apply_delta(x: Tensor, d: Tensor) -> Tensor:
    """x (B,18) + d (B,12) -> x' (B,18); R' = R exp([dtheta]x) stays a rotation."""
    R1 = vec9_to_mat(x[:, 6:15]) @ so3_exp(d[:, 6:9])
    return torch.cat((x[:, 0:6] + d[:, 0:6], mat_to_vec9(R1), x[:, 15:18] + d[:, 9:12]), -1)


class PredictiveGRU(nn.Module):
    """DESIGN §3.3 model 2 (``name`` "pred" or "pred_phys"). Module docstring has the wiring."""

    def __init__(self, hidden: int = PRED_HIDDEN, phys_reg: bool = False, lam_phys: float = 1.0,
                 dt: float = MODEL_DT):
        super().__init__()
        self.hidden, self.phys_reg, self.lam_phys, self.dt = int(hidden), bool(phys_reg), float(lam_phys), float(dt)
        self.name = "pred_phys" if self.phys_reg else "pred"
        self.cell = nn.GRUCell(STATE_DIM + ACT_DIM, self.hidden)
        self.head = nn.Linear(self.hidden, DELTA_DIM)
        self.register_buffer("x_mean", torch.zeros(STATE_DIM))
        self.register_buffer("x_std", torch.ones(STATE_DIM))
        self.register_buffer("a_mean", torch.full((ACT_DIM,), A_MID))
        self.register_buffer("a_std", torch.full((ACT_DIM,), A_MID))
        self.register_buffer("d_std", torch.ones(DELTA_DIM))
        # The thrust bounds MPPI clamps its samples to, as JEPAModel and ExactQuadModel declare them (L-45, critic):
        # without them the GRU planned over out-of-bounds thrusts (27-32 % of samples) that the plant then clamps.
        p = load_nominal()
        self.action_bounds = (p.a_min, p.a_max)

    # -- normalisation
    def set_norm(self, x_mean, x_std, a_mean, a_std, d_std) -> None:
        for name, v in (("x_mean", x_mean), ("x_std", x_std), ("a_mean", a_mean),
                        ("a_std", a_std), ("d_std", d_std)):
            getattr(self, name).copy_(torch.as_tensor(v).reshape(-1))

    def set_norm_from(self, episodes_x: Iterable[Tensor], episodes_a: Iterable[Tensor]) -> None:
        """Fit the buffers from per-episode (T,18) states and (T,4) actions."""
        xs, as_ = list(episodes_x), list(episodes_a)
        x, a = torch.cat(xs, 0).double(), torch.cat(as_, 0).double()
        d = torch.cat([state_delta(e[:-1].double(), e[1:].double()) for e in xs if e.shape[0] > 1], 0)
        self.set_norm(x.mean(0), x.std(0).clamp_min(1e-3), a.mean(0), a.std(0).clamp_min(1e-3),
                      d.pow(2).mean(0).sqrt().clamp_min(1e-4))

    def _inp(self, x: Tensor, a: Tensor) -> Tensor:
        return torch.cat(((x - self.x_mean) / self.x_std, (a - self.a_mean) / self.a_std), -1)

    # -- dynamics
    def warmup(self, x_hist: Tensor, a_hist: Tensor) -> Tensor:
        """Hidden state after the H-1 observed transitions, (B, hidden)."""
        h = x_hist.new_zeros(x_hist.shape[0], self.hidden)
        for j in range(x_hist.shape[1] - 1):
            h = self.cell(self._inp(x_hist[:, j], a_hist[:, j + 1]), h)
        return h

    def unroll(self, x_hist: Tensor, a_hist: Tensor, a_fut: Tensor) -> tuple[Tensor, Tensor]:
        """Differentiable rollout: predicted states (B,U,18) and increments (B,U,12)."""
        h = self.warmup(x_hist, a_hist)
        x = x_hist[:, -1]
        xs, ds = [], []
        for k in range(a_fut.shape[1]):
            h = self.cell(self._inp(x, a_fut[:, k]), h)
            d = self.head(h) * self.d_std
            x = apply_delta(x, d)
            xs.append(x)
            ds.append(d)
        return torch.stack(xs, 1), torch.stack(ds, 1)

    @torch.no_grad()
    def rollout(self, x_hist: Tensor, a_hist: Tensor, a_fut: Tensor) -> Tensor:
        """(B,H,18),(B,H,4),(B,U,4) -> (B,U,18), in the dtype of ``x_hist``."""
        dt_in = x_hist.dtype
        mdt = self.head.weight.dtype
        x, _ = self.unroll(x_hist.to(mdt), a_hist.to(mdt), a_fut.to(mdt))
        return x.to(dt_in)

    def phys_residual(self, x0: Tensor, x_pred: Tensor, d: Tensor) -> Tensor:
        """L_phys (module docstring): trapezoid kinematic consistency of the predictions."""
        xs = torch.cat((x0[:, None], x_pred), 1)                       # (B,U+1,18)
        v, w = xs[..., 3:6], xs[..., 15:18]
        r_p = d[..., 0:3] - self.dt * 0.5 * (v[:, :-1] + v[:, 1:])
        r_R = d[..., 6:9] - self.dt * 0.5 * (w[:, :-1] + w[:, 1:])
        return ((r_p / self.d_std[0:3]) ** 2).sum(-1).mean() + ((r_R / self.d_std[6:9]) ** 2).sum(-1).mean()

    def loss(self, x_hist: Tensor, a_hist: Tensor, a_fut: Tensor, x_fut: Tensor,
             phys_reg: bool | None = None) -> dict:
        """{"loss", "pred", "phys"}; ``phys_reg`` overrides the flag (for tests)."""
        use_phys = self.phys_reg if phys_reg is None else bool(phys_reg)
        x_pred, d = self.unroll(x_hist, a_hist, a_fut)
        l_pred = (((x_pred - x_fut) / self.x_std) ** 2).sum(-1).mean()
        l_phys = self.phys_residual(x_hist[:, -1], x_pred, d)
        total = l_pred + self.lam_phys * l_phys if use_phys else l_pred
        return {"loss": total, "pred": l_pred, "phys": l_phys}

    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def cost_per_rollout_step(self) -> dict:
        n_in, n = STATE_DIM + ACT_DIM, self.hidden
        gru = 2 * 3 * n * (n_in + n)
        per_step = gru + 2 * n * DELTA_DIM + 80
        return {"flops": int(per_step), "flops_once": int(gru * 9), "H_assumed": 10,
                "params": int(self.n_params()), "phys_reg": self.phys_reg}


def fit_predictive(model: PredictiveGRU, batches: Iterable, steps: int, *, peak_lr: float = 5e-3,
                   final_lr: float = 1e-4, warmup: int = 4000, total: int | None = None,
                   weight_decay: float = 1e-5, clip: float = 0.5, start_step: int = 0,
                   state: dict | None = None, stop: Callable[[int], bool] | None = None) -> list[float]:
    """Train ``model`` on its loss with the DESIGN §3.3 recipe (same as ``fit_jepa``).
    ``batches`` yields (x_hist, a_hist, a_fut, x_fut) and is cycled. Returns the loss history.

    L-20a resume (defaults keep the old behaviour): ``start_step``, ``state`` (in/out: ``opt``
    restored when present; ``step``, ``stopped`` and, after an early stop, ``opt`` written back) and
    ``stop(step)`` work as in :func:`latmpc.models.jepa.fit_jepa`."""
    if stop is not None and state is None:
        raise ValueError("stop needs a state dict")
    opt = torch.optim.Adam(model.parameters(), lr=0.0, weight_decay=weight_decay)
    if state is not None and state.get("opt") is not None:
        opt.load_state_dict(state["opt"])
    total = steps if total is None else total
    hist, step = [], int(start_step)
    model.train()
    while step < steps:
        for xb in batches:
            if step >= steps:
                break
            for g in opt.param_groups:
                g["lr"] = lr_at(step + 1, peak_lr, final_lr, warmup, total)
            out = model.loss(*xb)
            opt.zero_grad()
            out["loss"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
            opt.step()
            hist.append(float(out["loss"].detach()))
            step += 1
            if stop is not None and step < steps and stop(step):
                state.update(step=step, stopped=True, opt=opt.state_dict())
                model.eval()
                return hist
    model.eval()
    if state is not None:
        state.update(step=step, stopped=False)
    return hist


class NominalPhysics(ExactQuadModel):
    """DESIGN §3.3 model 3: QuadSim equations with the nominal platform, batched, no learning."""

    name = "nominal"

    def __init__(self, nominal_yaml: str | Path | None = None, dt: float = MODEL_DT,
                 dt_sim: float = 5e-3, device="cpu"):
        params: QuadParams = load_nominal(nominal_yaml)
        super().__init__(params, dt=dt, dt_sim=dt_sim, device=device)

    @torch.no_grad()
    def rollout(self, x_hist: Tensor, a_hist: Tensor, a_fut: Tensor) -> Tensor:
        return super().rollout(x_hist, a_hist, a_fut)

    def cost_per_rollout_step(self) -> dict:
        c = dict(super().cost_per_rollout_step())
        c["params"] = 0
        return c


MHAT_FLOOR = 1e-3      # kg; [assume] module docstring (NominalMhatPhysics)


def mass_from_history(a_hist: Tensor) -> Tensor:
    """L-23 scratch m_hat (B,): per-step sum of the commanded motor thrusts, mean over the H history
    steps, divided by g. ``a_hist`` is (B, H, 4) in newtons per motor. The commands enter unclamped
    (as in the scratch) while the rollout clamps them to a_max, so a saturated history overestimates m_hat."""
    return a_hist.sum(-1).mean(-1) / G


class NominalMhatPhysics(NominalPhysics):
    """L-42: NominalPhysics with the per-window history mass estimate m_hat (module docstring)."""

    name = "nominal_mhat"

    @torch.no_grad()
    def rollout(self, x_hist: Tensor, a_hist: Tensor, a_fut: Tensor) -> Tensor:
        mhat = mass_from_history(a_hist.double()).clamp_min(MHAT_FLOOR)
        plist = [dataclasses.replace(self.params, mass=float(m)) for m in mhat.tolist()]
        nominal_sim = self.sim
        self.sim = QuadSim(plist, device=nominal_sim.device, dt_sim=nominal_sim.dt_sim)
        try:
            return ExactQuadModel.rollout(self, x_hist, a_hist, a_fut)
        finally:
            self.sim = nominal_sim
