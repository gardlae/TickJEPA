"""JEPA latent dynamics: TCN encoders, GRU predictor, SIGReg (SkyJEPA §IV-A/B, §V-C).

Written from the paper's equations; no third-party code.

Pieces
------
* :class:`Encoder`  s_t = Enc_theta(X_t), X_t = state history (Eq. 7), TCN channels
  [8, 8, 16] (§V-C). Output = last time step, dimension 16.
* :class:`ActEncoder` z_t = Enc_phi(A_t), TCN channels [4, 4, 8], output dim 8.
* :class:`Predictor` s~_{t+1} = Pred_phi(s_t, z_t), single-layer GRU, hidden 24;
  recursively unrolled (Eq. 8).
* :func:`sigreg` Eq. 10-12: Epps-Pulley statistic on M random projections, 17 knots.
* :class:`JEPA` ``loss = L_pred + lambda_sig L_SIGReg`` (Eq. 9, 13), T = U steps.

Window alignment (dataset.py): ``xs = cat(x_hist, x_fut)`` (H+U states) and
``as = cat(a_hist, a_fut)``. The latent at rollout step k (k = 0..U) encodes
``xs[k:k+H]``; the action latent used for the step k -> k+1 encodes ``as[k:k+H]``
(its last entry is ``a_fut[k]``, the action applied in that step; window k = ``cat(a_hist, a_fut)[k+1 : k+1+H]``). Targets are
``Enc(xs[k:k+H])`` for k = 1..U.

[assume] list (paper silent)
----------------------------
* TCN: causal 1-D conv, kernel 3, dilations 1, 2, 4, GELU between layers, left zero
  padding; the output is the last time step. Receptive field 15 >= H = 10.
* Predictor wiring: h_0 = tanh(Linear(s_t)); GRUCell input = cat(z_k, s~_k) (8 + 16 = 24);
  s~_{k+1} = s~_k + Linear(h_{k+1}) (residual in latent space).
* Inputs are scaled by fixed buffers (``set_norm``): defaults are identity for states
  and (a - 6.4) / 6.4 for motor thrust (a_max = 12.75 N nominal); fit from data with
  :meth:`JEPA.set_norm_from`.
* L_pred is the mean over steps of the squared L2 norm, averaged over the batch.
  Targets are not detached (Eq. 9 states no stop-gradient; SIGReg prevents collapse).
* SIGReg: integration domain t in [0, 3] [assume] (knots uniformly spaced, trapezoid
  rule; the characteristic function is Hermitian so only t >= 0 is computed), weight
  w(t) = exp(-t^2/2) (Gaussian kernel, Eq. 11), target phi_0(t) = exp(-t^2/2).
* The value is multiplied by 2N.
  - The factor 2 is Eq. 11 itself: the integral runs over the whole real line and the
    integrand is even, so the half-line quadrature needs it (not an assumption).
  - [assume, inference] N, the batch size B, is the sample-count factor of the
    Epps-Pulley test statistic (Epps & Pulley 1983, DOI 10.1093/biomet/70.3.723). Eq. 11
    shows no N; SkyJEPA evaluates it "following [49]" (LeJEPA), whose paper listing and
    reference library both multiply by N. We read those, did not copy them; LeJEPA's
    library is CC BY-NC 4.0 (defaults t_max = 3, 17 points, doubled trapezoid weights,
    ``* N``). The le-wm-nv reimplementation (no licence) only corroborates.
  - The scaled statistic is O(1) for Gaussian input (about 1.05 at these knots, whatever
    N) and grows like N away from it. ``sigreg(..., n_scaled=False)`` returns the old
    half-line value without N, i.e. half of Eq. 11's literal no-N statistic.
  - Consequence: lambda's effect grows with B. [assume] Keeping lambda * B equal to the G1
    recipe's 0.02 * 2048 needs lambda = 0.08 at B = 512 (configs/train_g1_cpu.yaml; decision
    D-035). The alternative has precedent too: LeJEPA keeps lambda fixed across batch
    128-1024 (its Table 1c).
* *Correction 2026-11-09 (DESIGN v1.3):* until then the 2N factor was dropped by an
  [assume]. At lambda = 0.02 that made the term about 1,000x weaker at B = 512. Scratch
  check (the project's SkyJEPA-reimplementations note, section 5a; batch 256, 600 steps,
  lambda = 0.02, so lambda * B was 8x below the paper recipe's under the 2N convention):
  - Unscaled, the latent collapsed to std ~3e-4, and a prober on it did no better than
    one fed zero latents.
  - With 2N the scale survived, but the latent stayed near rank-1, SIGReg was most of
    the loss, and the prober beat the zero-latent control by only 6-7 % (one seed).
  - So the fix is necessary; it is not shown sufficient.
* Projections are redrawn every call. The SIGReg input is the predicted latent tensor
  (T, B, D) of Eq. 12, averaged over T.
* Optimiser/schedule (DESIGN §3.3): Adam, wd 1e-5, clip 0.5, linear warm-up then cosine.
"""

from __future__ import annotations

import math
from typing import Callable, Iterable

import torch
from torch import Tensor, nn

STATE_DIM, ACT_DIM = 18, 4
LATENT_DIM, ACT_LATENT_DIM, HIDDEN = 16, 8, 24
A_MID = 6.4  # [assume] thrust normalisation (nominal a_max / 2)


# --------------------------------------------------------------------------- SIGReg


def sigreg(S: Tensor, n_proj: int = 256, n_knots: int = 17, t_max: float = 3.0,
           generator: torch.Generator | None = None, n_scaled: bool = True) -> Tensor:
    """SIGReg penalty (Eq. 10-12) for latents ``S`` of shape (T, B, D) or (B, D).

    Draw M unit directions xi_m uniformly on the sphere, project h = S xi_m (T, B),
    compute the empirical characteristic function over B at the knots,
    ``T^(m) = int_0^t_max w(t) |phi_B(t) - phi_0(t)|^2 dt`` by the trapezoid rule,
    multiply by 2B when ``n_scaled`` (the Epps-Pulley statistic over the symmetric
    domain; module docstring), and return the mean over projections and time steps.
    Differentiable in S.
    """
    if S.dim() == 2:
        S = S[None]
    T, B, D = S.shape
    if generator is not None:   # draw on the generator's device (CPU), then move: reproducible on any device,
        xi = torch.randn(D, n_proj, dtype=S.dtype, generator=generator,
                         device=generator.device).to(S.device)   # identical directions on CPU and CUDA (L-07a)
    else:
        xi = torch.randn(D, n_proj, device=S.device, dtype=S.dtype)
    xi = xi / xi.norm(dim=0, keepdim=True).clamp_min(1e-12)
    h = S @ xi                                                         # (T, B, M)
    t = torch.linspace(0.0, t_max, n_knots, device=S.device, dtype=S.dtype)
    arg = h[..., None] * t                                             # (T, B, M, K)
    c = torch.cos(arg).mean(1)                                         # Re phi_B (T, M, K)
    s = torch.sin(arg).mean(1)                                         # Im phi_B
    phi0 = torch.exp(-0.5 * t * t)                                     # Gaussian cf
    w = torch.exp(-0.5 * t * t)                                        # Gaussian weight
    integrand = w * ((c - phi0) ** 2 + s ** 2)                         # (T, M, K)
    dt = t_max / (n_knots - 1)
    trap = dt * (integrand.sum(-1) - 0.5 * (integrand[..., 0] + integrand[..., -1]))
    if n_scaled:
        trap = trap * (2.0 * B)      # t < 0 half of the integral, and the sample-count factor N = B
    return trap.mean()


# --------------------------------------------------------------------------- networks


class TCN(nn.Module):
    """Causal temporal conv net: (B, H, Cin) -> (B, Cout) (last time step)."""

    def __init__(self, c_in: int, channels: tuple[int, ...], kernel: int = 3):
        super().__init__()
        self.convs = nn.ModuleList()
        self.pads = []
        c = c_in
        for i, co in enumerate(channels):
            d = 2 ** i
            self.convs.append(nn.Conv1d(c, co, kernel, dilation=d))
            self.pads.append((kernel - 1) * d)
            c = co
        self.act = nn.GELU()
        self.channels, self.kernel = tuple(channels), kernel

    def forward(self, x: Tensor) -> Tensor:
        y = x.transpose(1, 2)
        for i, (conv, pad) in enumerate(zip(self.convs, self.pads)):
            y = conv(nn.functional.pad(y, (pad, 0)))
            if i < len(self.convs) - 1:
                y = self.act(y)
        return y[..., -1]

    def flops(self, H: int) -> int:
        return sum(2 * c.in_channels * c.out_channels * self.kernel * H for c in self.convs)


class Encoder(TCN):
    """State-history encoder Enc_theta, TCN [8, 8, 16] (§V-C): (B,H,18) -> (B,16)."""

    def __init__(self):
        super().__init__(STATE_DIM, (8, 8, LATENT_DIM))


class ActEncoder(TCN):
    """Action-history encoder Enc_phi, TCN [4, 4, 8] (§V-C): (B,H,4) -> (B,8)."""

    def __init__(self):
        super().__init__(ACT_DIM, (4, 4, ACT_LATENT_DIM))


class Predictor(nn.Module):
    """Single-layer GRU predictor, hidden 24 (§V-C); wiring is [assume] (module docstring)."""

    def __init__(self):
        super().__init__()
        self.init = nn.Linear(LATENT_DIM, HIDDEN)
        self.cell = nn.GRUCell(ACT_LATENT_DIM + LATENT_DIM, HIDDEN)
        self.head = nn.Linear(HIDDEN, LATENT_DIM)

    def forward(self, s0: Tensor, z: Tensor) -> Tensor:
        """s0 (B,16), z (B,U,8) -> s~_{1..U} (B,U,16) by recursive unrolling (Eq. 8)."""
        h = torch.tanh(self.init(s0))
        s = s0
        out = []
        for k in range(z.shape[1]):
            h = self.cell(torch.cat((z[:, k], s), -1), h)
            s = s + self.head(h)
            out.append(s)
        return torch.stack(out, 1)

    def flops_per_step(self) -> int:
        n_in = ACT_LATENT_DIM + LATENT_DIM
        return 2 * (3 * HIDDEN * (n_in + HIDDEN) + HIDDEN * LATENT_DIM)


class JEPA(nn.Module):
    """Encoders + predictor + the Eq. 13 loss."""

    def __init__(self, lam_sig: float = 0.02, n_proj: int = 256, n_knots: int = 17):
        super().__init__()
        self.enc, self.act_enc, self.pred = Encoder(), ActEncoder(), Predictor()
        self.lam_sig, self.n_proj, self.n_knots = lam_sig, n_proj, n_knots
        self.register_buffer("x_mean", torch.zeros(STATE_DIM))
        self.register_buffer("x_std", torch.ones(STATE_DIM))
        self.register_buffer("a_mean", torch.full((ACT_DIM,), A_MID))
        self.register_buffer("a_std", torch.full((ACT_DIM,), A_MID))

    # -- normalisation
    def set_norm(self, x_mean, x_std, a_mean, a_std) -> None:
        for name, v in (("x_mean", x_mean), ("x_std", x_std), ("a_mean", a_mean), ("a_std", a_std)):
            getattr(self, name).copy_(torch.as_tensor(v).reshape(-1))

    def set_norm_from(self, x: Tensor, a: Tensor) -> None:
        """Fit per-channel mean/std from (N,18) states and (N,4) actions."""
        self.set_norm(x.mean(0), x.std(0).clamp_min(1e-3), a.mean(0), a.std(0).clamp_min(1e-3))

    def _nx(self, x: Tensor) -> Tensor:
        return (x - self.x_mean) / self.x_std

    def _na(self, a: Tensor) -> Tensor:
        return (a - self.a_mean) / self.a_std

    # -- windows
    @staticmethod
    def _windows(seq: Tensor, H: int, n: int) -> Tensor:
        """(B, >=H+n-1, D) -> (B, n, H, D): windows seq[:, k:k+H], k = 0..n-1."""
        return torch.stack([seq[:, k:k + H] for k in range(n)], 1)

    def encode_state(self, x_hist: Tensor) -> Tensor:
        """s_t from the history (B,H,18) -> (B,16)."""
        return self.enc(self._nx(x_hist))

    def latents(self, x_hist: Tensor, a_hist: Tensor, a_fut: Tensor) -> Tensor:
        """Latent rollout (B,U+1,16): s_0 = Enc(x_hist) then s~_1..s~_U (Eq. 8)."""
        B, H, _ = x_hist.shape
        U = a_fut.shape[1]
        a_all = self._na(torch.cat((a_hist, a_fut), 1))
        # window k ends at a_fut[k] = a_all[H+k], the action applied over step k
        aw = self._windows(a_all[:, 1:], H, U)                           # (B,U,H,4)
        z = self.act_enc(aw.reshape(B * U, H, ACT_DIM)).reshape(B, U, -1)
        s0 = self.encode_state(x_hist)
        return torch.cat((s0[:, None], self.pred(s0, z)), 1)

    def targets(self, x_hist: Tensor, x_fut: Tensor) -> Tensor:
        """Encoded future states s_{t+1..t+U} (B,U,16)."""
        B, H, _ = x_hist.shape
        U = x_fut.shape[1]
        xw = self._windows(self._nx(torch.cat((x_hist, x_fut), 1)), H, U + 1)[:, 1:]
        return self.enc(xw.reshape(B * U, H, STATE_DIM)).reshape(B, U, -1)

    def loss(self, x_hist: Tensor, a_hist: Tensor, a_fut: Tensor, x_fut: Tensor,
             generator: torch.Generator | None = None) -> dict:
        """Eq. 13. Returns {"loss", "pred" (Eq. 9), "sigreg" (Eq. 12)}."""
        s_pred = self.latents(x_hist, a_hist, a_fut)[:, 1:]
        s_tgt = self.targets(x_hist, x_fut)
        l_pred = ((s_pred - s_tgt) ** 2).sum(-1).mean()
        l_sig = sigreg(s_pred.transpose(0, 1), self.n_proj, self.n_knots, generator=generator)
        return {"loss": l_pred + self.lam_sig * l_sig, "pred": l_pred, "sigreg": l_sig}

    def n_params(self) -> dict:
        c = lambda m: sum(p.numel() for p in m.parameters())
        return {"enc": c(self.enc), "act_enc": c(self.act_enc), "pred": c(self.pred),
                "total": c(self)}


# --------------------------------------------------------------------------- training


def lr_at(step: int, peak: float = 5e-3, final: float = 1e-4, warmup: int = 4000,
          total: int = 20000) -> float:
    """Linear warm-up 0 -> peak over ``warmup`` steps, cosine to ``final`` at ``total`` (§V-C)."""
    if step < warmup:
        return peak * step / max(warmup, 1)
    p = min(1.0, (step - warmup) / max(total - warmup, 1))
    return final + 0.5 * (peak - final) * (1.0 + math.cos(math.pi * p))


def fit_jepa(model: JEPA, batches: Iterable, steps: int, *, peak_lr: float = 5e-3,
             final_lr: float = 1e-4, warmup: int = 4000, total: int | None = None,
             weight_decay: float = 1e-5, clip: float = 0.5, seed: int | None = None,
             parts: dict | None = None, start_step: int = 0, state: dict | None = None,
             stop: Callable[[int], bool] | None = None) -> list[float]:
    """Stage 1: train encoders + predictor on Eq. 13. ``batches`` yields
    (x_hist, a_hist, a_fut, x_fut) and is cycled. Returns the loss history. If ``parts`` is a dict,
    the per-step L_pred and SIGReg values are appended to ``parts["pred"]`` and ``parts["sigreg"]``.

    L-20a resume (defaults keep the old behaviour): the loop runs from ``start_step`` (the schedule
    uses the absolute step) to ``steps``. ``state`` is an in/out dict: ``state["opt"]`` and
    ``state["gen"]`` (the SIGReg generator), when present, are restored before the first step; on
    return ``state["step"]`` holds the steps done and ``state["stopped"]`` whether ``stop`` ended the
    loop early, in which case the optimiser and generator states are written back. ``stop(step)``
    is asked after each completed step before the last; it needs ``state``. The history returned
    covers only the steps run in this call."""
    gen = None if seed is None else torch.Generator().manual_seed(int(seed))
    if gen is not None and state is not None and state.get("opt") is not None and state.get("gen") is not None:
        gen.set_state(state["gen"])

    def loss_of(xb):
        out = model.loss(*xb, generator=gen)
        if parts is not None:
            parts.setdefault("pred", []).append(float(out["pred"].detach()))
            parts.setdefault("sigreg", []).append(float(out["sigreg"].detach()))
        return out["loss"]

    total = steps if total is None else total
    model.train()
    hist = _fit(list(model.parameters()), loss_of, batches, steps, lr=0.0, weight_decay=weight_decay,
                clip=clip, start_step=start_step, state=state, stop=stop,
                lr_of=lambda k: lr_at(k, peak_lr, final_lr, warmup, total))
    if state is not None and state["stopped"]:
        state["gen"] = None if gen is None else gen.get_state()
    return hist


def _fit(params: list, loss_of: Callable, batches: Iterable, steps: int, *, lr: float, weight_decay: float,
         clip: float, start_step: int, state: dict | None, stop: Callable[[int], bool] | None,
         lr_of: Callable[[int], float] | None = None) -> list[float]:
    """The Adam loop of ``fit_jepa``, ``fit_predictive`` and ``fit_prober``: ``loss_of(batch)`` per step,
    gradients of ``params`` clipped to ``clip``; ``lr_of(step + 1)``, if given, sets the learning rate
    before each step. ``start_step``, ``state`` and ``stop`` as in :func:`fit_jepa` (``opt`` only)."""
    if stop is not None and state is None:
        raise ValueError("stop needs a state dict")
    opt = torch.optim.Adam(params, lr=lr, weight_decay=weight_decay)
    if state is not None and state.get("opt") is not None:
        opt.load_state_dict(state["opt"])
    hist, step = [], int(start_step)
    while step < steps:
        for xb in batches:
            if step >= steps:
                break
            if lr_of is not None:
                for g in opt.param_groups:
                    g["lr"] = lr_of(step + 1)
            loss = loss_of(xb)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, clip)
            opt.step()
            hist.append(float(loss.detach()))
            step += 1
            if stop is not None and step < steps and stop(step):
                state.update(step=step, stopped=True, opt=opt.state_dict())
                return hist
    if state is not None:
        state.update(step=step, stopped=False)
    return hist
