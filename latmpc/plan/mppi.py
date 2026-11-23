"""Batched MPPI over a :class:`DynamicsModel`, fixed or anytime budget (DESIGN §3.4, §4).

One call of :meth:`MPPI.plan`:

1. take the nominal action sequence (the previous solution shifted by
   ``shift_steps``, else the reference thrusts, else the last applied action);
2. draw ``S`` Gaussian perturbations (per motor, std ``cfg.sigma``), add them to the
   nominal, clamp to the model's action bounds;
3. roll all samples out through ``model.rollout`` **as one batch** (Fixed) or in
   batches of ``cfg.chunk`` until the deadline is near (Anytime);
4. cost each rollout (Q blockwise on position, velocity, SO(3) log attitude error,
   body rate; R per motor, DESIGN §5.3), weight ``w ∝ exp(-(c - c_min) / lam)``
   over the samples that finished, and return the weighted mean sequence.

Anytime rule (DESIGN §3.4): before each chunk after the first, the planner reads
the wall clock and stops when the time left is less than the EWMA of the measured
cost of one full chunk (kept per horizon ``U`` across calls). The first chunk always
runs, so a plan exists even when the deadline is shorter than one chunk; the
overshoot is then at most about one chunk's cost (the DESIGN §4 invariant).

Return value: ``(actions, info)`` where ``actions`` is the **full** planned sequence,
shape ``(U_used, 4)`` (unbatched), ``actions[0]`` to be applied now and
``actions[k]`` k model steps (k * 0.05 s) later. The miss policy ``shift`` of the
loop (L-09) executes ``actions[1]``, ``actions[2]``, ... of the last finished plan.

Choices where DESIGN is silent, each [assume]
---------------------------------------------
* [assume] Time alignment (same as a dataset window, DESIGN §3.2): ``x_hist[:, -1]``
  is the current state; ``a_hist[:, k]`` is the action applied during the model step
  that ended at ``x_hist[:, k]``; ``a_fut[:, j]`` is applied during step ``j`` and
  produces ``x_fut[:, j]``. Reference row ``j`` is compared with ``x_fut[:, j]``,
  i.e. the state at ``t_now + (j + 1) dt``.
* [assume] Inputs are one vehicle: ``x_hist`` (H,18) or (1,H,18), ``a_hist`` (H,4)
  or (1,H,4). The planner's dtype and device follow ``x_hist`` / the constructor.
* [assume] ``ref_window`` is a tensor/array ``(U_r, 18)`` (or ``(1, U_r, 18)``) of
  reference states, or a mapping ``{"x_ref": (U_r,18), "a_ref": (U_r,4)}`` (also a
  2-tuple ``(x_ref, a_ref)``). ``U_r >= 1``; if ``U_r < U_used`` the last row is
  repeated, extra rows are ignored.
* [assume] R penalises the deviation from ``a_ref`` (feed-forward motor thrusts);
  without ``a_ref`` it penalises the deviation from the last applied action
  ``a_hist[:, -1]``. No importance-sampling control-cost term (with lam = 1e-4 it is
  negligible) and no separate terminal cost.
* D-021 (L-12, answered by the user): SkyJEPA's platform takes collective thrust and
  body-rate commands (§V-A), so ``sigma`` and ``R`` are PER CHANNEL (T, tau_x, tau_y,
  tau_z), not per motor. ``MPPIConfig.noise_space`` (default ``"wrench"``):
  - ``"wrench"``: noise is drawn in (T [N], tau [N m]) with std ``sigma``, mapped to
    motor deltas by the inverse of the X mixer of ``latmpc/sim/quad.py`` (nominal arm
    and km, from ``load_nominal()``), and ``R`` weights the squared wrench of the
    action deviation (the same mixer, forward). [assume] units N and N m.
    [assume] ``Rb = [T, tau_x, tau_y, tau_z]`` is applied to the mixer output, so
    the R cost is ``sum_ch R_ch * (M da)_ch^2``.
  - ``"motor"``: the L-08 behaviour, sigma and R per motor (bit-identical).
  The action interface stays the four motor forces.
* [assume] ``MPPIConfig.cost_norm`` (default True since L-08b / D-025(a); False = Table II literal):
  per call, the rollout costs are divided by their spread (std over the finite
  samples that finished, 1 if zero) before the softmax, so lam is dimensionless and
  the weights do not change if all costs are scaled. ``sigma_scale`` (L-08b, default 1)
  multiplies ``sigma`` (the noise std only, not R); ``U`` default 15 (DESIGN v1.2).
* [assume] Sample 0 is the unperturbed nominal sequence (zero noise), so the
  nominal is always evaluated, also in the first anytime chunk.
* [assume] Noise is drawn up front for all ``S`` samples (numpy Generator, :func:`draw_noise`) seeded
  by ``(cfg.seed, call index)`` (numpy SeedSequence), then moved to the device. The
  first ``n`` samples are the same whatever ``S`` or chunking is, so Fixed, Anytime
  and different deadlines are paired; same seed -> same actions on the same device.
* [assume] Action bounds come from ``model.action_bounds = (a_min, a_max)`` if the
  model has that attribute (the exact model does); otherwise samples are not clamped.
* [assume] Warm start: the previous solution shifted by ``shift_steps`` (default 1,
  one model step per plan call; the loop may change it), padded with its last action
  and cut or padded to the new ``U``. :meth:`MPPI.reset` clears it.
* [assume] ``policy=None`` means ``Fixed(cfg.S, cfg.U)``. Under Fixed the deadline is
  only reported; ``chunks_done`` counts rollout batches (1 for Fixed).
* [assume] ``PlanInfo.t_start``/``t_end`` are ``time.perf_counter()`` seconds; the
  loop converts them to episode time. ``deadline_met`` is True when there is no
  deadline. The chunk-cost EWMA uses alpha = 0.3 and full chunks only.
* [assume] ``MPPIConfig.seed`` (default 0) is added after the DESIGN fields (DESIGN
  §1: every entry point takes a seed; the constructor signature stays as specified).
* CUDA graphs (``cfg.use_cuda_graphs``): only on a CUDA device; a no-op on CPU.
  The rollout + cost of each (batch, U) shape is captured once and replayed; if the
  capture fails the planner warns once and stays eager. UNTESTED: no GPU was
  available when this was written (L-08, 2026-11-06).

Stage timers (L-46)
-------------------
After each call ``MPPI.last_stages`` holds the wall time of each stage of that call, in seconds, summed
over chunks (None when the timers are off). It is a planner attribute, not a PlanInfo field: PlanInfo's
fields are the DESIGN §3.4 list, pinned by tests/test_mppi.py. Timers are on when ``MPPI.stage_timers``
is True (default; env ``LATMPC_STAGE_TIMERS=0`` turns them off, for the with/without overhead check). Stages:

* ``prep``: from ``t_start`` to the clamped samples: input parsing, cost-weight buffers, warm start,
  the noise draw (numpy, host) and its move to the device.
* ``rollout``: ``model.rollout`` over the S x U samples. The model's history encode (the JEPA's
  ``latents`` encodes the history window inside ``rollout``) is part of it: no model exposes it
  separately, so there is no ``encode`` stage. With CUDA graphs the rollout and the trajectory cost are
  one captured graph and cannot be split; then ``rollout`` holds both (the loop notes ``st_fused=1``).
* ``cost``: the trajectory cost (Q and R terms) and the weighting (spread, softmax, weighted mean).
  In anytime mode the host's deadline check and per-chunk sync between chunks fall in the next chunk's
  ``rollout`` interval.

How: on the CPU, ``time.perf_counter()`` marks (the origin is ``t_start``). On CUDA,
``torch.cuda.Event(enable_timing=True)`` recorded on the planner device's current stream at the same
points; their elapsed times are read after the call's existing final sync and after ``t_end``, so no
synchronisation is added and the measured latency is unchanged. CUDA intervals are device-timeline
intervals (gaps where the GPU waits for host launches count); host work before the first event and the
final sync's return are not in any stage (the loop reports them as ``other``). Events are recorded on
the torch current stream only: an ORT/TRT backend that runs on its own stream is seen as that stream
sees it. UNTESTED on CUDA (written on a CPU-only host, 2026-11-15).

Engine path (L-08c, opt-in)
---------------------------
A model with a ``rollout_cost(x_hist, a_hist, a_fut, x_ref, a_ref, q, r, MT)`` method (``MT`` = M^T in wrench
space, None in motor space; returns (n,)), e.g. :class:`latmpc.export.fused.OrtFusedCost`, is costed by that
one call instead of ``model.rollout`` + :func:`trajectory_cost` (stage ``rollout`` then holds both). The
weighting stays the reference's. A model without the method runs exactly as before.

Fast step (L-53, ``MPPIConfig.fast_step``, default off)
-------------------------------------------------------
Same plan, less host work per call (Orin LIVE: prep ~4 ms and ~2 ms of weighting were host-side). Off, the
path above runs unchanged (it is the reference). On:

* Device constants (Q, R, sigma * sigma_scale, the mixer M and its inverse, lam) are built once per dtype
  with the reference's expressions and refreshed in place when a host-side comparison of the cfg values
  sees a change (captured graphs keep their addresses).
* All per-call inputs (x_hist, a_hist, x_ref and a_ref after ``_fit_rows``, the float64 noise, the
  warm-start row index) are written into one pinned staging buffer per (S, U, H, dtype) and moved with ONE
  non_blocking H2D copy into static device buffers (inputs already on the planner device: one D2D copy each).
  The noise is cast on the device, as in the reference (castfix).
* :meth:`MPPI.prefetch` draws the next call's noise (``draw_noise(seed, call, S, U)``, the same values) into
  the staging buffer between calls; ``plan`` uses it when (seed, call, S, U) match, else draws on demand.
  ``reset`` drops it. A no-op unless ``fast_step``.
* The nominal is a device gather over [warm-start buffer; a_ref] with a host-computed row index that
  reproduces ``_nominal`` / ``_fit_rows`` (warm start shifted by ``shift_steps``, padded with its last row;
  cold: a_ref, or the last applied action). A warm start set from outside (``seed_hover_warm_start``) is
  copied into the buffer first.
* Weighting without host syncs: non-finite costs are masked; the spread is ``Tensor.std`` when every cost is
  finite (bit-identical to the reference) and a masked unbiased std otherwise (same value, rounding may
  differ); lam is a device tensor (CPU: true division; CUDA: multiply by the float64 reciprocal, which is what
  CUDA does for a Python-scalar divisor). The plan, cost_min, cost_mean and the finite count come back in
  ONE float64 D2H copy into pinned memory after the step; the all-non-finite error is raised from it (the
  warm start is then left unchanged, as in the reference).
* Fixed on CUDA with ``use_cuda_graphs``: one captured graph from the static buffers to the plan (noise
  transform, sample 0 = nominal, gather, clamp, rollout, cost, weighting, warm-start update); stage
  ``rollout`` then holds the whole graph (``st_fused=1``). Anytime keeps the per-chunk graphs with the fast
  weighting. A failed capture warns once and runs the same steps eagerly (``graphs_used=0``). The first
  replay of each graph is checked against eager twice, in the capturing call: on perturbed inputs (then
  restored) and on the call's own inputs (rtol 1e-5); on a mismatch the warm start is restored, the call
  runs eagerly, and graphs stay off (``graphs_used=0``).
* A TensorRT runner (``TRTRollout``) gets ``trt_sync = False`` (no per-call stream sync, persistent output
  buffers, capturable); rows note ``trt_sync=0``. The reference path keeps its synchronising runner.
* CUDA: the step runs on a dedicated non-default stream (it waits for the caller's stream at the start),
  and only that stream is synchronised. The plan returned is a CPU tensor copied inside ``plan()`` (stage
  ``d2h``, before ``t_end``), so a caller's ``t_end - t_start`` already charges the copy.
* [assume] Switching the planner dtype between calls while keeping the warm start converts the stored warm
  start (kept in the planner dtype) instead of the previous plan's own dtype; identical except for fp16.
"""

from __future__ import annotations

import dataclasses
import math
import os
import time
import warnings
from typing import Any, ClassVar, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np
import torch
from torch import Tensor

from latmpc.plan.sched import BudgetPolicy, Fixed
from latmpc.sim.quad import _MIX, QuadParams, QuadSim, load_nominal
from latmpc.utils import so3_log, vec9_to_mat

MODEL_DT = 0.05  # s, DESIGN §1
_EWMA_ALPHA = 0.3
STAGE_TIMERS_ENV = "LATMPC_STAGE_TIMERS"   # L-46: "0" turns the stage timers off


def stage_timers_default() -> bool:
    """True unless ``LATMPC_STAGE_TIMERS`` is 0/false/no/off (L-46)."""
    return os.environ.get(STAGE_TIMERS_ENV, "1").strip().lower() not in ("0", "false", "no", "off")


class _StageTimer:
    """Marks the end of each stage of one plan call (L-46; module docstring, "Stage timers").

    ``mark(name)`` ends stage ``name`` at this point; :meth:`durations` (call it only after the
    call's final sync) sums the intervals per name. CPU: ``perf_counter`` floats; CUDA: timing events
    recorded on the device's current stream (no synchronisation here)."""

    __slots__ = ("cuda", "stream", "names", "marks")

    def __init__(self, device: torch.device, t0: float):
        self.cuda = device.type == "cuda"
        self.stream = torch.cuda.current_stream(device) if self.cuda else None
        self.names: list = [None]
        self.marks: list = [self._now() if self.cuda else t0]

    def _now(self):
        if self.cuda:
            e = torch.cuda.Event(enable_timing=True)
            e.record(self.stream)
            return e
        return time.perf_counter()

    def mark(self, name: str) -> None:
        self.names.append(name)
        self.marks.append(self._now())

    def durations(self) -> dict:
        out: dict = {}
        m = self.marks
        for i in range(1, len(m)):
            d = m[i - 1].elapsed_time(m[i]) * 1e-3 if self.cuda else m[i] - m[i - 1]
            out[self.names[i]] = out.get(self.names[i], 0.0) + d
        return out


@runtime_checkable
class DynamicsModel(Protocol):
    """Local copy of the DESIGN §3.3 protocol (``models/api.py`` is L-06's)."""

    name: str

    def rollout(self, x_hist: Tensor, a_hist: Tensor, a_fut: Tensor) -> Tensor: ...

    def cost_per_rollout_step(self) -> dict: ...


@dataclasses.dataclass
class MPPIConfig:
    S: int = 512
    U: int = 15                               # DESIGN v1.2 / Table II (training unroll stays 20)
    lam: float = 1e-4
    sigma: tuple = (0.60, 0.15, 0.15, 0.05)   # [S§V-D Table II]; per motor [assume]
    Q: tuple = (400, 40, 20, 20)              # position, velocity, attitude (SO(3) log), omega
    R: tuple = (0.01, 0.05, 0.05, 0.10)       # per motor (DESIGN §5.3)
    chunk: int = 64                           # anytime granularity
    use_cuda_graphs: bool = True
    seed: int = 0                             # [assume] added (module docstring)
    noise_space: str = "wrench"               # D-021: "wrench" (T, tau) | "motor" (L-08)
    cost_norm: bool = True                    # D-025(a): costs / spread per call (lam dimensionless)
    sigma_scale: float = 1.0                  # L-08b: multiplies sigma (Table II units unknown, D-025)
    fast_step: bool = False                   # L-53: staged inputs, sync-free weighting, one graph (docstring)
    # L-53: off, fast_step is left out of to_dict, so every hash that holds an MPPIConfig (episode rows,
    # DataGenConfig shards, tune rows) is the pre-L-53 one
    SERIALISE_OMIT_IF_FALSE: ClassVar[tuple] = ("fast_step",)


@dataclasses.dataclass
class PlanInfo:
    S_used: int
    U_used: int
    chunks_done: int
    t_start: float
    t_end: float
    deadline_met: bool
    cost_min: float
    cost_mean: float


def _seed_for(seed: int, call: int) -> int:
    return int(np.random.SeedSequence([int(seed), int(call)]).generate_state(1, np.uint32)[0])


def draw_noise(seed: int, call: int, S: int, U: int) -> Tensor:
    """Standard-normal noise (S, U, 4), float64, CPU.

    numpy's Generator fills the array sequentially in C order, so for a fixed ``U``
    the first ``n`` samples are identical for every ``S >= n`` (torch.randn does not
    guarantee this: its vectorised path changes with the element count). This is
    what pairs Fixed runs at different ``S`` and Anytime runs with any ``S_used``.
    """
    rng = np.random.default_rng(_seed_for(seed, call))
    return torch.from_numpy(rng.standard_normal((int(S), int(U), 4)))


def _draw_noise_into(seed: int, call: int, out: np.ndarray) -> None:
    """L-53: :func:`draw_noise` written into ``out`` (float64, C-contiguous (S, U, 4)); same values."""
    np.random.default_rng(_seed_for(seed, call)).standard_normal(out=out)


def _fit_rows(t: Tensor, n: int) -> Tensor:
    """(T, D) -> (n, D): cut, or pad by repeating the last row."""
    if t.shape[0] >= n:
        return t[:n]
    return torch.cat((t, t[-1:].expand(n - t.shape[0], t.shape[1])), 0)


def trajectory_cost(X: Tensor, a: Tensor, x_ref: Tensor, a_ref: Tensor, q: Tensor, r: Tensor,
                    MT: Tensor | None = None) -> Tensor:
    """The MPPI rollout cost (n,) of predicted states ``X`` (n,U,18) and actions ``a`` (n,U,4) against
    ``x_ref`` (U,18) / ``a_ref`` (U,4): Q blockwise on position, velocity, SO(3) log attitude error and
    body rate, R on the action deviation (``MT`` = M^T maps it to the wrench, D-021; None in motor space),
    summed over U. The reference planner's math (moved out of ``MPPI._rollout_cost`` unchanged, L-08c) so
    the fused ONNX graph (:mod:`latmpc.export.fused`) traces the same function."""
    e_p = X[..., 0:3] - x_ref[:, 0:3]
    e_v = X[..., 3:6] - x_ref[:, 3:6]
    Rm = vec9_to_mat(X[..., 6:15])
    Rr = vec9_to_mat(x_ref[:, 6:15])
    e_R = so3_log(Rr.transpose(-1, -2) @ Rm)
    e_w = X[..., 15:18] - x_ref[:, 15:18]
    c = (q[0] * (e_p * e_p).sum(-1) + q[1] * (e_v * e_v).sum(-1)
         + q[2] * (e_R * e_R).sum(-1) + q[3] * (e_w * e_w).sum(-1))
    da = a - a_ref
    if MT is not None:
        da = da @ MT                               # (n,U,4) wrench of the deviation (D-021)
    c = c + (r * da * da).sum(-1)
    return c.sum(-1)


class MPPI:
    def __init__(self, model: DynamicsModel, cfg: MPPIConfig, device="cpu"):
        if not hasattr(model, "rollout"):
            raise TypeError("model must implement rollout(x_hist, a_hist, a_fut)")
        if cfg.lam <= 0:
            raise ValueError("lam must be positive")
        if cfg.chunk < 1 or cfg.S < 1 or cfg.U < 1:
            raise ValueError("S, U and chunk must be >= 1")
        if len(cfg.sigma) != 4 or len(cfg.R) != 4 or len(cfg.Q) != 4:
            raise ValueError("sigma and R need 4 entries (per motor), Q 4 (blocks)")
        if cfg.noise_space not in ("wrench", "motor"):
            raise ValueError("noise_space must be 'wrench' or 'motor'")
        self.model = model
        self.cfg = cfg
        nom = load_nominal()
        d = nom.arm / math.sqrt(2.0)
        scale = np.array([1.0, d, d, nom.km])
        M = np.asarray(_MIX, dtype=np.float64) * scale[:, None]   # wrench = M @ f
        self.device = torch.device(device)
        # on the planner's device (P-04): a CPU copy inside the cost broke CUDA runs and graph capture
        self._M = torch.as_tensor(M, device=self.device)                          # (4,4) [T, tx, ty, tz]
        self._Minv = torch.as_tensor(np.linalg.inv(M), device=self.device)        # f = Minv @ wrench
        self.use_graphs = bool(cfg.use_cuda_graphs) and self.device.type == "cuda"
        self.shift_steps = 1
        self.chunk_cost_s: dict[int, float] = {}  # EWMA of one full chunk, per U
        self._graphs: dict[tuple, Any] = {}
        self._graph_failed = False
        self.stage_timers = stage_timers_default()   # L-46
        self._timer: _StageTimer | None = None
        self._capturing = False
        self._last_timer: _StageTimer | None = None  # L-46: timer of the last call, read lazily
        self._last_stages: dict | None = None        # L-46: per-stage seconds of the last call (cache)
        # L-53 fast step state (module docstring, "Fast step")
        self._fs_slots: dict[tuple, _FastSlot] = {}   # staging + static device buffers per shape
        self._fs_su: dict[tuple, _FastSlot] = {}      # (S, U) -> last slot used, for prefetch
        self._fs_consts: dict[torch.dtype, _FastConsts] = {}
        self._fs_prev: dict[torch.dtype, Tensor] = {}  # warm-start buffer per dtype (graphs read it)
        self._fs_own: Tensor | None = None            # the view of _fs_prev that _u_prev holds after a fast call
        self._fs_stream = None
        self._fs_warned = False
        self._fs_runner_of = None                     # the model whose TensorRT runner was set to trt_sync=False
        self.fast_trt_nosync = False                  # True once a TensorRT runner runs without its sync (notes)
        self.fast_prefetch_hits = 0                   # calls that used prefetched noise (tests)
        self.reset()

    @property
    def last_stages(self) -> dict | None:
        """Per-stage seconds of the last call (L-46), computed on first access after plan() returns."""
        if self._last_stages is None and self._last_timer is not None:
            self._last_stages = self._last_timer.durations()
            self._last_timer = None
        return self._last_stages

    def reset(self, seed: int | None = None) -> None:
        """Clear the warm start and the call counter (the timing EWMA is kept)."""
        if seed is not None:
            self.cfg = dataclasses.replace(self.cfg, seed=int(seed))
        self._u_prev: Tensor | None = None
        self._calls = 0
        self._fs_pref = None                          # L-53: prefetched noise, invalid after a reset

    # ------------------------------------------------------------------ inputs

    def _as(self, a, dtype=None) -> Tensor:
        return torch.as_tensor(a, device=self.device, dtype=dtype)

    @staticmethod
    def _as_keep(a, dtype=None) -> Tensor:
        """L-53: a tensor stays on its device; anything else becomes a CPU tensor (the reference's ``_as``
        copies it to the planner device; the fast step stages it instead)."""
        return torch.as_tensor(a, dtype=dtype)

    def _parse(self, x_hist, a_hist, ref_window, U: int, as_=None):
        _as = self._as if as_ is None else as_
        xh = _as(x_hist)
        if not xh.is_floating_point():
            xh = xh.to(torch.float64)
        dtype = xh.dtype
        ah = _as(a_hist, dtype)
        if xh.dim() == 2:
            xh = xh[None]
        if ah.dim() == 2:
            ah = ah[None]
        if xh.dim() != 3 or xh.shape[0] != 1 or xh.shape[2] != 18:
            raise ValueError(f"x_hist must be (H,18) or (1,H,18), got {tuple(xh.shape)}")
        if ah.dim() != 3 or ah.shape[0] != 1 or ah.shape[2] != 4:
            raise ValueError(f"a_hist must be (H,4) or (1,H,4), got {tuple(ah.shape)}")
        if isinstance(ref_window, Mapping):
            x_ref, a_ref = ref_window["x_ref"], ref_window.get("a_ref")
        elif isinstance(ref_window, (tuple, list)) and len(ref_window) == 2:
            x_ref, a_ref = ref_window
        else:
            x_ref, a_ref = ref_window, None
        x_ref = _as(x_ref, dtype)
        if x_ref.dim() == 3 and x_ref.shape[0] == 1:
            x_ref = x_ref[0]
        if x_ref.dim() != 2 or x_ref.shape[1] != 18 or x_ref.shape[0] < 1:
            raise ValueError(f"x_ref must be (U_r,18), got {tuple(x_ref.shape)}")
        x_ref = _fit_rows(x_ref, U)
        has_aref = a_ref is not None
        if has_aref:
            a_ref = _as(a_ref, dtype)
            if a_ref.dim() == 3 and a_ref.shape[0] == 1:
                a_ref = a_ref[0]
            if a_ref.dim() != 2 or a_ref.shape[1] != 4:
                raise ValueError(f"a_ref must be (U_r,4), got {tuple(a_ref.shape)}")
            a_ref = _fit_rows(a_ref, U)
        else:
            a_ref = ah[0, -1:].expand(U, 4)
        return xh, ah, x_ref.contiguous(), a_ref.contiguous(), has_aref

    def _nominal(self, ah: Tensor, a_ref: Tensor, has_aref: bool, U: int) -> Tensor:
        if self._u_prev is not None:
            u = self._u_prev.to(ah.dtype)
            k = min(int(self.shift_steps), u.shape[0] - 1) if u.shape[0] > 1 else 0
            u = u[k:] if k > 0 else u
            return _fit_rows(u, U).clone()
        return (a_ref if has_aref else ah[0, -1:].expand(U, 4)).clone()

    # ------------------------------------------------------------------ cost

    def _rollout_cost(self, xh: Tensor, ah: Tensor, a: Tensor, x_ref: Tensor, a_ref: Tensor,
                      consts: "_FastConsts | None" = None) -> Tensor:
        """Rollout cost (n,) of action samples a (n,U,4). ``consts`` (L-53 fast step) supplies the cached
        Q, R and mixer; None reads the reference's per-call buffers (unchanged). A model with a
        ``rollout_cost`` method (L-08c fused engine) takes :meth:`_engine_cost` instead."""
        fused = getattr(self.model, "rollout_cost", None)
        if fused is not None:
            return self._engine_cost(fused, xh, ah, a, x_ref, a_ref, consts)
        n = a.shape[0]
        X = self.model.rollout(xh.expand(n, -1, -1).contiguous(),
                               ah.expand(n, -1, -1).contiguous(), a)
        if X.shape != (n, a.shape[1], 18):
            raise ValueError(f"model.rollout returned {tuple(X.shape)}, expected {(n, a.shape[1], 18)}")
        if self._timer is not None and not self._capturing:
            self._timer.mark("rollout")    # L-46 (eager only: never inside a graph capture or its warm-up)
        if X.dtype in (torch.float16, torch.bfloat16):
            # P-04: the cost is summed in fp32. In fp16 it overflowed (> 65504) once the warm start drifted,
            # and the plan failed with "all costs non-finite" (fp16 plan timing on the RTX 5080).
            X, a, x_ref, a_ref = X.float(), a.float(), x_ref.float(), a_ref.float()
        if consts is None:
            q = self._Q.to(X.dtype)
            r = self._R.to(X.dtype)
        else:
            q, r = consts.qr(X.dtype)
        MT = None
        if self.cfg.noise_space == "wrench":
            dt = torch.result_type(a, a_ref)           # the dtype of da = a - a_ref
            MT = self._M.to(dtype=dt).T if consts is None else consts.MT(dt)
        return trajectory_cost(X, a, x_ref, a_ref, q, r, MT)

    def _engine_cost(self, fused, xh: Tensor, ah: Tensor, a: Tensor, x_ref: Tensor, a_ref: Tensor,
                     consts: "_FastConsts | None" = None) -> Tensor:
        """L-08c engine path: ``model.rollout_cost`` (rollout + trajectory cost in one call, e.g. the fused
        ONNX graph of :mod:`latmpc.export.fused`) instead of ``model.rollout`` + :func:`trajectory_cost`.
        Same constants as the reference (Q, R, mixer M^T; ``MT=None`` in motor space). Stage ``rollout``
        holds both (one call, not separable). The costs come back in the dtype the reference would give
        (the planner dtype; fp32 for fp16/bf16, as the reference sums in fp32)."""
        n = a.shape[0]
        if consts is None:
            q, r = self._Q, self._R
        else:
            q, r = consts.Q, consts.R
        MT = None
        if self.cfg.noise_space == "wrench":
            MT = self._M.to(dtype=a.dtype).T if consts is None else consts.MT(a.dtype)
        c = fused(xh, ah, a, x_ref, a_ref, q, r, MT)
        if tuple(c.shape) != (n,):
            raise ValueError(f"model.rollout_cost returned {tuple(c.shape)}, expected {(n,)}")
        if self._timer is not None and not self._capturing:
            self._timer.mark("rollout")
        want = torch.float32 if a.dtype in (torch.float16, torch.bfloat16) else a.dtype
        return c.to(device=a.device, dtype=want)

    def _stage(self, name: str) -> None:
        if self._timer is not None:
            self._timer.mark(name)

    def _cost(self, xh, ah, a, x_ref, a_ref, consts=None) -> Tensor:
        fn = self._rollout_cost if consts is None else (
            lambda *t: self._rollout_cost(*t, consts=consts))           # L-53 fast step: cached constants
        if not self.use_graphs or self._graph_failed:
            c = fn(xh, ah, a, x_ref, a_ref)
            self._stage("cost")             # L-46: trajectory cost (the rollout was marked inside)
            return c
        key = (a.shape[0], a.shape[1], xh.shape[1], a.dtype)
        if consts is not None:
            key = key + ("fast",)
        g = self._graphs.get(key)
        if g is None:
            self._capturing = True
            try:
                g = _GraphedCost(fn, (xh, ah, a, x_ref, a_ref))
            except Exception as exc:  # pragma: no cover - CUDA only
                warnings.warn(f"CUDA graph capture failed ({exc!r}); MPPI stays eager")
                self._graph_failed = True
                self._capturing = False
                c = fn(xh, ah, a, x_ref, a_ref)
                self._stage("cost")
                return c
            finally:
                self._capturing = False
            self._graphs[key] = g
        c = g(xh, ah, a, x_ref, a_ref)  # pragma: no cover - CUDA only
        self._stage("rollout")          # L-46: fused graph = rollout + trajectory cost, not separable
        return c

    def _motor_noise(self, z: Tensor, sigma: Tensor) -> Tensor:
        """Standard-normal ``z`` (S,U,4) -> motor-force deltas (S,U,4) (D-021).

        ``"motor"``: ``z * sigma`` per motor. ``"wrench"``: ``z * sigma`` is the wrench
        noise (T, tau_x, tau_y, tau_z), mapped to motor forces by the inverse X mixer.
        """
        e = z * sigma
        if self.cfg.noise_space == "wrench":
            e = e @ self._Minv.to(device=e.device, dtype=e.dtype).T
        return e

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    # ------------------------------------------------------------------ plan

    @torch.no_grad()
    def plan(self, x_hist, a_hist, ref_window, deadline_s: float | None = None,
             policy: BudgetPolicy | None = None) -> tuple[Tensor, PlanInfo]:
        """Plan one action sequence. Returns ``(actions (U_used,4), PlanInfo)``."""
        if self.cfg.fast_step:
            return self._plan_fast(x_hist, a_hist, ref_window, deadline_s, policy)   # L-53
        t_start = time.perf_counter()
        self._timer = _StageTimer(self.device, t_start) if self.stage_timers else None
        cfg = self.cfg
        if policy is None:
            policy = Fixed(cfg.S, cfg.U)
        S, U, anytime = policy.budget(cfg)
        S, U = int(S), int(U)
        xh, ah, x_ref, a_ref, has_aref = self._parse(x_hist, a_hist, ref_window, U)
        dtype = xh.dtype
        # Cost weights live in persistent buffers, updated in place (P-04): a captured CUDA graph keeps the
        # address of the tensors it read, and a fresh tensor per call left the graph reading freed memory
        # (graph-mode plans diverged from eager ones from the second call on, on the RTX 5080).
        Qn = torch.as_tensor(cfg.Q, dtype=dtype, device=self.device)
        Rn = torch.as_tensor(cfg.R, dtype=dtype, device=self.device)
        Q0, R0 = getattr(self, "_Q", None), getattr(self, "_R", None)
        if Q0 is None or Q0.dtype != dtype or Q0.shape != Qn.shape or R0.shape != Rn.shape:
            self._Q, self._R = Qn, Rn
        else:
            self._Q.copy_(Qn)
            self._R.copy_(Rn)
        sigma = torch.as_tensor(cfg.sigma, dtype=dtype, device=self.device) * float(cfg.sigma_scale)

        u = self._nominal(ah, a_ref, has_aref, U)
        eps = draw_noise(cfg.seed, self._calls, S, U)
        self._calls += 1
        # Move first, then cast on the planner's device (test B, 2026-11-14): `.to(device, dtype)` cast float64 ->
        # dtype on the host, and above torch's grain size (S*U*4 >= 32768) that cast opened an OpenMP region whose
        # spin-waiting workers slowed a launch-bound CUDA plan by ~4 ms (20 threads) / ~0.3-3.5 ms (4 threads).
        # The values are bit-identical (checked for fp32 and fp16); on the CPU nothing changes.
        # Correction (2026-11-14, Orin Nano): that check ran on the RTX 5080's x86 host. fp32 is bit-identical on any
        # host, fp16 only where the host also rounds through float32. torch's CUDA cast and its x86 host cast round
        # float64 -> float32 -> float16; its aarch64 host cast rounds once (c10::Half takes a float16_t there). The
        # two differ where the float32 value is an fp16 tie, by 1 ULP: ~1 element in 16384 (2 of 40960 at S=1024,
        # U=10). So on the Orin this change moved those fp16 values by 1 ULP; the same kernels run, so timing is
        # unaffected. tests/test_mppi_graphs.py holds both cases.
        eps = self._motor_noise(eps.to(device=self.device).to(dtype), sigma)
        eps[0] = 0.0
        a = u[None] + eps
        bounds = getattr(self.model, "action_bounds", None)
        if bounds is not None:
            a = a.clamp(float(bounds[0]), float(bounds[1]))
        self._stage("prep")

        if not anytime:
            costs = self._cost(xh, ah, a, x_ref, a_ref)
            self._sync()
            done, chunks = S, 1
        else:
            parts, done, chunks = [], 0, 0
            ch = int(cfg.chunk)
            while done < S:
                if chunks > 0 and deadline_s is not None:
                    est = self.chunk_cost_s.get(U)
                    left = deadline_s - (time.perf_counter() - t_start)
                    if est is not None and left < est:
                        break
                n = min(ch, S - done)
                tc = time.perf_counter()
                parts.append(self._cost(xh, ah, a[done:done + n], x_ref, a_ref))
                self._sync()
                dt = time.perf_counter() - tc
                if n == ch:
                    old = self.chunk_cost_s.get(U)
                    self.chunk_cost_s[U] = dt if old is None else (1 - _EWMA_ALPHA) * old + _EWMA_ALPHA * dt
                done += n
                chunks += 1
            costs = torch.cat(parts)

        a_done = a[:done]
        finite = torch.isfinite(costs)
        c = torch.where(finite, costs, torch.full_like(costs, float("inf")))
        c_min = c.min()
        if not torch.isfinite(c_min):
            raise FloatingPointError("all MPPI rollout costs are non-finite")
        lam = cfg.lam
        if cfg.cost_norm:
            cf0 = c[finite]
            spread = float(cf0.std()) if cf0.numel() > 1 else 0.0
            lam = lam * (spread if spread > 0.0 else 1.0)
        w = torch.softmax(-(c - c_min) / lam, dim=0)
        u_new = (w[:, None, None] * a_done).sum(0)
        self._u_prev = u_new
        self._stage("cost")                 # L-46: weighting (added to the trajectory cost)
        self._sync()
        t_end = time.perf_counter()
        # L-46: keep the timer; ``last_stages`` reads its events lazily, on first access after plan()
        # returns, so the per-event host reads never land inside the caller's measured latency
        # (on CUDA the loop takes ``measured`` only after the plan's device-to-host copy).
        self._last_timer, self._timer = self._timer, None
        self._last_stages = None
        met = True if deadline_s is None else (t_end - t_start) <= deadline_s
        cf = costs[finite]
        info = PlanInfo(S_used=done, U_used=U, chunks_done=chunks, t_start=t_start, t_end=t_end,
                        deadline_met=bool(met), cost_min=float(c_min),
                        cost_mean=float(cf.mean()) if cf.numel() else float("nan"))
        return u_new.clone(), info

    # ------------------------------------------------------------------ fast step (L-53)

    def prefetch(self, S: int, U: int) -> None:
        """L-53: draw the NEXT call's noise now, between calls (``draw_noise(seed, call, S, U)``, the same
        values), into that shape's staging buffer. ``plan`` uses it when (seed, call, S, U) match, else
        draws on demand. A no-op unless ``cfg.fast_step``."""
        if not self.cfg.fast_step:
            return
        S, U = int(S), int(U)
        seed, call = int(self.cfg.seed), int(self._calls)
        sl = self._fs_su.get((S, U))
        buf = sl.noise_np if sl is not None else np.empty((S, U, 4), dtype=np.float64)
        _draw_noise_into(seed, call, buf)
        self._fs_pref = (seed, call, S, U, buf)

    def _fs_constants(self, dtype: torch.dtype) -> "_FastConsts":
        cfg = self.cfg
        vals = (tuple(float(v) for v in cfg.Q), tuple(float(v) for v in cfg.R),
                tuple(float(v) for v in cfg.sigma), float(cfg.sigma_scale), float(cfg.lam))
        k = self._fs_consts.get(dtype)
        if k is None:
            k = self._fs_consts[dtype] = _FastConsts(self, dtype, vals)
        elif k.vals != vals:                       # host-side comparison; refresh in place (graphs keep addresses)
            k.refresh(_FastConsts(self, dtype, vals))
        return k

    def _fs_prev_buf(self, dtype: torch.dtype, rows: int) -> Tensor:
        """The warm-start buffer of ``dtype`` with at least ``rows`` rows (growing it drops the fast graphs)."""
        pv = self._fs_prev.get(dtype)
        if pv is not None and pv.shape[0] >= rows:
            return pv
        new = torch.zeros(max(rows, int(self.cfg.U) + 1), 4, dtype=dtype, device=self.device)
        if pv is not None:
            new[:pv.shape[0]].copy_(pv)
            if self._fs_own is not None and self._fs_own.dtype == dtype:
                n = self._fs_own.shape[0]
                self._fs_own = new[:n]
                if self._u_prev is not None and self._u_prev.data_ptr() == pv.data_ptr():
                    self._u_prev = self._fs_own
            for sl in self._fs_slots.values():     # their graphs read the old buffer
                if sl.dtype == dtype:
                    sl.graph = None
        self._fs_prev[dtype] = new
        return new

    def _fs_sync(self) -> None:
        if self.device.type == "cuda":
            self._fs_stream.synchronize()          # only the fast step's stream (L-53)

    def _plan_fast(self, x_hist, a_hist, ref_window, deadline_s, policy):
        t_start = time.perf_counter()
        if self.device.type != "cuda":
            return self._plan_fast_on(t_start, x_hist, a_hist, ref_window, deadline_s, policy)
        if self._fs_stream is None:
            self._fs_stream = torch.cuda.Stream(self.device)
        self._fs_stream.wait_stream(torch.cuda.current_stream(self.device))   # inputs made on the caller's stream
        with torch.cuda.stream(self._fs_stream):
            return self._plan_fast_on(t_start, x_hist, a_hist, ref_window, deadline_s, policy)

    def _fs_runner_nosync(self) -> None:
        """L-53: a TensorRT runner (the model, or the ``inner`` of its on-device wrapper) syncs its stream after
        every enqueue by default; the fast step turns that off (``TRTRollout.trt_sync``)."""
        self._fs_runner_of = self.model
        for obj in (self.model, getattr(self.model, "inner", None)):
            if obj is not None and hasattr(obj, "trt_sync"):
                obj.trt_sync = False
                self.fast_trt_nosync = True

    def _plan_fast_on(self, t_start, x_hist, a_hist, ref_window, deadline_s, policy):
        if self._fs_runner_of is not self.model:
            self._fs_runner_nosync()
        self._timer = _StageTimer(self.device, t_start) if self.stage_timers else None
        cuda = self.device.type == "cuda"
        cfg = self.cfg
        if policy is None:
            policy = Fixed(cfg.S, cfg.U)
        S, U, anytime = policy.budget(cfg)
        S, U = int(S), int(U)
        xh, ah, x_ref, a_ref, _ = self._parse(x_hist, a_hist, ref_window, U, as_=self._as_keep)
        dtype, H = xh.dtype, int(xh.shape[1])
        bounds = getattr(self.model, "action_bounds", None)
        bounds = None if bounds is None else (float(bounds[0]), float(bounds[1]))
        key = (S, U, H, dtype, cfg.noise_space, bool(cfg.cost_norm), bounds)
        sl = self._fs_slots.get(key)
        if sl is None:
            sl = self._fs_slots[key] = _FastSlot(S, U, H, dtype, self.device, cfg.noise_space == "wrench",
                                                 bool(cfg.cost_norm), bounds)
        self._fs_su[(S, U)] = sl
        k = self._fs_constants(dtype)

        # warm start: the row index into [prev buffer; a_ref] reproducing _nominal / _fit_rows
        up = self._u_prev
        own = up is not None and up is self._fs_own and up.dtype == dtype
        Lp = 0 if up is None else int(up.shape[0])
        prev = self._fs_prev_buf(dtype, max(U, Lp))   # may grow (an own warm start is moved along)
        P = int(prev.shape[0])
        if Lp == 0:
            sl.idx_np[:] = P + np.arange(U)
        else:
            kk = min(int(self.shift_steps), Lp - 1) if Lp > 1 else 0
            sl.idx_np[:] = np.minimum(kk + np.arange(U), Lp - 1)

        # noise: prefetched (same values) or drawn now, straight into the staging buffer
        seed, call = int(cfg.seed), int(self._calls)
        pref, self._fs_pref = self._fs_pref, None
        if pref is not None and pref[:4] == (seed, call, S, U):
            if pref[4] is not sl.noise_np:
                sl.noise_np[...] = pref[4]
            self.fast_prefetch_hits += 1
        else:
            _draw_noise_into(seed, call, sl.noise_np)
        self._calls += 1

        # inputs -> staging (host) or straight device copies; then ONE H2D of the staging buffer
        d2d = []
        for name, t in (("xh", xh), ("ah", ah), ("x_ref", x_ref), ("a_ref", a_ref)):
            if cuda and t.device.type == "cuda":
                d2d.append((sl.d[name], t))
            else:
                sl.h[name].copy_(t)
        if cuda:
            sl.dev.copy_(sl.host, non_blocking=True)
            for dst, src in d2d:
                dst.copy_(src)
        if Lp and not own:                         # set from outside (hover warm start) or another dtype:
            prev[:Lp].copy_(up.to(dtype))          # into the buffer the gather reads
        self._stage("prep")

        if not anytime:
            g = None
            if self.use_graphs and not self._graph_failed:
                g = sl.graph
                if g is None:                      # first call of this shape: capture (inside its "rollout")
                    self._capturing = True
                    try:
                        g = sl.graph = _FastGraph(lambda final: self._fs_fixed_body(sl, k, prev, final), sl.d_out)
                        self._graphs[("fast",) + key] = g
                        if not self._fs_check_perturbed(g, sl, k, prev, key):
                            g = None               # the graph does not follow its inputs: eager
                    except Exception as exc:  # pragma: no cover - CUDA only
                        if not self._fs_warned:
                            warnings.warn(f"CUDA graph capture failed in the fast step ({exc!r}); "
                                          "MPPI runs the same steps eagerly")
                            self._fs_warned = True
                        self._graph_failed = True
                        g = None
                    finally:
                        self._capturing = False
            if g is not None:
                saved = None if g.verified else prev.clone()
                g.replay()
                if saved is not None and not self._fs_verify(g, sl, key, prev, saved):
                    g = None                       # the graph disagreed with eager: this call runs eagerly
                else:
                    self._stage("rollout")         # L-46/L-53: the fused graph, not separable
            if g is None:
                self._fs_fixed_body(sl, k, prev, True, marks=True)   # its prep adds to the staging's
            done, chunks = S, 1
        else:
            a = self._fs_samples(sl, k, prev)
            self._stage("prep")
            parts, done, chunks = [], 0, 0
            ch = int(cfg.chunk)
            while done < S:
                if chunks > 0 and deadline_s is not None:
                    est = self.chunk_cost_s.get(U)
                    left = deadline_s - (time.perf_counter() - t_start)
                    if est is not None and left < est:
                        break
                n = min(ch, S - done)
                tc = time.perf_counter()
                parts.append(self._cost(sl.d["xh"], sl.d["ah"], a[done:done + n], sl.d["x_ref"], sl.d["a_ref"],
                                        consts=k))
                self._fs_sync()
                dt = time.perf_counter() - tc
                if n == ch:
                    old = self.chunk_cost_s.get(U)
                    self.chunk_cost_s[U] = dt if old is None else (1 - _EWMA_ALPHA) * old + _EWMA_ALPHA * dt
                done += n
                chunks += 1
            costs = parts[0] if len(parts) == 1 else torch.cat(parts)
            self._fs_finish(sl, k, prev, costs, a[:done])
            self._stage("cost")
        if cuda:
            sl.h_out.copy_(sl.d_out, non_blocking=True)    # plan + stats: ONE D2H into pinned memory
            self._stage("d2h")
            self._fs_sync()
        out = sl.h_out
        nu = U * 4
        c_min, c_mean = float(out[nu]), float(out[nu + 1])
        if not math.isfinite(c_min):
            raise FloatingPointError("all MPPI rollout costs are non-finite")
        plan = out[:nu].view(U, 4).to(sl.u_dtype, copy=True)
        self._fs_own = prev[:U]
        self._u_prev = self._fs_own
        t_end = time.perf_counter()
        self._last_timer, self._timer = self._timer, None
        self._last_stages = None
        met = True if deadline_s is None else (t_end - t_start) <= deadline_s
        info = PlanInfo(S_used=done, U_used=U, chunks_done=chunks, t_start=t_start, t_end=t_end,
                        deadline_met=bool(met), cost_min=c_min, cost_mean=c_mean)
        return plan, info

    @staticmethod
    def _fs_same(got: Tensor, want: Tensor) -> bool:
        return bool(torch.allclose(got, want, rtol=1e-5, atol=1e-8, equal_nan=True))

    def _fs_drop_graph(self, sl: "_FastSlot", key, got: Tensor, want: Tensor, what: str) -> None:
        d = float((got - want).abs().nan_to_num(nan=float("inf")).max())
        warnings.warn(f"fast-step CUDA graph output differs from eager ({what}; max |d| {d:.3g}); "
                      "MPPI runs eagerly")
        sl.graph = None
        self._graphs.pop(("fast",) + key, None)
        self._graph_failed = True

    def _fs_check_perturbed(self, g: "_FastGraph", sl: "_FastSlot", k: "_FastConsts", prev: Tensor, key) -> bool:
        """L-53 capture-time check, in the capturing call (the loop's warm-up), never in a later one: with
        DIFFERENT inputs (state, references, noise and warm start shifted), one eager run and one replay must
        agree; then every buffer is restored. Guards a graph that replays the capture-time values (e.g. a
        TensorRT enqueue that baked its inputs)."""
        saved_dev, saved_prev = sl.dev.clone(), prev.clone()
        sl.d["noise"].mul_(0.5).add_(0.1)
        for name, dv in (("xh", 1e-2), ("ah", 0.05), ("x_ref", 1e-2), ("a_ref", 0.05)):
            sl.d[name].add_(dv)
        prev.add_(0.05)
        self._capturing = True                     # no stage marks
        try:
            self._fs_fixed_body(sl, k, prev, False)
        finally:
            self._capturing = False
        want = sl.d_out.clone()
        sl.d_out.fill_(float("nan"))               # a replay that does nothing must not pass
        g.replay()
        self._fs_sync()
        ok = self._fs_same(sl.d_out, want)
        if not ok:
            self._fs_drop_graph(sl, key, sl.d_out, want, "perturbed inputs")
        sl.dev.copy_(saved_dev)
        prev.copy_(saved_prev)
        return ok

    def _fs_verify(self, g: "_FastGraph", sl: "_FastSlot", key, prev: Tensor, saved: Tensor) -> bool:
        """L-53 first-replay check: the graph's output must match the eager warm-up's for the same staged
        inputs (guards a capture that "succeeds" but computes something else, e.g. a TensorRT enqueue that
        does not replay). On a mismatch: warn, restore the warm start, drop graphs (eager from now on)."""
        self._fs_sync()
        if self._fs_same(sl.d_out, g.check):
            g.verified, g.check = True, None
            return True
        self._fs_drop_graph(sl, key, sl.d_out, g.check, "same inputs")
        prev.copy_(saved)
        return False

    def _fs_samples(self, sl: "_FastSlot", k: "_FastConsts", prev: Tensor) -> Tensor:
        """Clamped samples (S,U,4) from the static buffers (the reference's prep, on the device)."""
        u = torch.cat((prev, sl.d["a_ref"])).index_select(0, sl.d["idx"])   # _nominal by index
        e = sl.d["noise"].to(sl.dtype) * k.sigma           # cast on the device (castfix)
        if sl.wrench:
            e = e @ k.MinvT
        e[0] = 0.0
        a = u[None] + e
        if sl.bounds is not None:
            a = a.clamp(sl.bounds[0], sl.bounds[1])
        return a

    def _fs_fixed_body(self, sl, k, prev, final: bool, marks: bool = False) -> None:
        """Static buffers -> plan + stats in ``sl.d_out`` (captured as one graph, or run eagerly).
        ``final=False`` (graph warm-up) leaves the warm-start buffer alone."""
        a = self._fs_samples(sl, k, prev)
        if marks:
            self._stage("prep")
        costs = self._rollout_cost(sl.d["xh"], sl.d["ah"], a, sl.d["x_ref"], sl.d["a_ref"], consts=k)
        self._fs_finish(sl, k, prev if final else None, costs, a)
        if marks:
            self._stage("cost")

    def _fs_finish(self, sl, k, prev, costs: Tensor, a_done: Tensor) -> None:
        """Sync-free weighting (module docstring); writes [plan, c_min, c_mean, n_finite] (float64) to
        ``sl.d_out`` and, if ``prev`` is given, the plan into the warm-start buffer unless all costs are
        non-finite."""
        n = int(costs.shape[0])
        finite = torch.isfinite(costs)
        c = torch.where(finite, costs, torch.full_like(costs, float("inf")))
        c_min = c.min()
        nf = finite.sum()
        allf = nf == n
        zero = torch.zeros_like(c)
        mean_m = torch.where(finite, c, zero).sum() / nf
        mean = torch.where(allf, costs.mean(), mean_m)
        lam = k.lam64
        if sl.cost_norm and n > 1:
            d = torch.where(finite, c - mean_m, zero)
            std_m = ((d * d).sum() / (nf - 1)).sqrt()
            sp = torch.where(allf, c.std(), std_m).to(torch.float64)   # Tensor.std when all are finite
            lam = torch.where((nf > 1) & (sp > 0), lam * sp, lam)
        z = -(c - c_min)
        if self.device.type == "cuda":
            z = z * (1.0 / lam).to(z.dtype)    # CUDA's Python-scalar division: times the float64 reciprocal
        else:
            z = z / lam.to(z.dtype)
        w = torch.softmax(z, dim=0)
        u_new = (w[:, None, None] * a_done).sum(0)
        sl.u_dtype = u_new.dtype
        stats = torch.stack((c_min.to(torch.float64), mean.to(torch.float64), nf.to(torch.float64)))
        torch.cat((u_new.reshape(-1).to(torch.float64), stats), out=sl.d_out)
        if prev is not None:
            pv = prev[:sl.U]
            pv.copy_(torch.where(torch.isfinite(c_min), u_new.to(sl.dtype), pv))



def _aligned(n: int) -> int:
    return -(-int(n) // 16) * 16


class _FastSlot:
    """L-53: staging (pinned on CUDA) and static device buffers of one (S, U, H, dtype) shape."""

    def __init__(self, S, U, H, dtype, device, wrench: bool, cost_norm: bool, bounds):
        self.S, self.U, self.H, self.dtype = S, U, H, dtype
        self.wrench, self.cost_norm, self.bounds = wrench, cost_norm, bounds
        self.u_dtype = dtype
        self.graph = None
        cuda = torch.device(device).type == "cuda"
        layout = (("xh", (1, H, 18), dtype), ("ah", (1, H, 4), dtype), ("x_ref", (U, 18), dtype),
                  ("a_ref", (U, 4), dtype), ("noise", (S, U, 4), torch.float64), ("idx", (U,), torch.int64))
        offs, off = {}, 0
        for name, shape, dt in layout:
            nb = math.prod(shape) * torch.empty((), dtype=dt).element_size()
            offs[name] = (off, nb, shape, dt)
            off += _aligned(nb)
        self.host = torch.zeros(off, dtype=torch.uint8, pin_memory=cuda)
        self.dev = torch.zeros(off, dtype=torch.uint8, device=device) if cuda else self.host
        view = lambda buf, o, nb, shape, dt: buf[o:o + nb].view(dt).view(shape)  # noqa: E731
        self.h = {n: view(self.host, *v) for n, v in offs.items()}
        self.d = {n: view(self.dev, *v) for n, v in offs.items()}
        self.noise_np = self.h["noise"].numpy()
        self.idx_np = self.h["idx"].numpy()
        nout = U * 4 + 3
        self.d_out = torch.zeros(nout, dtype=torch.float64, device=device)
        self.h_out = torch.zeros(nout, dtype=torch.float64, pin_memory=True) if cuda else self.d_out


class _FastConsts:
    """L-53: the planner's cost/noise constants for one dtype, built with the reference's expressions."""

    def __init__(self, mp: MPPI, dtype: torch.dtype, vals: tuple):
        cfg, dev = mp.cfg, mp.device
        self.vals, self.dtype, self._mp = vals, dtype, mp
        self.Q = torch.as_tensor(cfg.Q, dtype=dtype, device=dev)
        self.R = torch.as_tensor(cfg.R, dtype=dtype, device=dev)
        self.sigma = torch.as_tensor(cfg.sigma, dtype=dtype, device=dev) * float(cfg.sigma_scale)
        self.MinvT = mp._Minv.to(device=dev, dtype=dtype).T
        self.lam64 = torch.tensor(float(cfg.lam), dtype=torch.float64, device=dev)
        self._qr = {dt: (self.Q.to(dt, copy=True), self.R.to(dt, copy=True))
                    for dt in {dtype, torch.float32}}
        self._MT = {dt: mp._M.to(dtype=dt).T for dt in {dtype, torch.float32}}

    def refresh(self, new: "_FastConsts") -> None:
        for name in ("Q", "R", "sigma", "lam64"):
            getattr(self, name).copy_(getattr(new, name))
        for dt, (q, r) in self._qr.items():
            q.copy_(new._qr[dt][0])
            r.copy_(new._qr[dt][1])
        self.vals = new.vals

    def qr(self, dt: torch.dtype):
        v = self._qr.get(dt)
        return v if v is not None else (self.Q.to(dt), self.R.to(dt))

    def MT(self, dt: torch.dtype) -> Tensor:
        v = self._MT.get(dt)
        return v if v is not None else self._mp._M.to(dtype=dt).T


class _FastGraph:  # pragma: no cover - CUDA only
    """L-53: capture of ``body(final=True)`` (no inputs: it reads the slot's static buffers). The warm-up
    runs ``body(final=False)`` eagerly first (it initialises lazy state; a TensorRT runner gets its eager
    enqueue at this shape before the capture) without touching the warm-start buffer. ``check`` keeps the
    warm-up's output for the planner's first-replay check (``MPPI._fs_verify``)."""

    def __init__(self, body, out: Tensor):
        self.verified, self.check = False, None
        cur = torch.cuda.current_stream()
        s = torch.cuda.Stream()
        s.wait_stream(cur)
        with torch.cuda.stream(s):
            for _ in range(2):
                body(False)
            self.check = out.clone()
        cur.wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            body(True)

    def replay(self) -> None:
        self.graph.replay()


class _GraphedCost:  # pragma: no cover - CUDA only, UNTESTED (no GPU at L-08)
    """CUDA-graph capture of ``fn(*static_inputs)`` for one fixed set of shapes."""

    def __init__(self, fn, example: Sequence[Tensor]):
        self.static_in = [t.detach().clone().contiguous() for t in example]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):  # warm-up outside the graph
                fn(*self.static_in)
        torch.cuda.current_stream().wait_stream(s)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.static_out = fn(*self.static_in)

    def __call__(self, *inputs: Tensor) -> Tensor:
        for dst, src in zip(self.static_in, inputs):
            dst.copy_(src)
        self.graph.replay()
        return self.static_out.clone()


class ExactQuadModel:
    """REFERENCE / TEST USE: the simulator's own equations as a DynamicsModel.

    Not one of the DESIGN §3.3 models (``NominalPhysics`` is L-06's). It wraps
    :class:`QuadSim` with the same ``params``, batched over B, stepping
    ``a_fut[:, j]`` for ``dt`` each. [assume] ``dt_sim`` defaults to 5 ms (10 RK4
    substeps per 50 ms step) instead of the plant's 1 ms, to keep MPPI tests fast;
    the motor lag is solved exactly either way. [assume] The motor thrust state (not
    in x) is estimated by running the first-order lag over ``a_hist`` from hover; with
    held commands this matches the plant to ``exp(-H dt / tau)``.
    """

    name = "exact"

    def __init__(self, params: QuadParams, dt: float = MODEL_DT, dt_sim: float = 5e-3, device="cpu"):
        self.params = params
        self.dt = float(dt)
        self.sim = QuadSim(params, device=device, dt_sim=dt_sim)
        self.action_bounds = (params.a_min, params.a_max)

    def rollout(self, x_hist: Tensor, a_hist: Tensor, a_fut: Tensor) -> Tensor:
        B, U = a_fut.shape[0], a_fut.shape[1]
        sim = self.sim
        sim.reset(x_hist[:, -1])
        e = torch.exp(-self.dt / sim.motor_tau)          # (P,1)
        f = sim.motor_thrust
        for k in range(a_hist.shape[1]):
            ak = sim.clamp_action(a_hist[:, k])
            f = ak + (f - ak) * e
        sim.motor_thrust = f
        out = []
        for j in range(U):
            out.append(sim.step(a_fut[:, j], self.dt))
        return torch.stack(out, 1)

    def cost_per_rollout_step(self) -> dict:
        n = int(round(self.dt / self.sim.dt_sim))
        # [assume] rough: ~4 derivative evaluations of ~250 flops per RK4 substep.
        return {"flops": n * 4 * 250, "params": 0, "substeps": n}
