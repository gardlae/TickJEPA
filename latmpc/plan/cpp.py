"""Thin Python wrapper over the C++ MPPI core ``latmpc_cpp`` (L-10fa, L-10fb; D-026 b step 1).

:class:`CppMPPI` has the signature and return of :meth:`latmpc.plan.mppi.MPPI.plan` (reference path,
``fast_step`` off): ``plan(x_hist, a_hist, ref_window, deadline_s=None, policy=None) -> (actions (U,4)
tensor, PlanInfo)``, for Fixed-type and Anytime budgets. The step runs in C++ (``cpp/src/mppi.cpp``); the
standard-normal draws come from :func:`latmpc.plan.mppi.draw_noise` with the same ``(cfg.seed, call)``
seeding, so the C++ and Python planners see paired noise. Inputs are parsed by ``MPPI._parse`` (same
reference-window rules).

Anytime (L-10fb, DESIGN §3.4): the C++ core rolls out ``cfg.chunk`` samples at a time and, before each
chunk after the first, stops when ``deadline_s`` minus the time since ``t_start`` (the wrapper passes the
Python-side time already spent) is less than the EWMA of one full chunk's cost. As in MPPI, that EWMA is
kept per horizon ``U`` in ``chunk_cost_s`` (seconds, alpha 0.3, full chunks only; ``reset`` keeps it), and
``deadline_s=None`` runs every chunk. After each call ``last_chunk_s`` holds the measured time of each
chunk and ``last_costs`` the rollout cost of each finished sample (extra attributes; PlanInfo is the
DESIGN §3.4 list). ``stop_after_chunks`` (default None) is a TEST hook: an int caps the chunks of an
Anytime call, which gives a deterministic early stop for the parity tests; the time rule still runs.

Supported models: :class:`~latmpc.plan.mppi.ExactQuadModel` and subclasses that keep its ``rollout``
(``NominalPhysics``) with ONE parameter set; they become a C++ ``NominalPhysics`` Rollout with the same
params, ``dt`` and ``dt_sim``. Learned models need the C++ TensorRT runner (L-10g).

[assume] The C++ core works in float64; inputs of another dtype are converted, and the plan is returned in
the input dtype. CPU only (``device="cpu"``); ``use_cuda_graphs`` and ``fast_step`` are accepted and have no
effect (the C++ step has no host-side staging to save). PlanInfo.t_start/t_end are ``time.perf_counter()``.

Finding the module: a normal import first, then ``cpp/`` (``setup.py build_ext --inplace``) and
``cpp/build/`` (CMake) under ``experiments/latent-mpc``. ``latmpc_cpp`` is None when it is not built, or
when it is stale: its ``SOURCE_HASH`` differs from the hash of the checkout's ``cpp/src`` and
``cpp/include`` (``cpp/source_hash.py``); ``UNAVAILABLE_REASON`` then says why (with a warning).
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.util
import math
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import Tensor

from latmpc.plan.mppi import MPPI, ExactQuadModel, MPPIConfig, PlanInfo, draw_noise
from latmpc.plan.sched import BudgetPolicy, Fixed
from latmpc.sim.quad import load_nominal

CPP_DIR = Path(__file__).resolve().parents[2] / "cpp"


UNAVAILABLE_REASON: str | None = None


def checkout_source_hash() -> str | None:
    """Hash of the C++ sources in this checkout (``cpp/source_hash.py``), None without them."""
    f = CPP_DIR / "source_hash.py"
    if not f.is_file() or not (CPP_DIR / "src").is_dir():
        return None
    spec = importlib.util.spec_from_file_location("_latmpc_cpp_source_hash", f)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.source_hash(CPP_DIR)


def _import_cpp():
    global UNAVAILABLE_REASON
    mod = None
    try:
        mod = importlib.import_module("latmpc_cpp")
    except ImportError:
        for d in (CPP_DIR, CPP_DIR / "build"):
            if d.is_dir() and str(d) not in sys.path:
                sys.path.append(str(d))
        try:
            mod = importlib.import_module("latmpc_cpp")
        except ImportError:
            UNAVAILABLE_REASON = "latmpc_cpp not built (see experiments/latent-mpc/cpp/README.md)"
            return None
    want = checkout_source_hash()
    got = getattr(mod, "SOURCE_HASH", None)
    if want is not None and got != want:
        UNAVAILABLE_REASON = (f"latmpc_cpp at {getattr(mod, '__file__', '?')} is stale: built from sources "
                              f"{str(got)[:12]}, checkout has {want[:12]}; rebuild (cpp/README.md)")
        warnings.warn(UNAVAILABLE_REASON)
        return None
    return mod


latmpc_cpp = _import_cpp()


def available() -> bool:
    return latmpc_cpp is not None


def cpp_rollout_model(model) -> "object":
    """The C++ NominalPhysics Rollout equivalent to an ExactQuadModel-family ``model`` (one param set)."""
    if latmpc_cpp is None:
        raise ImportError(UNAVAILABLE_REASON or "latmpc_cpp is not available")
    plain = isinstance(model, ExactQuadModel) and (
        type(model).rollout is ExactQuadModel.rollout or _is_plain_nominal(model))
    if not plain:
        raise TypeError(f"CppMPPI supports ExactQuadModel / NominalPhysics only, got {type(model).__name__}")
    if model.sim.n_params is not None:
        raise TypeError("CppMPPI supports one parameter set (got a per-env QuadSim)")
    p = model.params
    bounds = getattr(model, "action_bounds", None)
    if bounds is None or (float(bounds[0]), float(bounds[1])) != (float(p.a_min), float(p.a_max)):
        # the C++ Rollout clamps to params.a_min/a_max; the Python planner clamps to model.action_bounds
        raise ValueError(f"model.action_bounds {bounds} != (params.a_min, params.a_max) "
                         f"{(float(p.a_min), float(p.a_max))}")
    return latmpc_cpp.NominalPhysics(
        mass=float(p.mass), inertia=[float(v) for v in p.inertia], arm=float(p.arm), km=float(p.km),
        motor_tau=float(p.motor_tau), drag=[float(v) for v in p.drag], a_min=float(p.a_min),
        a_max=float(p.a_max), dt=float(model.dt), dt_sim=float(model.sim.dt_sim))


def _is_plain_nominal(model) -> bool:
    """NominalPhysics overrides rollout only to add no_grad; NominalMhatPhysics changes the physics."""
    try:
        from latmpc.models.baselines import NominalMhatPhysics, NominalPhysics
    except Exception:  # pragma: no cover - baselines import failure
        return False
    return type(model) is NominalPhysics and not isinstance(model, NominalMhatPhysics)


class CppMPPI:
    """MPPI with the step in C++ (Fixed and Anytime). Mirrors :class:`latmpc.plan.mppi.MPPI` (module docstring)."""

    def __init__(self, model, cfg: MPPIConfig, device="cpu"):
        if latmpc_cpp is None:
            raise ImportError(UNAVAILABLE_REASON or "latmpc_cpp is not available")
        if torch.device(device).type != "cpu":
            raise ValueError("CppMPPI runs on the CPU (the CUDA path is L-10g)")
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
        self.device = torch.device("cpu")
        nom = load_nominal()                      # the Python planner's mixer uses the nominal arm and km
        self._mix = (float(nom.arm), float(nom.km))
        self._core = latmpc_cpp.MPPICore(cpp_rollout_model(model))
        self.chunk_cost_s: dict[int, float] = {}   # EWMA of one full chunk, per U (as MPPI; reset keeps it)
        self.last_chunk_s: list[float] = []         # measured time of each chunk of the last call [s]
        self.last_costs: np.ndarray | None = None   # rollout cost of each finished sample of the last call
        self.stop_after_chunks: int | None = None   # TEST hook: cap on the chunks of an Anytime call
        self.reset()

    # same attributes as MPPI where the loop touches them
    @property
    def shift_steps(self) -> int:
        return int(self._core.shift_steps)

    @shift_steps.setter
    def shift_steps(self, v) -> None:
        self._core.shift_steps = int(v)

    @property
    def _u_prev(self) -> Tensor | None:
        w = self._core.warm_start()
        return None if w is None else torch.from_numpy(w)

    @_u_prev.setter
    def _u_prev(self, u) -> None:              # latmpc.runtime.loop.seed_hover_warm_start sets it
        if u is None:
            self._core.reset_warm_start()
        else:
            self._core.set_warm_start(np.ascontiguousarray(torch.as_tensor(u).detach().cpu().double().numpy()))

    def reset(self, seed: int | None = None) -> None:
        """Clear the warm start and the call counter (the timing EWMA is kept; as MPPI.reset)."""
        if seed is not None:
            self.cfg = dataclasses.replace(self.cfg, seed=int(seed))
        self._core.reset_warm_start()
        self._calls = 0

    def _as(self, a, dtype=None) -> Tensor:     # used by MPPI._parse
        return torch.as_tensor(a, device=self.device, dtype=dtype)

    def _sync_params(self) -> None:
        cfg = self.cfg
        self._core.set_params(lam=float(cfg.lam), sigma=[float(v) for v in cfg.sigma],
                              Q=[float(v) for v in cfg.Q], R=[float(v) for v in cfg.R],
                              wrench=cfg.noise_space == "wrench", cost_norm=bool(cfg.cost_norm),
                              sigma_scale=float(cfg.sigma_scale), mix_arm=self._mix[0], mix_km=self._mix[1])

    @torch.no_grad()
    def plan(self, x_hist, a_hist, ref_window, deadline_s: float | None = None,
             policy: BudgetPolicy | None = None) -> tuple[Tensor, PlanInfo]:
        t_start = time.perf_counter()
        cfg = self.cfg
        if policy is None:
            policy = Fixed(cfg.S, cfg.U)
        S, U, anytime = policy.budget(cfg)
        S, U = int(S), int(U)
        xh, ah, x_ref, a_ref, has_aref = MPPI._parse(self, x_hist, a_hist, ref_window, U)
        dtype = xh.dtype
        self._sync_params()
        f64 = lambda t: np.ascontiguousarray(t.detach().to(torch.float64).numpy())   # noqa: E731
        z = draw_noise(cfg.seed, self._calls, S, U).numpy()
        self._calls += 1
        args = (f64(xh[0]), f64(ah[0]), f64(x_ref), f64(a_ref) if has_aref else None, z)
        if not anytime:
            u, st = self._core.plan(*args)
        else:
            cap = self.stop_after_chunks
            if cap is not None and int(cap) < 1:
                raise ValueError("stop_after_chunks must be None or >= 1")
            u, st = self._core.plan_anytime(
                *args, chunk=int(cfg.chunk), deadline_s=None if deadline_s is None else float(deadline_s),
                elapsed0_s=time.perf_counter() - t_start, est=self.chunk_cost_s.get(U),
                max_chunks=0 if cap is None else int(cap))
            if st["est"] is not None:
                self.chunk_cost_s[U] = float(st["est"])
        self.last_chunk_s = [float(v) for v in st["chunk_s"]]
        self.last_costs = np.asarray(st["costs"])
        t_end = time.perf_counter()
        met = True if deadline_s is None else (t_end - t_start) <= deadline_s
        info = PlanInfo(S_used=int(st["S_used"]), U_used=int(st["U_used"]), chunks_done=int(st["chunks_done"]),
                        t_start=t_start, t_end=t_end, deadline_met=bool(met), cost_min=float(st["cost_min"]),
                        cost_mean=float(st["cost_mean"]) if math.isfinite(st["cost_mean"]) else float("nan"))
        return torch.from_numpy(u).to(dtype), info


__all__ = ["CppMPPI", "available", "cpp_rollout_model", "checkout_source_hash", "latmpc_cpp", "CPP_DIR",
           "UNAVAILABLE_REASON"]
