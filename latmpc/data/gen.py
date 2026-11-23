"""Training-data generator: ``generate(cfg) -> HDF5 file + sidecar`` (DESIGN §2, §3.2, §4, §5.4).

Each episode: one Table I vehicle (``QuadSim.randomize``), one GP reference
(``gp_reference``), a perturbed start, and a tracking controller: the SE(3)
geometric controller (:mod:`latmpc.ctrl.geometric`) for a fraction ``1 - p_mppi``
of the episodes, MPPI (``latmpc.plan.MPPI`` over ``ExactQuadModel``) for ``p_mppi``
(DESIGN §5.4). By default the MPPI expert is built from the NOMINAL platform, not
the episode's; with ``mppi_expert = "true_params"`` (D-020 a, used by
``configs/data_5k.yaml``) it is built from the episode's own parameters and its flat reference
follows the same parameters (see the L-04b additions below).
The plant is simulated at ``dt_sim`` (1 ms, RK4), logged at every control tick
and resampled to the model step ``dt`` = 0.05 s.

HDF5 layout (DESIGN §3.2; float64)::

    /episodes/<k:05d>/t (T,) x (T,18) a (T,4) x_ref (T,18)   attrs: params, controller, seeds, ...
    /meta    attrs: config_yaml, config_hash, git_commit, dirty, seed, generator_version, run_id, ...
    /splits/train|val|test  (n,) int64 episode indices, disjoint, 80/10/10 by episode

Sidecar ``<file>.json`` beside the ``.h5``: config, hash, commit, run id, counts,
splits, excitation statistics, wall time and the file's sha256.

Time alignment (the same as ``latmpc.plan.mppi`` and ``latmpc.data.dataset``):
``x[k]`` is the state at ``t[k] = k dt``; ``a[k]`` is the action applied over
``[t[k], t[k+1])``, so ``x[k+1]`` results from ``x[k]`` and ``a[k]``.

L-04b additions (all opt-in; configs without them reproduce the L-04.1 datasets)
-------------------------------------------------------------------------------
* ``mppi_expert = "true_params"`` (D-020 a): the MPPI episodes plan with an
  ``ExactQuadModel`` built from THE EPISODE'S randomised parameters and the flat
  reference for those parameters (a privileged expert). This DEVIATES from SkyJEPA's
  nominal-model NMPC + MPPI (the paper's data come from a tracker that does not see
  the randomised parameters): a model trained on this data sees sampling-based action
  statistics without divergence (nominal MPPI diverged in 17 of 30 episodes in the
  smoke run), at the price of fidelity to the paper's L3 comparison (state it in the
  paper's Limitations). ``"nominal"`` (default) keeps the L-04.1 behaviour. The
  expert's MPPI settings must be pinned in the config (``noise_space: motor``,
  ``lam: 100``, ``cost_norm: false``, ``S``, ``U``): the planner defaults change with
  other work packages and generation must not follow them (``noise_space=wrench`` at
  lam = 100 tracks badly).
* ``inertia_triangle = true`` (D-024 b): randomised inertia is rejected and resampled
  until Ixx+Iyy >= Izz and permutations hold (:meth:`QuadSim.randomize`); the
  rejected fraction is logged (sidecar ``inertia``, episode attr ``inertia_rejected``).
* ``--shard i/n`` (0-based i): episodes with ``k % n == i`` only. Every per-episode
  quantity is seeded by ``(seed, k, stream)`` and the controller assignment and
  splits are computed over the full ``n_episodes``, so episode k is the same whether
  or not the run is sharded (geometric batches are batched torch ops; the test
  checks the equality). Each shard writes its own h5 (``-s<i>of<n>``), sidecar and
  manifest row; ``latmpc.data.merge`` concatenates them and recomputes the splits.
  Correction (2026-11-14): on x86 CPUs (MKL) this held only for batches of two or more
  vehicles. A geometric batch of one vehicle rounded QuadSim's mixer product differently
  (last bit, up to 1.6e-15 in ``x`` over 2 s), which failed the test on the laptop and
  passed on the Orin. A lone vehicle is now simulated beside a copy of itself
  (:func:`_run_geometric`). No data_5k shard (2026-11-09: 256-vehicle batches, last ones
  74 to 112) and no smoke set (one batch of 70) had a one-vehicle batch, so generating
  them is unchanged.
* The calibrated reference amplitudes are a named set, ``refgen.CALIBRATED_KERNELS``,
  written out in ``configs/data_5k.yaml`` (a test keeps the two equal).

Choices where DESIGN is silent, each [assume]
---------------------------------------------
* [assume] Control rate ``ctrl_dt`` = 10 ms (DESIGN §1's 100 Hz loop) for the
  geometric controller; the command is held between ticks. MPPI replans every
  ``mppi_replan_steps`` model steps (default 1, i.e. 20 Hz) and its action is held
  for the whole model step.
* [assume] Resampling to ``dt``: states and references by a natural cubic spline
  through the tick log (:func:`cubic_spline_resample`), then R re-orthonormalised
  (SVD). The grid points coincide with ticks, so the spline reproduces the logged
  values there (to rounding); the code path exists for irregular logs. Actions:
  ``action_resample = "mean"`` (default) stores the mean of the held tick commands
  over ``[t[k], t[k+1])``. This is an approximation (the plant is nonlinear with
  motor lag, and geometric commands vary within a step; MPPI commands are held); a
  cubic spline through a piecewise-constant signal would invent values.
  ``"spline"`` is available for comparison.
* [assume] Stored actions are the clamped commands the plant receives.
* [assume] The geometric controller uses the episode's TRUE parameters (privileged
  expert); by default MPPI uses the nominal model and the nominal flat reference
  (``x_ref``, ``a_ref`` from ``gp_reference(..., params=nominal)``); with
  ``mppi_expert = "true_params"`` both come from the episode's parameters. The stored ``x_ref`` is the
  flat reference for the episode's own parameters (same GP path, same seed).
* [assume] Start state: the reference start plus uniform perturbations
  (position ``±x0_pos`` m, velocity ``±x0_vel`` m/s, tilt about a random horizontal
  axis of ``U(0, x0_tilt_deg)``, body rate ``±x0_rate`` rad/s). Motors start at
  hover thrust (QuadSim default).
* [assume] MPPI history before t = 0 is padded with the start state and the expert
  model's hover thrust (nominal by default).
* [assume] Divergence and tumble guards: an episode whose tilt exceeds ``max_tilt_deg``
  (off by default; 60 deg in the new data configs; added 2026-11-09 because the 5 m guard
  missed tumbles) is treated like
  one whose position error to the reference
  exceeds ``max_pos_err`` (or becomes non-finite) is truncated before that grid
  sample and flagged ``diverged``; ``T`` then varies per episode.
* Seeds: per episode and per source of randomness, ``SeedSequence([seed, k, stream])``
  (streams: params, reference, start state, MPPI noise). Controller assignment
  (exactly ``round(p_mppi * n)`` MPPI episodes) and the split use
  ``SeedSequence([seed, stream])`` permutations. No global RNG state is read.
* [assume] Geometric episodes are simulated in batches of ``geo_batch`` vehicles (a
  one-vehicle batch beside a copy of itself, see the sharding correction above).
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import h5py
import numpy as np
import torch
import yaml

from latmpc import crash as _crash
from latmpc import manifest as mf
from latmpc.config import BaseConfig, config_hash, load_yaml, to_dict
from latmpc.ctrl.geometric import GeoGains, GeometricController
from latmpc.plan.mppi import MPPI, ExactQuadModel, MPPIConfig
from latmpc.sim.quad import DEFAULT_RANGES, G, QuadParams, QuadSim, load_nominal
from latmpc.sim.refgen import DEFAULT_KERNELS, gp_reference
from latmpc.utils import mat_to_vec9, orthonormalise, so3_exp, vec9_to_mat

GENERATOR_VERSION = "L-04.2"
EXPERIMENT_DIR = mf.EXPERIMENT_DIR
DEFAULT_OUT_DIR = EXPERIMENT_DIR / "runs" / "data"
SPLITS = ("train", "val", "test")

# Seed streams (fixed ids: adding a stream never changes the others).
_S_PARAMS, _S_REF, _S_X0, _S_MPPI = 0, 1, 2, 3
_S_ASSIGN, _S_SPLIT = 100, 101


def _default_ranges() -> dict:
    return {k: list(v) for k, v in DEFAULT_RANGES.items()}


def _default_kernels() -> dict:
    return {ax: [list(k) for k in ks] for ax, ks in DEFAULT_KERNELS.items()}


def _default_mppi() -> MPPIConfig:
    # [assume] lam = 100 (L-08 finding: the DESIGN default 1e-4 acts as an argmin and
    # tracks poorly), S = 256 for CPU cost; CUDA graphs off (CPU generation).
    # Pinned (review 2026-11-09): L-08b made U = 15, cost_norm = True the planner defaults; the
    # data expert keeps its L-04 meaning (lam = 100 in raw cost units, per-motor noise, U = 20).
    return MPPIConfig(S=256, U=20, lam=100.0, use_cuda_graphs=False, noise_space="motor",
                      cost_norm=False, sigma_scale=1.0)


@dataclasses.dataclass
class DataGenConfig(BaseConfig):
    name: str = "data"
    seed: int = 0
    n_episodes: int = 100
    episode_s: float = 10.0          # [assume] episode length
    dt: float = 0.05                 # model step (DESIGN §1)
    dt_sim: float = 1e-3             # plant RK4 step (DESIGN §1)
    ctrl_dt: float = 0.01            # [assume] geometric control period (100 Hz)
    p_mppi: float = 0.3              # DESIGN §5.4
    platform: str = "configs/platform_nominal.yaml"   # relative to experiments/latent-mpc
    ranges: dict = dataclasses.field(default_factory=_default_ranges)    # Table I
    kernels: dict = dataclasses.field(default_factory=_default_kernels)  # refgen defaults
    x0_pos: float = 0.3              # [assume] m, uniform +-
    x0_vel: float = 0.3              # [assume] m/s, uniform +-
    x0_tilt_deg: float = 15.0        # [assume] deg, U(0, .) about a random horizontal axis
    x0_rate: float = 0.5             # [assume] rad/s, uniform +-
    gains: GeoGains = dataclasses.field(default_factory=GeoGains)
    mppi: MPPIConfig = dataclasses.field(default_factory=_default_mppi)
    mppi_H: int = 10                 # history passed to the MPPI model (DESIGN §3.2 H)
    mppi_model_dt_sim: float = 0.01  # [assume] ExactQuadModel substep (CPU cost)
    mppi_replan_steps: int = 1       # [assume] replan every model step (20 Hz)
    max_pos_err: float = 5.0         # [assume] m, divergence guard
    max_tilt_deg: float = 180.0      # [assume] deg, tumble guard; OFF by default so old configs reproduce,
                                     # 60 in data_5k / data_smoke2 (review 2026-11-09: the 5 m guard misses tumbles)
    split_fracs: tuple = (0.8, 0.1, 0.1)
    action_resample: str = "mean"    # [assume] "mean" | "spline"
    geo_batch: int = 256             # [assume] vehicles per batched geometric sim
    mppi_expert: str = "nominal"     # L-04b: "nominal" (L-04.1) | "true_params" (D-020 a)
    inertia_triangle: bool = False   # L-04b: D-024 b reject-and-resample

    def validate(self) -> None:
        spd = self.dt / self.ctrl_dt
        if abs(spd - round(spd)) > 1e-9 or round(spd) < 1:
            raise ValueError("dt must be a whole number of ctrl_dt")
        n = self.episode_s / self.dt
        if abs(n - round(n)) > 1e-9 or round(n) < 2:
            raise ValueError("episode_s must be a whole number (>= 2) of dt")
        if not 0.0 <= self.p_mppi <= 1.0:
            raise ValueError("p_mppi must be in [0, 1]")
        if len(self.split_fracs) != 3 or abs(sum(self.split_fracs) - 1.0) > 1e-9:
            raise ValueError("split_fracs must be 3 numbers summing to 1")
        if self.action_resample not in ("mean", "spline"):
            raise ValueError("action_resample must be 'mean' or 'spline'")
        if self.mppi_expert not in ("nominal", "true_params"):
            raise ValueError("mppi_expert must be 'nominal' or 'true_params'")
        if self.n_episodes < 1:
            raise ValueError("n_episodes must be >= 1")


# --------------------------------------------------------------------------- helpers


def derive_seed(*keys: int) -> int:
    """Deterministic 32-bit seed from integer keys (numpy SeedSequence)."""
    return int(np.random.SeedSequence([int(k) for k in keys]).generate_state(1, np.uint32)[0])


def _rng(*keys: int) -> np.random.Generator:
    return np.random.Generator(np.random.PCG64(np.random.SeedSequence([int(k) for k in keys])))


def assign_controllers(n: int, p_mppi: float, seed: int) -> np.ndarray:
    """Bool (n,): True for the exactly round(p_mppi * n) MPPI episodes."""
    is_mppi = np.zeros(n, dtype=bool)
    is_mppi[_rng(seed, _S_ASSIGN).permutation(n)[:int(round(p_mppi * n))]] = True
    return is_mppi


def make_splits(n: int, fracs: Sequence[float], seed: int) -> dict[str, np.ndarray]:
    """Disjoint, sorted episode-index arrays by episode (never by window)."""
    perm = _rng(seed, _S_SPLIT).permutation(n)
    n_tr = int(round(fracs[0] * n))
    n_va = int(round(fracs[1] * n))
    n_tr = min(n_tr, n)
    n_va = min(n_va, n - n_tr)
    parts = (perm[:n_tr], perm[n_tr:n_tr + n_va], perm[n_tr + n_va:])
    return {s: np.sort(p).astype(np.int64) for s, p in zip(SPLITS, parts)}


def cubic_spline_resample(t_src: np.ndarray, y: np.ndarray, t_dst: np.ndarray) -> np.ndarray:
    """Natural cubic spline through ``(t_src, y)`` (N, D), evaluated at ``t_dst`` (M,) -> (M, D)."""
    t = np.asarray(t_src, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    n = t.shape[0]
    if n < 3:
        raise ValueError("need at least 3 knots")
    h = np.diff(t)
    if np.any(h <= 0):
        raise ValueError("t_src must be strictly increasing")
    # Second derivatives M (natural: M_0 = M_{n-1} = 0) via the Thomas algorithm.
    rhs = 6.0 * ((y[2:] - y[1:-1]) / h[1:, None] - (y[1:-1] - y[:-2]) / h[:-1, None])
    diag = 2.0 * (h[:-1] + h[1:])
    off = h[1:-1]
    m = n - 2
    c = np.zeros(m)
    d = np.zeros_like(rhs)
    c[0] = off[0] / diag[0] if m > 1 else 0.0
    d[0] = rhs[0] / diag[0]
    for i in range(1, m):
        den = diag[i] - off[i - 1] * c[i - 1]
        c[i] = off[i] / den if i < m - 1 else 0.0
        d[i] = (rhs[i] - off[i - 1] * d[i - 1]) / den
    M = np.zeros_like(y)
    M[m] = d[m - 1]
    for i in range(m - 2, -1, -1):
        d[i] = d[i] - c[i] * d[i + 1]
    M[1:-1] = d
    td = np.asarray(t_dst, dtype=np.float64)
    j = np.clip(np.searchsorted(t, td, side="right") - 1, 0, n - 2)
    hj = h[j][:, None]
    A = (t[j + 1][:, None] - td[:, None]) / hj
    Bc = (td[:, None] - t[j][:, None]) / hj
    return (A * y[j] + Bc * y[j + 1]
            + ((A ** 3 - A) * M[j] + (Bc ** 3 - Bc) * M[j + 1]) * hj * hj / 6.0)


def _resample_states(t_src, X: np.ndarray, t_dst) -> np.ndarray:
    out = cubic_spline_resample(t_src, X, t_dst)
    R = orthonormalise(torch.as_tensor(out[:, 6:15]).reshape(-1, 3, 3))
    out[:, 6:15] = R.reshape(-1, 9).numpy()
    return out


def _perturbed_start(x_ref0: np.ndarray, cfg: DataGenConfig, seed_k: int) -> np.ndarray:
    rng = np.random.Generator(np.random.PCG64(seed_k))
    x0 = x_ref0.copy()
    x0[0:3] += rng.uniform(-cfg.x0_pos, cfg.x0_pos, 3)
    x0[3:6] += rng.uniform(-cfg.x0_vel, cfg.x0_vel, 3)
    phi = rng.uniform(0.0, 2.0 * math.pi)
    tilt = math.radians(rng.uniform(0.0, cfg.x0_tilt_deg))
    rv = torch.tensor([math.cos(phi) * tilt, math.sin(phi) * tilt, 0.0], dtype=torch.float64)
    R0 = so3_exp(rv) @ torch.as_tensor(x_ref0[6:15]).reshape(3, 3)
    x0[6:15] = mat_to_vec9(R0).numpy()
    x0[15:18] += rng.uniform(-cfg.x0_rate, cfg.x0_rate, 3)
    return x0


@dataclasses.dataclass
class _Episode:
    k: int
    params: QuadParams
    ref_seed: int
    x0_seed: int
    mppi_seed: int
    controller: str
    ref: Any = None          # RefTraj at ctrl_dt
    x_tick: np.ndarray | None = None   # (N+1,18)
    a_tick: np.ndarray | None = None   # (N,4)
    inertia_rejected: int = 0


def _platform(cfg: DataGenConfig) -> QuadParams:
    p = Path(cfg.platform)
    return load_nominal(p if p.is_absolute() else EXPERIMENT_DIR / p)


# --------------------------------------------------------------------------- simulation


def _run_geometric(eps: list[_Episode], cfg: DataGenConfig, n_ticks: int) -> None:
    # A lone vehicle is simulated beside a copy of itself (2026-11-14). In MKL builds of torch
    # (the x86 CPU wheels) torch.mm is MKL's dgemm, which sums each 4-term row of QuadSim's mixer
    # product (f @ _mix_T) as (p0+p2)+(p1+p3) for two or more rows but left to right for one row,
    # so a shard whose geometric batch held one vehicle differed from the unsharded run in the
    # last bit (test_data.TestL04b). Batches of 2..2000 rows all rounded alike on the laptop.
    run = eps * 2 if len(eps) == 1 else eps
    params = [e.params for e in run]
    sim = QuadSim(params, dt_sim=cfg.dt_sim)
    ctrl = GeometricController(params, cfg.gains)
    Xr = torch.as_tensor(np.stack([e.ref.x_ref for e in run]))
    Ar = torch.as_tensor(np.stack([e.ref.a for e in run]))
    Wr = torch.as_tensor(np.stack([e.ref.omega_dot for e in run]))
    x0 = np.stack([_perturbed_start(e.ref.x_ref[0], cfg, e.x0_seed) for e in run])
    x = sim.reset(torch.as_tensor(x0))
    xs, acts = [x], []
    for k in range(n_ticks):
        a = sim.clamp_action(ctrl(x, Xr[:, k], Ar[:, k], Wr[:, k]))
        x = sim.step(a, cfg.ctrl_dt)
        xs.append(x)
        acts.append(a)
    X = torch.stack(xs, 1).numpy()
    A = torch.stack(acts, 1).numpy()
    for i, e in enumerate(eps):
        e.x_tick, e.a_tick = X[i], A[i]


def expert_params(e: _Episode, nominal: QuadParams, cfg: DataGenConfig) -> QuadParams:
    """Parameters the MPPI expert plans with: the episode's own for ``true_params``."""
    return e.params if cfg.mppi_expert == "true_params" else nominal


def _run_mppi(e: _Episode, cfg: DataGenConfig, nominal: QuadParams, n_ticks: int,
              spd: int, T_ext: int) -> None:
    sim = QuadSim(e.params, dt_sim=cfg.dt_sim)
    mcfg = dataclasses.replace(cfg.mppi, seed=e.mppi_seed)
    mp = expert_params(e, nominal, cfg)          # nominal, or the episode's own (D-020 a)
    planner = MPPI(ExactQuadModel(mp, dt=cfg.dt, dt_sim=cfg.mppi_model_dt_sim), mcfg)
    planner.shift_steps = int(cfg.mppi_replan_steps)
    # Flat reference for the model's parameters on the model grid (same GP path: same
    # seed and kernels).
    nref = gp_reference(e.ref_seed, T_ext, cfg.kernels, params=mp, dt=cfg.dt)
    x = sim.reset(torch.as_tensor(_perturbed_start(e.ref.x_ref[0], cfg, e.x0_seed))[None])
    H = int(cfg.mppi_H)
    hover = torch.full((4,), mp.hover_thrust(), dtype=torch.float64)
    x_grid = [x[0]] * H
    a_grid = [hover] * H
    xs, acts = [x[0]], []
    plan, j = None, 0
    U = int(cfg.mppi.U)
    for i in range(n_ticks // spd):
        if plan is None or j >= int(cfg.mppi_replan_steps) or j >= plan.shape[0]:
            plan, _ = planner.plan(torch.stack(x_grid[-H:]), torch.stack(a_grid[-H:]),
                                   {"x_ref": nref.x_ref[i + 1:i + 1 + U],
                                    "a_ref": nref.a_ref[i + 1:i + 1 + U]})
            j = 0
        a = sim.clamp_action(plan[j][None])[0]
        j += 1
        for _ in range(spd):
            x = sim.step(a, cfg.ctrl_dt)
            xs.append(x[0])
            acts.append(a)
        x_grid.append(x[0])
        a_grid.append(a)
    e.x_tick = torch.stack(xs).numpy()
    e.a_tick = torch.stack(acts).numpy()


def _finish(e: _Episode, cfg: DataGenConfig, T: int, spd: int) -> dict[str, Any]:
    n_ticks = e.a_tick.shape[0]
    t_tick = cfg.ctrl_dt * np.arange(n_ticks + 1, dtype=np.float64)
    t = cfg.dt * np.arange(T, dtype=np.float64)
    x = _resample_states(t_tick, e.x_tick, t)
    x_ref = _resample_states(t_tick, e.ref.x_ref[:n_ticks + 1], t)
    if cfg.action_resample == "mean":
        a = e.a_tick[:T * spd].reshape(T, spd, 4).mean(1)
    else:
        a = cubic_spline_resample(t_tick[:-1], e.a_tick, t)
    bad = _crash.breaches(x, x_ref, cfg.max_pos_err, cfg.max_tilt_deg)["bad"]   # the L-37 rule, cfg thresholds
    diverged = bool(bad.any())
    T_k = int(np.argmax(bad)) if diverged else T
    return {"t": t[:T_k], "x": x[:T_k], "a": a[:T_k], "x_ref": x_ref[:T_k], "diverged": diverged}


# --------------------------------------------------------------------------- statistics


def excitation_stats(eps: Sequence[dict], dt: float, skip_s: float = 0.0) -> dict[str, float]:
    """Max |a| (finite-difference of logged v), max |w|, motor and collective thrust range, max tilt."""
    k0 = int(round(skip_s / dt))
    acc, om, amin, amax, fmin, fmax, tilt = [], [], [], [], [], [], []
    for d in eps:
        x, a = d["x"][k0:], d["a"][k0:]
        if x.shape[0] < 2:
            continue
        acc.append(np.linalg.norm(np.diff(x[:, 3:6], axis=0) / dt, axis=-1).max())
        om.append(np.abs(x[:, 15:18]).max())
        amin.append(a.min()); amax.append(a.max())
        F = a.sum(-1)
        fmin.append(F.min()); fmax.append(F.max())
        tilt.append(np.degrees(np.arccos(np.clip(x[:, 14], -1, 1))).max())  # R[2,2]
    if not acc:
        return {}
    return {"max_acc_norm": float(max(acc)), "median_ep_max_acc_norm": float(np.median(acc)),
            "max_abs_omega": float(max(om)), "median_ep_max_abs_omega": float(np.median(om)),
            "motor_thrust_min": float(min(amin)), "motor_thrust_max": float(max(amax)),
            "collective_min": float(min(fmin)), "collective_max": float(max(fmax)),
            "max_tilt_deg": float(max(tilt))}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- entry point


def parse_shard(text: str) -> tuple[int, int]:
    """``"i/n"`` -> (i, n), 0-based, 0 <= i < n."""
    try:
        i, n = (int(v) for v in text.split("/"))
    except ValueError:
        raise ValueError(f"--shard must look like i/n, got {text!r}") from None
    if n < 1 or not 0 <= i < n:
        raise ValueError(f"--shard i/n needs 0 <= i < n, got {text!r}")
    return i, n


def generate(cfg: DataGenConfig, out_path: str | Path | None = None, *,
             manifest_path: str | Path = mf.DEFAULT_MANIFEST, verbose: bool = False,
             shard: tuple[int, int] | None = None) -> Path:
    """Build the dataset; write ``<out>.h5`` and ``<out>.json``; append one ``data`` manifest row.

    ``shard=(i, n)`` generates only episodes ``k % n == i`` (see the module docstring);
    ``/splits`` then holds the splits of the FULL ``n_episodes``.

    Returns the HDF5 path. ``out_path`` defaults to
    ``runs/data/<name>-<config hash>-<run id>.h5`` (ignored by Git).

    ``git_commit``/``dirty`` in ``/meta``, the sidecar and the manifest row are taken when
    the run starts; if HEAD moves before the row is written, its notes get ``git_moved=``.
    """
    cfg.validate()
    t_wall = time.perf_counter()
    commit, dirty = mf.git_state()       # at the start: meta, sidecar and manifest row (git_start)
    chash = config_hash(cfg)
    run_id = mf.new_run_id()
    si, sn = shard if shard is not None else (0, 1)
    if sn < 1 or not 0 <= si < sn:
        raise ValueError(f"bad shard {shard}")
    stag = f"-s{si}of{sn}" if shard is not None else ""
    out = (Path(out_path) if out_path is not None
           else DEFAULT_OUT_DIR / f"{cfg.name}-{chash}{stag}-{run_id}.h5")
    if out.exists():
        raise FileExistsError(f"{out} exists; datasets are never overwritten")
    out.parent.mkdir(parents=True, exist_ok=True)

    nominal = _platform(cfg)
    n = int(cfg.n_episodes)
    spd = int(round(cfg.dt / cfg.ctrl_dt))
    T = int(round(cfg.episode_s / cfg.dt))
    n_ticks = T * spd
    U = int(cfg.mppi.U)
    T_ext_grid = T + U + 2                         # nominal ref for the MPPI horizon
    ticks_ref = n_ticks + 1
    is_mppi = assign_controllers(n, cfg.p_mppi, cfg.seed)

    eps: list[_Episode] = []
    ks = [k for k in range(n) if k % sn == si]
    for k in ks:
        info: dict = {}
        p = QuadSim.randomize(nominal, cfg.ranges, 1, derive_seed(cfg.seed, k, _S_PARAMS),
                              inertia_triangle=bool(cfg.inertia_triangle), info=info)[0]
        e = _Episode(k=k, params=p, ref_seed=derive_seed(cfg.seed, k, _S_REF),
                     x0_seed=derive_seed(cfg.seed, k, _S_X0),
                     mppi_seed=derive_seed(cfg.seed, k, _S_MPPI),
                     controller="mppi" if is_mppi[k] else "geometric",
                     inertia_rejected=int(info["inertia_rejected"]))
        e.ref = gp_reference(e.ref_seed, ticks_ref, cfg.kernels, params=p, dt=cfg.ctrl_dt)
        eps.append(e)

    geo = [e for e in eps if e.controller == "geometric"]
    for s in range(0, len(geo), int(cfg.geo_batch)):
        _run_geometric(geo[s:s + int(cfg.geo_batch)], cfg, n_ticks)
        if verbose:
            print(f"geometric {min(s + int(cfg.geo_batch), len(geo))}/{len(geo)} "
                  f"({time.perf_counter() - t_wall:.0f} s)", file=sys.stderr)
    mp = [e for e in eps if e.controller == "mppi"]
    for i, e in enumerate(mp):
        _run_mppi(e, cfg, nominal, n_ticks, spd, T_ext_grid)
        if verbose:
            print(f"mppi {i + 1}/{len(mp)} ({time.perf_counter() - t_wall:.0f} s)", file=sys.stderr)

    data = [_finish(e, cfg, T, spd) for e in eps]
    splits = make_splits(n, cfg.split_fracs, cfg.seed)
    cfg_yaml = yaml.safe_dump(to_dict(cfg), sort_keys=True, default_flow_style=False)

    with h5py.File(out, "w") as f:
        meta = f.create_group("meta")
        meta.attrs.update({
            "config_yaml": cfg_yaml, "config_hash": chash, "git_commit": commit, "dirty": dirty,
            "seed": int(cfg.seed), "generator_version": GENERATOR_VERSION, "run_id": run_id,
            "dt": float(cfg.dt), "n_episodes": n, "shard_i": si, "shard_n": sn,
            "n_local_episodes": len(eps), "nominal_params_json": json.dumps(to_dict(nominal)),
            "time_alignment": "a[k] is applied over [t[k], t[k+1]); x[k+1] follows x[k], a[k]",
        })
        sg = f.create_group("splits")
        for s in SPLITS:
            sg.create_dataset(s, data=splits[s])
        sg.attrs["fracs"] = np.asarray(cfg.split_fracs, dtype=np.float64)
        eg = f.create_group("episodes")
        for e, d in zip(eps, data):
            g = eg.create_group(f"{e.k:05d}")
            for key in ("t", "x", "a", "x_ref"):
                g.create_dataset(key, data=d[key])
            for field, val in dataclasses.asdict(e.params).items():
                g.attrs[field] = np.asarray(val, dtype=np.float64)
            g.attrs.update({"controller": e.controller, "ref_seed": e.ref_seed,
                            "x0_seed": e.x0_seed, "mppi_seed": e.mppi_seed,
                            "inertia_rejected": e.inertia_rejected,
                            "mppi_expert": cfg.mppi_expert if e.controller == "mppi" else "",
                            "diverged": d["diverged"], "T": int(d["t"].shape[0])})

    wall = time.perf_counter() - t_wall
    n_div = sum(d["diverged"] for d in data)
    n_loc = len(eps)
    n_rej = sum(e.inertia_rejected for e in eps)
    inertia = {"triangle": bool(cfg.inertia_triangle), "first_draws": n_loc, "rejected": int(n_rej),
               "rejected_fraction_of_attempts": n_rej / (n_loc + n_rej)}
    stats = {
        "all": excitation_stats(data, cfg.dt),
        "all_after_1s": excitation_stats(data, cfg.dt, skip_s=1.0),
        "geometric_after_1s": excitation_stats(
            [d for d, e in zip(data, eps) if e.controller == "geometric"], cfg.dt, 1.0),
        "mppi_after_1s": excitation_stats(
            [d for d, e in zip(data, eps) if e.controller == "mppi"], cfg.dt, 1.0),
        "reference_max_acc_norm": float(max(np.linalg.norm(e.ref.a, axis=-1).max() for e in eps)),
    }
    pos_rmse = {}
    for c in ("geometric", "mppi"):
        sq = [np.sum((d["x"][:, 0:3] - d["x_ref"][:, 0:3]) ** 2, -1)
              for d, e in zip(data, eps) if e.controller == c]
        sq = np.concatenate(sq) if sq else np.zeros(0)
        pos_rmse[c] = float(np.sqrt(sq.mean())) if sq.size else None
    sidecar = {
        "run_id": run_id, "h5": out.name, "sha256": _sha256(out), "config_hash": chash,
        "git_commit": commit, "dirty": dirty, "seed": int(cfg.seed),
        "generator_version": GENERATOR_VERSION, "config": to_dict(cfg),
        "n_episodes": n, "n_local_episodes": n_loc, "shard": [si, sn],
        "n_mppi": int(sum(e.controller == "mppi" for e in eps)), "n_diverged": int(n_div),
        "inertia": inertia,
        "T": T, "wall_s": wall, "splits": {s: splits[s].tolist() for s in SPLITS},
        "excitation": stats, "tracking_pos_rmse_m": pos_rmse,
        "torch_threads": torch.get_num_threads(),
    }
    side = out.with_suffix(".json")
    side.write_text(json.dumps(sidecar, indent=1, sort_keys=True), encoding="utf-8")

    try:
        trace = str(out.resolve().relative_to(EXPERIMENT_DIR))
    except ValueError:
        trace = str(out.resolve())
    mf.append_row({
        "run_id": run_id, "kind": "data", "seed": int(cfg.seed), "device": "cpu",
        "policy": f"geometric+mppi(p={cfg.p_mppi})", "wall_s": round(wall, 3), "trace_path": trace,
        "notes": (f"{GENERATOR_VERSION}; n_ep={n_loc}/{n} shard={si}/{sn} "
                  f"mppi={sidecar['n_mppi']} diverged={n_div} expert={cfg.mppi_expert} "
                  f"inertia_rej={n_rej} "
                  f"T={T} dt={cfg.dt}; mppi S={cfg.mppi.S} U={cfg.mppi.U} lam={cfg.mppi.lam} "
                  f"noise={cfg.mppi.noise_space} norm={cfg.mppi.cost_norm}; "
                  f"sha256={sidecar['sha256'][:16]}"),
    }, manifest_path, cfg=cfg, git_start=(commit, dirty))
    return out


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate a plan-L training dataset (DESIGN §3.2).")
    ap.add_argument("--config", required=True, help="DataGenConfig YAML")
    ap.add_argument("--out", default=None, help="output .h5 (default runs/data/<name>-<hash>-<run>.h5)")
    ap.add_argument("--manifest", default=str(mf.DEFAULT_MANIFEST), help="manifest CSV to append to")
    ap.add_argument("--shard", default=None, help="i/n (0-based): only episodes with k %% n == i")
    args = ap.parse_args(argv)
    cfg = load_yaml(args.config, DataGenConfig)
    shard = parse_shard(args.shard) if args.shard else None
    path = generate(cfg, args.out, manifest_path=args.manifest, verbose=True, shard=shard)
    side = json.loads(path.with_suffix(".json").read_text(encoding="utf-8"))
    print(json.dumps({k: side[k] for k in ("run_id", "h5", "config_hash", "n_episodes", "n_mppi",
                                           "n_diverged", "wall_s", "shard", "inertia", "excitation",
                                           "tracking_pos_rmse_m")}, indent=1))
    print(path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
