"""L-08b: tune MPPI ``sigma_scale`` x ``lam`` (``cost_norm`` on) on the exact model.

    python3 -m latmpc.plan.tune [--manifest manifest.csv] [--table runs/tune/mppi_tune.md]
                                [--out-config runs/tune/mppi_tuned.yaml] [--steps 64] ...
    python3 -m latmpc.plan.tune --robust ...   # L-08d: mismatch + latency (see ROBUST_DOC)
    python3 -m latmpc.plan.tune --robust --planner true ...   # L-08e: planner knows the plant draw

Why (D-025 a): SkyJEPA Table II's Sigma has unknown units; read in N and N m it gives
about 0.9 N of noise per motor and a seed-sensitive optimum lam of ~3000. With
``cost_norm`` the temperature is dimensionless, so we tune the noise scale and lam
together and keep the literal Table II values as ``configs/mppi_paper.yaml``.

Protocol (every item is an [assume] unless the assignment fixed it)
-------------------------------------------------------------------
* Model: ``ExactQuadModel(load_nominal(), dt_sim=10 ms)`` is the planner model, the plant is
  ``QuadSim`` with 1 ms substeps (CPU budget, see MODEL_DT_SIM). S = 512, U = 15 by default, Fixed policy, zero latency.
* References: ``circle`` (r = 1 m, 2 rad/s, as ``tests/test_mppi.py``) and GP references
  ``gp0``, ``gp1`` = ``gp_reference(seed, ...)`` with every kernel amplitude x3 (the
  default amplitudes are near hover; x3 is an [assume] until the data builder has
  calibrated them). The GP start state is the reference at t = 0, thrusts ``a_ref``.
* Seeds 0, 1, 2 (MPPI noise seeds); ``--steps`` closed-loop steps of 0.05 s.
* Metric: position RMSE of the state after each step against reference row j, and the
  RMS SO(3) log attitude error. A non-finite run counts as RMSE = inf.
* Selection: mean position RMSE over refs x seeds; the *seed spread* of a cell is the
  mean over refs of the sample std (ddof 1) over seeds. Among cells whose mean is within
  one spread of the best mean (spread of the best cell) the one with the smallest spread
  is chosen (ties: lower mean, then grid order). Deterministic.
* One manifest row per (cell, ref, seed): ``kind=eval, model=exact, policy=fixed``;
  notes hold ``sigma_scale/lam/ref/seed`` (and ``cost_norm``, ``noise_space``).
"""

from __future__ import annotations

import argparse
import datetime as _dt
import math
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from latmpc.manifest import append_row
from latmpc.plan.mppi import MPPI, ExactQuadModel, MPPIConfig
from latmpc.plan.sched import Fixed
from latmpc.sim.quad import G, QuadSim, load_nominal
from latmpc.sim.refgen import DEFAULT_KERNELS, gp_reference
from latmpc.utils import so3_log, vec9_to_mat

DT = torch.float64
STEP = 0.05
HIST = 10
RADIUS, OMEGA = 1.0, 2.0
GP_AMP = 3.0                      # [assume] kernel amplitude multiplier
DEFAULT_SCALES = (0.1, 0.25, 0.5, 1.0)   # [assume] grid
DEFAULT_LAMS = (0.03, 0.1, 0.3, 1.0, 3.0)
EXPERIMENT_DIR = Path(__file__).resolve().parents[2]


# --------------------------------------------------------------------------- references

def circle_ref(t, nom=None):
    """x_ref (T,18), a_ref (T,4) of the r = 1 m, 2 rad/s circle (as tests/test_mppi.py)."""
    nom = load_nominal() if nom is None else nom
    t = np.asarray(t, dtype=np.float64)

    def pva(tt):
        c, s = np.cos(OMEGA * tt), np.sin(OMEGA * tt)
        z = np.zeros_like(tt)
        return (np.stack((RADIUS * c, RADIUS * s, z), -1),
                np.stack((-RADIUS * OMEGA * s, RADIUS * OMEGA * c, z), -1),
                np.stack((-RADIUS * OMEGA**2 * c, -RADIUS * OMEGA**2 * s, z), -1))

    def rot(tt):
        _, v, a = pva(tt)
        f = nom.mass * (a + np.array([0.0, 0.0, G])) + np.asarray(nom.drag) * v
        F = np.linalg.norm(f, axis=-1)
        zb = f / F[:, None]
        yb = np.cross(zb, np.array([1.0, 0.0, 0.0]))
        yb /= np.linalg.norm(yb, axis=-1, keepdims=True)
        xb = np.cross(yb, zb)
        return np.stack((xb, yb, zb), -1), F

    p, v, _ = pva(t)
    R, F = rot(t)
    e = 1e-6
    Rd = (rot(t + e)[0] - rot(t - e)[0]) / (2 * e)
    W = np.swapaxes(R, -1, -2) @ Rd
    w = 0.5 * np.stack((W[:, 2, 1] - W[:, 1, 2], W[:, 0, 2] - W[:, 2, 0], W[:, 1, 0] - W[:, 0, 1]), -1)
    x_ref = np.concatenate((p, v, R.reshape(-1, 9), w), -1)
    return x_ref, np.repeat(F[:, None] / 4.0, 4, axis=1)


def make_ref(ref_id: str, n: int, nom=None):
    """(x_ref, a_ref) with ``n`` rows; row 0 is the start state (t = 0), row j is t = j dt."""
    nom = load_nominal() if nom is None else nom
    if ref_id == "circle":
        return circle_ref(STEP * np.arange(n), nom)
    if ref_id.startswith("gp"):
        seed = int(ref_id[2:])
        kern = {ax: tuple((p, l, s * GP_AMP) for p, l, s in ks) for ax, ks in DEFAULT_KERNELS.items()}
        r = gp_reference(seed, n, kern, params=nom, dt=STEP)
        return r.x_ref, r.a_ref
    raise ValueError(f"unknown reference {ref_id!r}")


# --------------------------------------------------------------------------- one run

MODEL_DT_SIM = 1e-2   # [assume] planner-model RK4 substep (10 ms: 5 per 50 ms step); plant stays 1 ms


def run_episode(cfg: MPPIConfig, ref_id: str, steps: int, nom=None) -> dict:
    """Closed loop, zero latency, exact model; returns rmse_pos, rmse_att (rad), wall_s."""
    nom = load_nominal() if nom is None else nom
    U = cfg.U
    xr_all, ar_all = make_ref(ref_id, steps + U + 1, nom)
    xr_all = torch.as_tensor(xr_all, dtype=DT)
    ar_all = torch.as_tensor(ar_all, dtype=DT)
    mppi = MPPI(ExactQuadModel(nom, dt_sim=MODEL_DT_SIM), cfg)
    plant = QuadSim(nom, dt_sim=1e-3)
    x = plant.reset(xr_all[0])
    plant.motor_thrust = ar_all[0:1].clone()
    x_hist = x.expand(HIST, 18).clone()
    a_hist = ar_all[0].expand(HIST, 4).clone()
    ep, ea = [], []
    t0 = time.perf_counter()
    for k in range(steps):
        xr = xr_all[k + 1:k + 1 + U]
        ar = ar_all[k + 1:k + 1 + U]
        act, _ = mppi.plan(x_hist, a_hist, {"x_ref": xr, "a_ref": ar}, None, Fixed(cfg.S, U))
        x = plant.step(act[0], STEP)
        x_hist = torch.cat((x_hist[1:], x), 0)
        a_hist = torch.cat((a_hist[1:], act[:1]), 0)
        ep.append(float((x[0, 0:3] - xr[0, 0:3]).norm()))
        Rm, Rr = vec9_to_mat(x[0, 6:15]), vec9_to_mat(xr[0, 6:15])
        ea.append(float(so3_log(Rr.T @ Rm).norm()))
    rm = lambda e: math.sqrt(sum(v * v for v in e) / len(e)) if np.isfinite(e).all() else float("inf")  # noqa: E731
    return {"rmse_pos": rm(ep), "rmse_att": rm(ea), "wall_s": time.perf_counter() - t0}


# --------------------------------------------------------------------------- sweep

def _cell_cfg(base: MPPIConfig, scale: float, lam: float, seed: int) -> MPPIConfig:
    import dataclasses
    return dataclasses.replace(base, sigma_scale=float(scale), lam=float(lam), seed=int(seed))


def sweep(cells, refs, seeds, base: MPPIConfig, steps: int, manifest, log=print):
    """Run all (cell, ref, seed); returns {cell_label: {(ref, seed): result}}.

    ``cells``: list of (label, MPPIConfig-without-seed). One manifest row each run.
    """
    import dataclasses
    out = {}
    for label, ccfg in cells:
        res = {}
        for ref in refs:
            for seed in seeds:
                cfg = dataclasses.replace(ccfg, seed=int(seed))
                r = run_episode(cfg, ref, steps)
                res[(ref, seed)] = r
                note = (f"L-08b tune cell={label}; sigma_scale={cfg.sigma_scale}; lam={cfg.lam}; "
                        f"ref={ref}; seed={seed}; cost_norm={cfg.cost_norm}; noise_space={cfg.noise_space}; "
                        f"steps={steps}")
                append_row({"kind": "eval", "seed": seed, "device": "cpu", "model": "exact",
                            "policy": "fixed", "clock": "frozen", "ref_id": ref, "S": cfg.S, "U": cfg.U,
                            "lambda": cfg.lam, "rmse_pos": r["rmse_pos"], "rmse_att": r["rmse_att"],
                            "wall_s": r["wall_s"], "notes": note}, manifest, cfg=cfg)
        out[label] = res
        m, sp = summarise(res)
        log(f"{label}: pos RMSE mean {m:.4f} m, seed spread {sp:.4f} m")
    return out


def summarise(res: dict) -> tuple[float, float]:
    """(mean position RMSE over refs x seeds, mean over refs of the std over seeds)."""
    refs = sorted({k[0] for k in res})
    vals = [v["rmse_pos"] for v in res.values()]
    stds = []
    for ref in refs:
        v = [res[k]["rmse_pos"] for k in res if k[0] == ref]
        stds.append(float(np.std(v, ddof=1)) if len(v) > 1 else 0.0)
    return float(np.mean(vals)), float(np.mean(stds))


def pick_best(stats: dict[str, tuple[float, float]]) -> str:
    """Lowest mean; among cells within one spread (of the best) the smallest spread.

    ``stats``: ordered {label: (mean, spread)}. Deterministic (ties: mean, then order).
    """
    order = list(stats)
    best = min(order, key=lambda k: (stats[k][0], order.index(k)))
    m0, s0 = stats[best]
    near = [k for k in order if stats[k][0] <= m0 + s0]
    return min(near, key=lambda k: (stats[k][1], stats[k][0], order.index(k)))


# --------------------------------------------------------------------------- outputs

def write_table(path, grid_stats, per_ref, baselines, best, args_note: str, scales, lams) -> None:
    L = [f"# MPPI sigma_scale x lam sweep (L-08b)", "", args_note, "",
         "Position RMSE (m): mean over refs x seeds / seed spread (mean over refs of the std over "
         "seeds). Lower is better; `*` marks the selected cell.", "",
         "| sigma_scale \\ lam | " + " | ".join(f"{l:g}" for l in lams) + " |",
         "|---|" + "---|" * len(lams)]
    for s in scales:
        row = []
        for l in lams:
            key = f"s{s:g}_l{l:g}"
            if key in grid_stats:
                m, sp = grid_stats[key]
                row.append(f"{m:.4f} / {sp:.4f}" + (" *" if key == best else ""))
            else:
                row.append("-")
        L.append(f"| {s:g} | " + " | ".join(row) + " |")
    L += ["", "## Per reference (selected cell and baselines), position RMSE (m) by seed", "",
          "| config | ref | mean | seeds | att RMSE (rad) mean |", "|---|---|---|---|---|"]
    for label, rows in per_ref.items():
        for ref, (vals, att) in rows.items():
            L.append(f"| {label} | {ref} | {np.mean(vals):.4f} | "
                     + ", ".join(f"{v:.4f}" for v in vals) + f" | {np.mean(att):.4f} |")
    L += ["", "## Baselines (same refs x seeds)", "", "| baseline | mean pos RMSE (m) | seed spread (m) |",
          "|---|---|---|"]
    for label, (m, sp) in baselines.items():
        L.append(f"| {label} | {m:.4f} | {sp:.4f} |")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def write_config(path, cfg: MPPIConfig, header: str) -> None:
    from latmpc.config import to_dict
    d = to_dict(cfg)
    d.pop("seed", None)
    body = yaml.safe_dump({"mppi": d, "policy": {"kind": "fixed", "S": cfg.S, "U": cfg.U}},
                          sort_keys=False)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("".join(f"# {l}\n" for l in header.splitlines()) + body, encoding="utf-8")


def load_mppi_config(path) -> MPPIConfig:
    m = dict(yaml.safe_load(Path(path).read_text())["mppi"])
    for k in ("sigma", "Q", "R"):
        if k in m:
            m[k] = tuple(m[k])
    return MPPIConfig(**m)


def _rel(p) -> str:
    try:
        return str(Path(p).resolve().relative_to(EXPERIMENT_DIR))
    except ValueError:
        return str(p)


# =========================================================================== L-08d robust mode

ROBUST_DOC = """L-08d: robust MPPI re-tune (D-025 follow-up), ``--robust``.

Protocol (items marked [assume] were not fixed by the WP row)
* Planner model: ``NominalPhysics`` (latmpc.models.baselines; = ``ExactQuadModel`` of
  ``load_nominal()``), RK4 substep MODEL_DT_SIM. The references (flat states, thrusts)
  are built with the nominal parameters too: the planner never sees the plant's draw.
* Plant: ``QuadSim`` (1 ms substeps) with ONE Table I draw per seed:
  ``QuadSim.randomize(nominal, {}, 1, derive_seed(seed, 1), inertia_triangle=True)``
  (DEFAULT_RANGES; triangle-valid inertia as data_5k, D-024 b).
* Latency: the action planned at step k reaches the plant at step k + d; until then the
  previous applied action is held (the first d steps hold the reference thrust a_ref[0]).
  The planner is latency-unaware [assume]; its action history is the applied actions.
  Implemented locally (``run_delayed_episode``): runtime/loop.py works at 10 ms ticks with
  plan-shift adoption, not the step-hold semantics asked for. d = 0 reproduces the L-08b loop.
* Mismatch draw = (seed, d): plant draw and MPPI noise seed (``derive_seed(seed, 2)``) depend
  on the seed only, so d = 1 and d = 2 of one seed are paired on the same plant [assume:
  both delays for every seed]. Every cell and both baselines run the identical draws.
* References: ``circle`` (as L-08b) and ``gpc`` = ``gp_reference(seed, ..., CALIBRATED_KERNELS)``
  (2 m/s, results/ref_calibration.md) with the GP seed = the draw seed; ``gpcN`` pins seed N.
  Start state = reference row 0, motor thrusts = a_ref[0]. Reported separately.
* Divergence: non-finite state or position error > DIVERGE_M (5 m, as gen.py
  max_pos_err) stops the run; its RMSEs are inf and it is counted.
* Selection: score = mean position RMSE over all (ref, draw) runs (inf if any run
  diverged); spread = mean over refs of the std (ddof 1) over draws (reported). The cell
  with the lowest finite score is selected (ties: grid order). L-08b's within-one-spread
  rule is NOT used: the spread over draws is mostly plant-to-plant variation shared by all
  cells, so it would admit nearly every cell. Instead the report lists the cells whose
  paired difference to the selected cell (same runs) is within 2 standard errors
  (``near_set``). If no cell is finite: fewest divergences, then the mean over finite runs.
* Bracketed = the selected cell is not on an edge of the grid.
* Manifest: one row per (cell, ref, draw), run_id ``<prefix>-<cell>-<ref>-<draw>``.

L-08e (D-054 a), ``--planner true``: identical protocol (draws, latency, grid, refs, seeds,
baselines), but the planner model is ``ExactQuadModel(<the plant's own Table I draw>)`` at the
same RK4 substep, i.e. the planner knows the true mass, inertia, kf/km, motor_tau, drag and
action bounds (the data expert of D-020). The references and the initial motor thrusts stay
the nominal ones [assume: as L-08d, so both modes track the same trajectories]. Rows: model
``exact``, notes start ``L-08e`` and hold ``planner=true``; the config hash covers
``{"mppi": cfg, "planner": "true"}`` so it differs from L-08d's. ``--planner nominal`` (the
default) is L-08d unchanged.
"""

PLANNERS = ("nominal", "true")

ROBUST_SCALES = (0.03, 0.06, 0.12, 0.25, 0.5, 1.0)     # [assume] log grid, factor 2
ROBUST_LAMS = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0)       # [assume] log grid, factor ~3.2
ROBUST_RANGE = {"sigma_scale": (0.03, 1.0), "lam": (0.003, 1.0)}   # WP L-08d
ROBUST_SEEDS = (0, 1, 2, 3, 4)
ROBUST_DELAYS = (1, 2)
ROBUST_REFS = ("circle", "gpc")
DIVERGE_M = 5.0
STREAM_PLANT, STREAM_MPPI = 1, 2
BASELINE_KEYS = ("tableII", "lam100motor")


def derive_seed(*keys: int) -> int:
    """Same formula as ``latmpc.data.gen.derive_seed`` (copied: gen.py imports h5py)."""
    return int(np.random.SeedSequence([int(k) for k in keys]).generate_state(1, np.uint32)[0])


def draw_plant(seed: int, nom=None):
    """The Table I plant of mismatch seed ``seed`` (own RNG stream)."""
    nom = load_nominal() if nom is None else nom
    return QuadSim.randomize(nom, {}, 1, derive_seed(int(seed), STREAM_PLANT), inertia_triangle=True)[0]


def draw_mppi_seed(seed: int) -> int:
    return derive_seed(int(seed), STREAM_MPPI)


def robust_ref(ref_id: str, n: int, seed: int, nom=None):
    """(x_ref, a_ref, label) on the nominal platform; ``gpc`` uses GP seed = ``seed``."""
    from latmpc.sim.refgen import CALIBRATED_KERNELS
    nom = load_nominal() if nom is None else nom
    if ref_id == "circle":
        x, a = circle_ref(STEP * np.arange(n), nom)
        return x, a, "circle"
    if ref_id.startswith("gpc"):
        s = int(ref_id[3:]) if ref_id[3:] else int(seed)
        r = gp_reference(s, n, CALIBRATED_KERNELS, params=nom, dt=STEP)
        return r.x_ref, r.a_ref, f"gpc{s}"
    raise ValueError(f"unknown robust reference {ref_id!r} (circle | gpc | gpcN)")


class DelayLine:
    """Hold logic: ``push`` the action planned now, get the one to apply now (d steps old)."""

    def __init__(self, delay: int, a0):
        if int(delay) < 0:
            raise ValueError("delay must be >= 0")
        from collections import deque
        self.q = deque(a0.clone() for _ in range(int(delay)))

    def push(self, a):
        self.q.append(a)
        return self.q.popleft()


def planner_model(plant_params, planner: str = "nominal"):
    """The MPPI dynamics model: ``NominalPhysics`` (L-08d) or the plant's own params (L-08e)."""
    if planner == "nominal":
        from latmpc.models.baselines import NominalPhysics
        return NominalPhysics(dt_sim=MODEL_DT_SIM)
    if planner == "true":
        return ExactQuadModel(plant_params, dt_sim=MODEL_DT_SIM)
    raise ValueError(f"unknown planner {planner!r} (one of {PLANNERS})")


def run_delayed_episode(cfg: MPPIConfig, ref_id: str, steps: int, plant_params, delay: int,
                        ref_seed: int = 0, planner: str = "nominal") -> dict:
    """Closed loop: planner model (``planner_model``), ``plant_params`` plant, ``delay``-step hold."""
    nom = load_nominal()
    U = cfg.U
    xr_np, ar_np, label = robust_ref(ref_id, steps + U + 1, ref_seed, nom)
    xr_all = torch.as_tensor(xr_np, dtype=DT)
    ar_all = torch.as_tensor(ar_np, dtype=DT)
    mppi = MPPI(planner_model(plant_params, planner), cfg)
    plant = QuadSim(plant_params, dt_sim=1e-3)
    x = plant.reset(xr_all[0])
    plant.motor_thrust = ar_all[0:1].clone()
    x_hist = x.expand(HIST, 18).clone()
    a_hist = ar_all[0].expand(HIST, 4).clone()
    line = DelayLine(delay, ar_all[0])
    ep, ea, diverged = [], [], False
    t0 = time.perf_counter()
    for k in range(steps):
        xr = xr_all[k + 1:k + 1 + U]
        ar = ar_all[k + 1:k + 1 + U]
        act, _ = mppi.plan(x_hist, a_hist, {"x_ref": xr, "a_ref": ar}, None, Fixed(cfg.S, U))
        a = line.push(act[0])
        x = plant.step(a, STEP)
        e = float((x[0, 0:3] - xr[0, 0:3]).norm())
        if not (torch.isfinite(x).all() and e <= DIVERGE_M):
            diverged = True
            break
        x_hist = torch.cat((x_hist[1:], x), 0)
        a_hist = torch.cat((a_hist[1:], a[None]), 0)
        ep.append(e)
        Rm, Rr = vec9_to_mat(x[0, 6:15]), vec9_to_mat(xr[0, 6:15])
        ea.append(float(so3_log(Rr.T @ Rm).norm()))
    rm = lambda v: math.sqrt(sum(u * u for u in v) / len(v))  # noqa: E731
    inf = float("inf")
    return {"rmse_pos": inf if diverged else rm(ep), "rmse_att": inf if diverged else rm(ea),
            "wall_s": time.perf_counter() - t0, "diverged": diverged,
            "steps_run": len(ep) + int(diverged), "ref_label": label}


def _robust_job(job):
    """Worker: job = (cell, cfg, ref, seed, delay, steps, planner) -> (job, result, cfg_with_seed)."""
    import dataclasses
    torch.set_num_threads(1)
    cell, cfg, ref, seed, delay, steps, planner = job
    cfg = dataclasses.replace(cfg, seed=draw_mppi_seed(seed))
    r = run_delayed_episode(cfg, ref, steps, draw_plant(seed), delay, ref_seed=seed, planner=planner)
    return job, r, cfg


def _pool_init():
    torch.set_num_threads(1)


def robust_sweep(cells, refs, seeds, delays, steps, manifest, *, workers=1, prefix=None,
                 git_start=None, log=print, planner="nominal") -> dict:
    """All (cell, ref, seed, delay) runs; {cell: {(ref, draw_label): result}}. Rows in job order."""
    from latmpc.manifest import new_run_id
    prefix = prefix or new_run_id()
    if planner not in PLANNERS:
        raise ValueError(f"unknown planner {planner!r} (one of {PLANNERS})")
    jobs = [(c, cfg, ref, int(s), int(d), int(steps), planner) for c, cfg in cells
            for ref in refs for s in seeds for d in delays]
    out = {c: {} for c, _ in cells}
    if workers > 1:
        import multiprocessing as mp
        pool = mp.get_context("spawn").Pool(int(workers), initializer=_pool_init)
        it = pool.imap(_robust_job, jobs, chunksize=1)
    else:
        pool, it = None, map(_robust_job, jobs)
    t0, n_done = time.time(), 0
    try:
        for (cell, _, ref, s, d, st, _p), r, cfg in it:
            draw = f"s{s}d{d}"
            out[cell][(ref, draw)] = r
            if planner == "true":
                note = (f"L-08e robust tune cell={cell}; sigma_scale={cfg.sigma_scale}; lam={cfg.lam}; "
                        f"ref={r['ref_label']}; draw={draw}; plant=TableI(seed={s},inertia_triangle); "
                        f"planner=true (ExactQuadModel of the plant draw); latency_steps={d} (hold); "
                        f"mppi_seed={cfg.seed}; cost_norm={cfg.cost_norm}; noise_space={cfg.noise_space}; "
                        f"steps={st}; diverged={r['diverged']}; steps_run={r['steps_run']}")
                from latmpc.config import to_dict
                append_row({"run_id": f"{prefix}-{cell}-{r['ref_label']}-{draw}", "kind": "eval",
                            "seed": s, "device": "cpu", "model": "exact", "policy": "fixed",
                            "clock": "constant", "ref_id": r["ref_label"], "S": cfg.S, "U": cfg.U,
                            "lambda": cfg.lam, "rmse_pos": r["rmse_pos"], "rmse_att": r["rmse_att"],
                            "wall_s": r["wall_s"], "notes": note}, manifest,
                           cfg={"mppi": to_dict(cfg), "planner": "true"}, git_start=git_start)
                n_done += 1
                if n_done % max(1, len(jobs) // 20) == 0 or n_done == len(jobs):
                    log(f"[{n_done}/{len(jobs)}] {time.time() - t0:.0f} s")
                continue
            note = (f"L-08d robust tune cell={cell}; sigma_scale={cfg.sigma_scale}; lam={cfg.lam}; "
                    f"ref={r['ref_label']}; draw={draw}; plant=TableI(seed={s},inertia_triangle); "
                    f"planner=NominalPhysics; latency_steps={d} (hold); mppi_seed={cfg.seed}; "
                    f"cost_norm={cfg.cost_norm}; noise_space={cfg.noise_space}; steps={st}; "
                    f"diverged={r['diverged']}; steps_run={r['steps_run']}")
            append_row({"run_id": f"{prefix}-{cell}-{r['ref_label']}-{draw}", "kind": "eval",
                        "seed": s, "device": "cpu", "model": "nominal", "policy": "fixed",
                        "clock": "constant", "ref_id": r["ref_label"], "S": cfg.S, "U": cfg.U,
                        "lambda": cfg.lam, "rmse_pos": r["rmse_pos"], "rmse_att": r["rmse_att"],
                        "wall_s": r["wall_s"], "notes": note}, manifest, cfg=cfg, git_start=git_start)
            n_done += 1
            if n_done % max(1, len(jobs) // 20) == 0 or n_done == len(jobs):
                log(f"[{n_done}/{len(jobs)}] {time.time() - t0:.0f} s")
    finally:
        if pool is not None:
            pool.close()
            pool.join()
    return out


def _ref_class(key) -> str:
    return key[0]


def robust_stats(res: dict) -> dict:
    """mean (inf if any run diverged), spread, n_div, n, mean over finite runs."""
    vals = np.array([v["rmse_pos"] for v in res.values()], dtype=float)
    fin = np.isfinite(vals)
    refs = sorted({_ref_class(k) for k in res})
    stds = []
    for ref in refs:
        v = np.array([res[k]["rmse_pos"] for k in res if _ref_class(k) == ref], dtype=float)
        stds.append(float(np.std(v, ddof=1)) if len(v) > 1 and np.isfinite(v).all() else
                    (0.0 if len(v) <= 1 and np.isfinite(v).all() else float("inf")))
    allfin = bool(fin.all())
    return {"mean": float(vals.mean()) if allfin else float("inf"),
            "spread": float(np.mean(stds)) if allfin else float("inf"),
            "n_div": int((~fin).sum()), "n": int(len(vals)),
            "mean_finite": float(vals[fin].mean()) if fin.any() else float("inf")}


def ref_stats(res: dict, ref: str) -> dict:
    sub = {k: v for k, v in res.items() if _ref_class(k) == ref}
    vals = np.array([v["rmse_pos"] for v in sub.values()], dtype=float)
    fin = np.isfinite(vals)
    return {"mean": float(vals.mean()) if fin.all() else float("inf"),
            "std": float(np.std(vals, ddof=1)) if fin.all() and len(vals) > 1 else
            (0.0 if fin.all() else float("inf")),
            "n_div": int((~fin).sum()), "n": int(len(vals)),
            "mean_finite": float(vals[fin].mean()) if fin.any() else float("inf")}


def pick_robust(stats: dict) -> str:
    """Lowest finite score (ties: order); fallback: fewest divergences, then finite mean."""
    order = list(stats)
    fin = [k for k in order if math.isfinite(stats[k]["mean"])]
    if fin:
        return min(fin, key=lambda k: (stats[k]["mean"], order.index(k)))
    return min(order, key=lambda k: (stats[k]["n_div"], stats[k]["mean_finite"], order.index(k)))


def robust_bracketed(st: dict, br: dict) -> bool:
    """Bracketed only if the selected cell is interior AND completed every run (finite score)."""
    return bool(br["interior"] and not br["degenerate"] and math.isfinite(st["mean"]))


def _seed_of(key) -> str:
    """Plant/MPPI seed of a run key ``(ref, "s<seed>d<d>")``: runs sharing it are correlated."""
    draw = key[1] if isinstance(key, tuple) else str(key)
    return draw.split("d")[0]


def near_set(grid: dict, best: str, z: float = 2.0) -> list[str]:
    """Cells (finite score) whose paired mean difference to ``best`` is <= z standard errors.

    The paired differences are first averaged per seed (one Table I plant and MPPI seed shared
    by both delays and both refs), so the standard error is over independent seeds.
    """
    out = []
    for c, res in grid.items():
        if c == best:
            out.append(c)
            continue
        if not all(math.isfinite(r["rmse_pos"]) for r in res.values()):
            continue
        per_seed: dict = {}
        for k in res:
            if k in grid[best] and math.isfinite(grid[best][k]["rmse_pos"]):
                per_seed.setdefault(_seed_of(k), []).append(res[k]["rmse_pos"] - grid[best][k]["rmse_pos"])
        d = [float(np.mean(v)) for v in per_seed.values()]
        if len(d) < 2:
            continue
        se = float(np.std(d, ddof=1)) / math.sqrt(len(d))
        if float(np.mean(d)) <= z * se:
            out.append(c)
    return out


def cell_key(scale: float, lam: float) -> str:
    return f"s{scale:g}_l{lam:g}"


def bracket(best: str, scales, lams, ranges=ROBUST_RANGE) -> dict:
    """Where the selected cell sits: interior, or which grid edges (and range limits) it touches."""
    keys = {cell_key(s, l): (i, j) for i, s in enumerate(scales) for j, l in enumerate(lams)}
    i, j = keys[best]
    edges = []
    for name, idx, grid in (("sigma_scale", i, list(scales)), ("lam", j, list(lams))):
        lo, hi = ranges[name]
        if idx == 0:
            edges.append(f"{name} low edge {grid[0]:g}"
                         + (" (= stated range limit)" if grid[0] <= lo * (1 + 1e-9) else " (inside the stated range)"))
        if idx == len(grid) - 1:
            edges.append(f"{name} high edge {grid[-1]:g}"
                         + (" (= stated range limit)" if grid[-1] >= hi * (1 - 1e-9) else " (inside the stated range)"))
    return {"i": i, "j": j, "interior": not edges, "edges": edges,
            "degenerate": len(scales) < 3 or len(lams) < 3}


def paired_diff(res_a: dict, res_b: dict, ref: str) -> dict:
    """Per-draw a - b on ``ref`` over draws where both are finite."""
    ks = sorted(k for k in res_a if _ref_class(k) == ref and k in res_b)
    d = [res_a[k]["rmse_pos"] - res_b[k]["rmse_pos"] for k in ks
         if math.isfinite(res_a[k]["rmse_pos"]) and math.isfinite(res_b[k]["rmse_pos"])]
    return {"mean": float(np.mean(d)) if d else float("nan"),
            "std": float(np.std(d, ddof=1)) if len(d) > 1 else float("nan"),
            "n": len(d), "excluded": len(ks) - len(d),
            "wins": int(sum(v < 0 for v in d))}


def _f(v, p=4) -> str:
    return f"{v:.{p}f}" if math.isfinite(v) else ("inf" if v == float("inf") else "n/a")


def write_robust_table(path, *, note: str, scales, lams, refs, stats, per_ref, best, br,
                       grid, bres, run_prefix, delays,
                       title="# MPPI robust re-tune: sigma_scale x lam under model mismatch and latency (L-08d)",
                       h2="##") -> None:
    L = [title, "", note, ""]
    verdict = ("**Not bracketed**: no cell completed all runs without diverging; the selection is the "
               "fallback ranking (fewest divergences, then the mean over each cell's own finite runs, "
               "which are not the same runs across cells), so it does not locate an optimum."
               if not math.isfinite(stats[best]["mean"]) else
               "**Bracketed**: the selected cell is interior to the grid." if br["interior"] and not br["degenerate"]
               else "**Not bracketed**: the selected cell is on " + (", ".join(br["edges"]) or "a degenerate grid")
               + ". The optimum may lie outside the grid.")
    near = near_set(grid, best)
    L += [verdict, "",
          "Cells within 2 paired standard errors of the selected cell (paired differences averaged per "
          "seed, SE over seeds; a cell with any divergence is excluded; one divergence makes a cell's "
          "score inf): "
          + ", ".join(f"`{c}`" for c in near) + ".", "",
          f"{h2} Grid: selection score", "",
          "Position RMSE (m): mean over all (ref, draw) runs / spread (mean over refs of the std over "
          "draws); `[k div]` = runs that diverged (score inf). `*` = selected (lowest score).", "",
          "| sigma_scale \\ lam | " + " | ".join(f"{l:g}" for l in lams) + " |",
          "|---|" + "---|" * len(lams)]
    for s in scales:
        row = []
        for l in lams:
            st = stats[cell_key(s, l)]
            c = f"{_f(st['mean'])} / {_f(st['spread'])}"
            if st["n_div"]:
                c += f" [{st['n_div']} div]"
            row.append(c + (" *" if cell_key(s, l) == best else ""))
        L.append(f"| {s:g} | " + " | ".join(row) + " |")
    for ref in refs:
        L += ["", f"{h2} Grid: ref `{ref}` (mean ± std over draws, m)", "",
              "| sigma_scale \\ lam | " + " | ".join(f"{l:g}" for l in lams) + " |",
              "|---|" + "---|" * len(lams)]
        for s in scales:
            row = []
            for l in lams:
                st = per_ref[cell_key(s, l)][ref]
                c = f"{_f(st['mean'])} ± {_f(st['std'])}"
                if st["n_div"]:
                    c += f" [{st['n_div']} div; finite mean {_f(st['mean_finite'])}]"
                row.append(c)
            L.append(f"| {s:g} | " + " | ".join(row) + " |")
    L += ["", f"{h2} Selected cell and baselines, per ref and delay", "",
          "| config | ref | mean ± std (m) | diverged | " + " | ".join(f"d={d} mean" for d in delays)
          + " | att RMSE mean (rad) |",
          "|---|---|---|---|" + "---|" * len(delays) + "---|"]
    show = {f"selected {best}": grid[best]}
    show.update(bres)
    for label, res in show.items():
        for ref in refs:
            st = ref_stats(res, ref)
            byd = []
            for d in delays:
                v = [r["rmse_pos"] for k, r in res.items() if k[0] == ref and k[1].endswith(f"d{d}")]
                byd.append(_f(float(np.mean(v))) if v else "-")
            att = [r["rmse_att"] for k, r in res.items() if k[0] == ref]
            L.append(f"| {label} | {ref} | {_f(st['mean'])} ± {_f(st['std'])} | {st['n_div']}/{st['n']} | "
                     + " | ".join(byd) + f" | {_f(float(np.mean(att)))} |")
    if bres:
        L += ["", f"{h2} Paired differences, selected − baseline (position RMSE, m, per draw)", "",
              "Negative = the selected cell tracks better. Draws where either run diverged are "
              "excluded from the mean and counted.", "",
              "| baseline | ref | mean ± std | pairs | excluded | selected better |", "|---|---|---|---|---|---|"]
        for label, res in bres.items():
            for ref in refs:
                p = paired_diff(grid[best], res, ref)
                L.append(f"| {label} | {ref} | {_f(p['mean'])} ± {_f(p['std'])} | {p['n']} | {p['excluded']} | "
                         f"{p['wins']}/{p['n']} |")
    ids = sorted(f"{run_prefix}-{best}-{r['ref_label']}-{k[1]}" for k, r in grid[best].items())
    L += ["", f"{h2} Run IDs", "",
          f"Every row of this sweep has run_id `{run_prefix}-<cell>-<ref>-<draw>` (cell e.g. "
          f"`{cell_key(scales[0], lams[0])}`, baselines `{'`, `'.join(BASELINE_KEYS)}`; ref `circle` or "
          f"`gpc<seed>`; draw `s<seed>d<delay>`); grep the manifest for `{run_prefix}-`.", "",
          f"Selected cell `{best}` ({len(ids)} runs):", ""] + [f"- `{i}`" for i in ids]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(L) + "\n", encoding="utf-8")


def estimate_wall(n_runs: int, steps: int, workers: int, S: int, U: int, calib_steps: int = 6) -> dict:
    """Time ``calib_steps`` steps of one robust run (single thread) and scale up (upper bound:
    diverged runs stop early)."""
    import dataclasses
    torch.set_num_threads(1)
    cfg = dataclasses.replace(MPPIConfig(S=S, U=U, cost_norm=True, use_cuda_graphs=False),
                              sigma_scale=0.25, lam=0.1, seed=draw_mppi_seed(0))
    run_delayed_episode(cfg, "circle", 2, draw_plant(0), 1)            # warm-up, excluded
    r = run_delayed_episode(cfg, "gpc", calib_steps, draw_plant(0), 1, ref_seed=0)
    per_step = r["wall_s"] / max(1, r["steps_run"])
    total = n_runs * steps * per_step / max(1, workers)
    return {"per_step_s": per_step, "n_runs": n_runs, "wall_s": total}


def robust_main(argv=None) -> int:
    import dataclasses
    from latmpc.manifest import git_state, new_run_id
    ap = argparse.ArgumentParser(description="L-08d robust MPPI re-tune (latmpc.plan.tune --robust)",
                                 epilog=ROBUST_DOC, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", default=str(EXPERIMENT_DIR / "manifest.csv"))
    ap.add_argument("--table", default=str(EXPERIMENT_DIR / "runs/tune/mppi_tune_robust.md"))
    ap.add_argument("--out-config", default=str(EXPERIMENT_DIR / "runs/tune/mppi_tuned_robust.yaml"))
    ap.add_argument("--sigma-scales", type=float, nargs="+", default=list(ROBUST_SCALES))
    ap.add_argument("--lams", type=float, nargs="+", default=list(ROBUST_LAMS))
    ap.add_argument("--refs", nargs="+", default=list(ROBUST_REFS))
    ap.add_argument("--seeds", type=int, nargs="+", default=list(ROBUST_SEEDS))
    ap.add_argument("--delays", type=int, nargs="+", default=list(ROBUST_DELAYS))
    ap.add_argument("--S", type=int, default=512)
    ap.add_argument("--U", type=int, default=15)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--paper-config", default=str(EXPERIMENT_DIR / "configs/mppi_paper.yaml"))
    ap.add_argument("--dry-estimate", action="store_true", help="time a few steps, print the plan, exit")
    ap.add_argument("--no-estimate", action="store_true", help="skip the timing printout (tests)")
    ap.add_argument("--planner", choices=PLANNERS, default="nominal",
                    help="planner model: nominal (L-08d, default) or true = the plant draw's own params (L-08e)")
    a = ap.parse_args(argv)
    true = a.planner == "true"

    base = MPPIConfig(S=a.S, U=a.U, cost_norm=True, noise_space="wrench", use_cuda_graphs=False)
    cells = [(cell_key(s, l), _cell_cfg(base, s, l, 0)) for s in a.sigma_scales for l in a.lams]
    base_cells = [] if a.no_baselines else [
        ("tableII", dataclasses.replace(load_mppi_config(a.paper_config), S=a.S, U=a.U, use_cuda_graphs=False)),
        ("lam100motor", dataclasses.replace(base, lam=100.0, noise_space="motor", cost_norm=False,
                                            sigma_scale=1.0)),
    ]
    n_draws = len(a.seeds) * len(a.delays)
    n_runs = (len(cells) + len(base_cells)) * len(a.refs) * n_draws
    if not a.no_estimate or a.dry_estimate:
        est = estimate_wall(n_runs, a.steps, a.workers, a.S, a.U)
        print(f"plan: {len(cells)} cells + {len(base_cells)} baselines x {len(a.refs)} refs x {n_draws} draws "
              f"= {n_runs} runs x {a.steps} steps; measured {est['per_step_s'] * 1e3:.1f} ms/step "
              f"(1 thread); estimated wall {est['wall_s'] / 60:.1f} min on {a.workers} worker(s) "
              f"(upper bound before contention)")
        if a.dry_estimate:
            return 0

    gs = git_state()
    prefix = new_run_id()
    t0 = time.time()
    grid = robust_sweep(cells, a.refs, a.seeds, a.delays, a.steps, a.manifest, workers=a.workers,
                        prefix=prefix, git_start=gs, planner=a.planner)
    bres = robust_sweep(base_cells, a.refs, a.seeds, a.delays, a.steps, a.manifest, workers=a.workers,
                        prefix=prefix, git_start=gs, planner=a.planner) if base_cells else {}
    wall = time.time() - t0
    stats = {k: robust_stats(v) for k, v in grid.items()}
    per_ref = {k: {ref: ref_stats(v, ref) for ref in a.refs} for k, v in grid.items()}
    best = pick_robust(stats)
    br = bracket(best, a.sigma_scales, a.lams)
    best_cfg = dict(cells)[best]
    st = stats[best]
    today = _dt.date.today().isoformat()
    fallback = not math.isfinite(st["mean"])
    bracketed = robust_bracketed(st, br)
    note = (f"Date {today}; git start {gs[0][:10]} (dirty={gs[1]}). Grid sigma_scale {a.sigma_scales} x "
            f"lam {a.lams}; S={a.S}, U={a.U}, cost_norm on, wrench noise; {a.steps} steps of {STEP} s. "
            + ("Planner ExactQuadModel of each plant's own Table I draw (true params, L-08e; refs and "
               "start thrusts nominal as L-08d); " if true else "Planner NominalPhysics (nominal params); ")
            + f"plant one Table I draw per seed {a.seeds} "
            f"(inertia triangle); latency d in {a.delays} steps (hold), every seed at every d "
            f"({n_draws} draws); refs {a.refs} (gpc = calibrated GP, seed = draw seed); divergence: "
            f"non-finite or pos error > {DIVERGE_M:g} m. Baselines on the identical draws: Table II "
            f"literal (`{_rel(a.paper_config)}`, S/U as the grid) and lam = 100 with per-motor noise, "
            f"cost_norm off, sigma_scale 1 (the data expert's planner settings at the grid's S, U)"
            + (", same true-parameter planner. " if true else ". ")
            + f"Manifest `{_rel(a.manifest)}`, run-ID prefix `{prefix}`, sweep wall {wall:.0f} s on "
            f"{a.workers} worker(s). Protocol: `python3 -m latmpc.plan.tune --robust --help`.\n\n"
            f"Selected: sigma_scale={best_cfg.sigma_scale:g}, lam={best_cfg.lam:g}: score "
            f"{_f(st['mean'])} m, spread {_f(st['spread'])} m, {st['n_div']}/{st['n']} diverged.")
    write_robust_table(a.table, note=note, scales=a.sigma_scales, lams=a.lams, refs=a.refs, stats=stats,
                       per_ref=per_ref, best=best, br=br, grid=grid, bres=bres, run_prefix=prefix,
                       delays=a.delays, **({"title": "## L-08e: robust re-tune with the true-parameter planner "
                                            "(D-054 a)", "h2": "###"} if true else {}))
    caveat = ("" if bracketed else
              "PROVISIONAL: not bracketed: no cell completed all runs (fallback ranking by fewest "
              "divergences); this does not locate an optimum.\n" if fallback else
              "PROVISIONAL: the optimum is NOT bracketed (selected cell on "
              + (", ".join(br["edges"]) or "a degenerate grid") + "); the true optimum may lie outside.\n")
    header = (caveat
              + (f"MPPI tuned by latmpc.plan.tune --robust --planner true (L-08e, D-054 a), {today}.\n"
                 f"Protocol: true-parameter planner (ExactQuadModel of each draw) on Table I-randomised plants"
                 if true else
                 f"MPPI tuned by latmpc.plan.tune --robust (L-08d, D-025 follow-up), {today}.\n"
                 f"Protocol: NominalPhysics planner on Table I-randomised plants")
              + f" (seeds {a.seeds}), latency\n"
              f"d in {a.delays} steps (hold), refs {a.refs}, {a.steps} steps, S={a.S}, U={a.U}, cost_norm on.\n"
              f"Grid sigma_scale {a.sigma_scales} x lam {a.lams}; selection: lowest mean pos RMSE over\n"
              f"all (ref, draw) runs, spread reported. Chosen sigma_scale={best_cfg.sigma_scale:g}, lam={best_cfg.lam:g}: "
              f"{_f(st['mean'])} m, spread {_f(st['spread'])} m,\n"
              f"{st['n_div']}/{st['n']} diverged; bracketed={bracketed}. Run IDs: {prefix}-{best}-* in "
              f"{_rel(a.manifest)}; table {_rel(a.table)}.")
    write_config(a.out_config, best_cfg, header)
    print(f"selected {best}: {_f(st['mean'])} +- {_f(st['spread'])} m, bracketed={bracketed}; "
          f"table {a.table}; config {a.out_config}; run-ID prefix {prefix}")
    return 0


def main(argv=None) -> int:
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--robust" in argv:
        argv.remove("--robust")
        return robust_main(argv)
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", default=str(EXPERIMENT_DIR / "manifest.csv"),
                    help="tracked experiment manifest by default: tuning rows are evidence (FACTORY.md); "
                         "tests pass a temp path")
    ap.add_argument("--table", default=str(EXPERIMENT_DIR / "runs/tune/mppi_tune.md"))
    ap.add_argument("--out-config", default=str(EXPERIMENT_DIR / "runs/tune/mppi_tuned.yaml"))
    ap.add_argument("--sigma-scales", type=float, nargs="+", default=list(DEFAULT_SCALES))
    ap.add_argument("--lams", type=float, nargs="+", default=list(DEFAULT_LAMS))
    ap.add_argument("--refs", nargs="+", default=["circle", "gp0", "gp1"])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--S", type=int, default=512)
    ap.add_argument("--U", type=int, default=15)
    ap.add_argument("--steps", type=int, default=64)
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--paper-config", default=str(EXPERIMENT_DIR / "configs/mppi_paper.yaml"))
    a = ap.parse_args(argv)
    shown = _rel(a.manifest)

    torch.set_num_threads(max(1, torch.get_num_threads()))
    base = MPPIConfig(S=a.S, U=a.U, cost_norm=True, noise_space="wrench", use_cuda_graphs=False)
    cells = [(f"s{s:g}_l{l:g}", _cell_cfg(base, s, l, 0)) for s in a.sigma_scales for l in a.lams]
    t0 = time.time()
    grid = sweep(cells, a.refs, a.seeds, base, a.steps, a.manifest)
    stats = {k: summarise(v) for k, v in grid.items()}
    best = pick_best(stats)
    bi = [k for k, _ in cells].index(best)
    best_cfg = cells[bi][1]

    import dataclasses
    base_cells = []
    if not a.no_baselines:
        base_cells = [
            ("baseline: lam=100, motor noise, no cost_norm",
             dataclasses.replace(base, lam=100.0, noise_space="motor", cost_norm=False, sigma_scale=1.0)),
            ("baseline: Table II literal (configs/mppi_paper.yaml)",
             dataclasses.replace(load_mppi_config(a.paper_config), S=a.S, U=a.U, use_cuda_graphs=False)),
        ]
    bres = sweep(base_cells, a.refs, a.seeds, base, a.steps, a.manifest) if base_cells else {}
    baselines = {k: summarise(v) for k, v in bres.items()}

    def per_ref(res):
        rows = {}
        for ref in a.refs:
            ks = [k for k in res if k[0] == ref]
            rows[ref] = ([res[k]["rmse_pos"] for k in sorted(ks)], [res[k]["rmse_att"] for k in sorted(ks)])
        return rows

    pr = {f"best {best}": per_ref(grid[best])}
    pr.update({k: per_ref(v) for k, v in bres.items()})
    today = _dt.date.today().isoformat()
    m, sp = stats[best]
    note = (f"Date {today}. S={a.S}, U={a.U}, cost_norm on, noise_space wrench, exact model, "
            f"refs {a.refs} (GP kernel amplitudes x{GP_AMP:g} [assume]), seeds {a.seeds}, "
            f"{a.steps} steps of {STEP} s. Manifest: `{shown}`. Sweep wall time {time.time() - t0:.0f} s.\n\n"
            f"Selected: sigma_scale={best_cfg.sigma_scale:g}, lam={best_cfg.lam:g}: "
            f"pos RMSE {m:.4f} m, seed spread {sp:.4f} m.")
    write_table(a.table, stats, pr, baselines, best, note, a.sigma_scales, a.lams)
    header = (f"MPPI tuned by latmpc.plan.tune (L-08b, D-025 a), {today}.\n"
              f"Sweep: sigma_scale {a.sigma_scales} x lam {a.lams}, S={a.S}, U={a.U}, cost_norm on, exact model,\n"
              f"refs {a.refs}, seeds {a.seeds}, {a.steps} steps. Table: {_rel(a.table)} (manifest rows: {shown}).\n"
              f"Result: mean pos RMSE {m:.4f} m, seed spread {sp:.4f} m. Sigma in the tuned values is\n"
              f"sigma * sigma_scale in wrench units [assume N, N m]; the paper's literal values are in mppi_paper.yaml.")
    write_config(a.out_config, best_cfg, header)
    print(f"best {best}: {m:.4f} +- {sp:.4f} m; table {a.table}; config {a.out_config}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
