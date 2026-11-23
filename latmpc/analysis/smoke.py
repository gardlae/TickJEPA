"""Randomised closed-loop MPPI smoke (L-37, the G1 amendment's closed-loop check; D-036 a).

CLI::

    python3 -m latmpc.analysis.smoke --ckpt <pt | oracle | nominal> [--config configs/data_5k.yaml] \
        [--warm-start hover|ref] [--workers 1] [--out results/smoke]

Writes ``<out>/smoke-<stem>.json`` and ``.md`` (``stem`` = the checkpoint file stem, ``oracle`` or
``nominal``; ``-ws_ref`` is appended for ``--warm-start ref``; ``-partial`` for ``--episodes`` /
``--T-s`` subsets, which the gate never reads). No manifest row (like ``analysis.response``). The
output has no timestamps or wall times, so a re-run on the same commit is byte-identical.

Setup (WORKPLAN L-37, after L-23 step 3; ``notes/outputs/discussions/2026-11-09-g1-preview-diagnosis.md``):

* 12 randomised platforms x 2 GP references = 24 episodes of ``episode_s`` (10 s) each.
* Platforms: ``QuadSim.randomize(nominal, <config ranges>, 1, s, inertia_triangle=<config>)`` for
  ``s`` = 900000 .. 900399; for each target mass ratio in ``linspace(0.55, 1.45, 12)`` the unused draw
  with the closest mass ratio is taken (L-23's selection, so its platforms are reproduced).
* References: ``gp_reference(5000 + 10 p + r, ..., <config kernels>, params=nominal, dt=0.01)``: built
  from NOMINAL parameters, as the data generator and ``loop.run_from_config`` do.
* Planner: the config's ``mppi`` block (the data expert's pinned MPPI), ``H = mppi_H``, replanning every
  ``mppi_replan_steps`` model steps, MPPI seed ``1000 p + r``; a zero-latency clock
  (``ConstantClock(Trace.zeros(1))``); plant ``dt_sim`` from the config; first plan warm-started from
  hover (``--warm-start hover``, default) or from the reference's feed-forward (``ref``, the old
  behaviour, kept for the comparison only).
* Models: ``oracle`` = ``ExactQuadModel`` with each episode's TRUE parameters at
  ``mppi_model_dt_sim``; ``nominal`` = ``NominalPhysics`` (the eval's nominal model); otherwise a
  checkpoint through ``latmpc.train.load_model``.
* Crash (as L-23's smoke; the shared rule :mod:`latmpc.crash`): over the executed ticks, a non-finite state, a position error above the
  config's ``max_pos_err`` (5 m) or a tilt above ``max_tilt_deg`` (60 deg); tilt =
  ``arccos(R[2,2])``. An exception inside the episode also counts (reason ``error``). The first
  breaching tick gives ``t_crash`` and ``reason`` (``nonfinite`` before ``pos_err`` before ``tilt``).

[assume] list
-------------
* Each episode runs with ``torch.set_num_threads(--threads)`` (default 1, as L-23) in its own process
  when ``--workers`` > 1; the output does not depend on ``--workers``.
* ``rmse_pos_after1s`` (position RMSE over t >= 1 s) is reported, not gated.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import yaml

from latmpc import crash as _crash
from latmpc import manifest as mf

DEFAULT_CONFIG = mf.EXPERIMENT_DIR / "configs" / "data_5k.yaml"
DEFAULT_OUT_DIR = mf.EXPERIMENT_DIR / "results" / "smoke"
N_PLATFORMS = 12
N_REFS = 2
PLATFORM_SEED0 = 900000
PLATFORM_CANDIDATES = 400
MASS_RATIO_RANGE = (0.55, 1.45)
REF_SEED0 = 5000
TICK_DT = 0.01
REASONS = ("nonfinite", "pos_err", "tilt", "error")


def load_settings(config: str | Path) -> dict:
    """The smoke's settings from a data config (plain YAML; no h5py needed)."""
    c = yaml.safe_load(Path(config).read_text(encoding="utf-8"))
    m = dict(c["mppi"])
    keep = {k: c[k] for k in ("ranges", "kernels", "episode_s", "dt_sim", "mppi_H", "mppi_model_dt_sim",
                              "mppi_replan_steps", "max_pos_err", "max_tilt_deg", "inertia_triangle")}
    keep["mppi"] = m
    keep["platform"] = c.get("platform")
    return keep


def settings_hash(s: dict) -> str:
    return hashlib.sha256(json.dumps(s, sort_keys=True).encode()).hexdigest()[:12]


def _nominal(settings: dict):
    from latmpc.sim.quad import load_nominal
    p = settings.get("platform")
    return load_nominal(mf.EXPERIMENT_DIR / p if p else None)


def platforms(settings: dict) -> list[tuple[int, object]]:
    """12 (seed, QuadParams) with mass ratios close to linspace(0.55, 1.45, 12) (L-23 C1 selection)."""
    from latmpc.sim.quad import QuadSim
    nom = _nominal(settings)
    cand = [(s, QuadSim.randomize(nom, settings["ranges"], 1, s,
                                  inertia_triangle=bool(settings["inertia_triangle"]))[0])
            for s in range(PLATFORM_SEED0, PLATFORM_SEED0 + PLATFORM_CANDIDATES)]
    used, out = set(), []
    for t in np.linspace(*MASS_RATIO_RANGE, N_PLATFORMS):
        j = min((i for i in range(len(cand)) if i not in used), key=lambda i: abs(cand[i][1].mass / nom.mass - t))
        used.add(j)
        out.append(cand[j])
    return out


def classify(x: np.ndarray, x_ref: np.ndarray, max_pos_err: float, max_tilt_deg: float) -> dict:
    """Crash test over states ``x`` (n,18) against ``x_ref`` (n,18) (module docstring;
    the rule is :func:`latmpc.crash.first_crash`)."""
    c = _crash.first_crash(x, x_ref, TICK_DT, max_pos_err, max_tilt_deg)
    out = {"crash": c["crash"], "reason": c["reason"], "t_crash": None if c["t_crash"] is None else _r(c["t_crash"]),
           "max_pos_err": None if c["max_pos_err"] is None else _r(c["max_pos_err"]),
           "max_tilt_deg": None if c["max_tilt_deg"] is None else _r(c["max_tilt_deg"])}
    finite = np.isfinite(x).all(-1)
    pe = np.linalg.norm(x[:, :3] - x_ref[:, :3], axis=-1)
    m1 = (np.arange(x.shape[0]) * TICK_DT >= 1.0) & finite
    out["rmse_pos_after1s"] = _r(float(np.sqrt(np.mean(pe[m1] ** 2)))) if m1.any() and not out["crash"] else None
    return out


def _r(v) -> float | None:
    v = float(v)
    return round(v, 6) if math.isfinite(v) else None


def build_model(ckpt: str, params, settings: dict):
    from latmpc.plan.mppi import ExactQuadModel
    if ckpt == "oracle":
        return ExactQuadModel(params, dt_sim=float(settings["mppi_model_dt_sim"]))
    from latmpc.train import load_model
    return load_model(ckpt)


def run_one(ckpt: str, settings: dict, pi: int, ri: int, warm_start: str, T_s: float, threads: int) -> dict:
    """One episode -> its record (no wall time)."""
    import torch
    from latmpc.plan.mppi import MPPIConfig
    from latmpc.runtime.clock import ConstantClock, Trace
    from latmpc.runtime.loop import STEP_TICKS, run_episode
    from latmpc.sim.refgen import gp_reference
    torch.set_num_threads(int(threads))
    nom = _nominal(settings)
    seed_p, params = platforms(settings)[pi]
    m = dict(settings["mppi"])
    for key in ("sigma", "Q", "R"):
        m[key] = tuple(m[key])
    cfg = MPPIConfig(**m)
    n_ref = int(round(T_s / TICK_DT)) + STEP_TICKS * (int(cfg.U) + 2) + 1
    ref = gp_reference(REF_SEED0 + 10 * pi + ri, n_ref, settings["kernels"], params=nom, dt=TICK_DT)
    rec = {"p": pi, "r": ri, "platform_seed": int(seed_p), "ref_seed": REF_SEED0 + 10 * pi + ri,
           "mppi_seed": 1000 * pi + ri, "mass_ratio": _r(params.mass / nom.mass)}
    try:
        model = build_model(ckpt, params, settings)
        res = run_episode(model, cfg, None, ConstantClock(Trace.zeros(1)), ref, params, seed=1000 * pi + ri,
                          T_s=T_s, replan_ticks=STEP_TICKS * int(settings["mppi_replan_steps"]),
                          H=int(settings["mppi_H"]), dt_sim=float(settings["dt_sim"]), warm_start=warm_start)
        xs = res.x[:-1]
        rec.update(classify(xs, ref.x_ref[:xs.shape[0]], float(settings["max_pos_err"]),
                            float(settings["max_tilt_deg"])))
    except Exception as exc:  # noqa: BLE001 - e.g. all-non-finite MPPI costs after a tumble
        rec.update({"crash": True, "reason": "error", "t_crash": None, "error": type(exc).__name__,
                    "max_pos_err": None, "max_tilt_deg": None, "rmse_pos_after1s": None})
    return rec


def _run_star(args):
    return run_one(*args)


def run_smoke(ckpt: str, settings: dict, *, warm_start: str = "hover", episodes: Sequence[tuple[int, int]] | None = None,
              T_s: float | None = None, workers: int = 1, threads: int = 1) -> dict:
    """Run the smoke; returns the report dict (deterministic)."""
    full = episodes is None and T_s is None
    eps = list(episodes) if episodes is not None else [(p, r) for p in range(N_PLATFORMS) for r in range(N_REFS)]
    T = float(settings["episode_s"] if T_s is None else T_s)
    jobs = [(ckpt, settings, p, r, warm_start, T, threads) for p, r in eps]
    if workers > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(int(workers)) as pool:
            recs = pool.map(_run_star, jobs, chunksize=1)
    else:
        recs = [_run_star(j) for j in jobs]
    model_name = "oracle" if ckpt == "oracle" else _model_name(ckpt)
    reasons = {k: sum(1 for r in recs if r["reason"] == k) for k in REASONS}
    return {"tool": "latmpc.analysis.smoke", "wp": "L-37", "ckpt": ckpt, "model": model_name,
            "warm_start": warm_start, "clock": "CONSTANT zero latency", "full": full,
            "n_episodes": len(recs), "n_crashes": sum(1 for r in recs if r["crash"]),
            "crash_reasons": reasons, "T_s": T, "threads": int(threads),
            "settings_hash": settings_hash(settings), "settings": settings,
            "crash_rule": (f"non-finite state, position error > {settings['max_pos_err']} m or tilt > "
                           f"{settings['max_tilt_deg']} deg at any executed tick, or an exception"),
            "episodes": recs}


def _model_name(ckpt: str) -> str:
    if ckpt == "nominal":
        return "nominal"
    try:
        from latmpc.train import load_model
        return str(getattr(load_model(ckpt), "name", "?"))
    except Exception:  # noqa: BLE001
        return "?"


def stem_of(ckpt: str, warm_start: str = "hover", partial: bool = False) -> str:
    s = ckpt if ckpt in ("oracle", "nominal") else Path(ckpt).stem
    return s + ("-ws_ref" if warm_start == "ref" else "") + ("-partial" if partial else "")


def render_md(rep: dict, title: str) -> str:
    L = [f"# Closed-loop smoke: {title} (L-37, generated)", "",
         f"Generated by `python3 -m latmpc.analysis.smoke --ckpt {rep['ckpt']}"
         + (" --warm-start ref" if rep["warm_start"] == "ref" else "") + "`; do not edit by hand.", "",
         f"- Model `{rep['model']}`; warm start `{rep['warm_start']}`; clock {rep['clock']}; "
         f"{rep['n_episodes']} episodes of {rep['T_s']:g} s; settings hash `{rep['settings_hash']}`"
         + ("" if rep["full"] else " (PARTIAL: not a gate input)") + ".",
         f"- Crash: {rep['crash_rule']}.",
         f"- **Crashes: {rep['n_crashes']} / {rep['n_episodes']}** "
         f"({', '.join(f'{k} {v}' for k, v in rep['crash_reasons'].items() if v) or 'none'}).", "",
         "| p | r | mass ratio | crash | reason | t_crash (s) | max pos err (m) | max tilt (deg) | pos RMSE after 1 s (m) |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    f = lambda v, nd=3: "-" if v is None else f"{v:.{nd}f}"  # noqa: E731
    for e in rep["episodes"]:
        L.append(f"| {e['p']} | {e['r']} | {f(e['mass_ratio'])} | {'yes' if e['crash'] else 'no'} | "
                 f"{e['reason'] or '-'} | {f(e['t_crash'], 2)} | {f(e['max_pos_err'])} | {f(e['max_tilt_deg'], 1)} | "
                 f"{f(e['rmse_pos_after1s'])} |")
    return "\n".join(L) + "\n"


def write(rep: dict, out_dir: str | Path, stem: str) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"smoke-{stem}.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    (out / f"smoke-{stem}.md").write_text(render_md(rep, stem), encoding="utf-8")
    return out / f"smoke-{stem}.json"


def _episodes_arg(s: str | None):
    if not s:
        return None
    return [tuple(int(v) for v in item.split(":")) for item in s.split(",")]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="checkpoint path, 'oracle' or 'nominal'")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--warm-start", choices=("hover", "ref"), default="hover")
    ap.add_argument("--episodes", help="subset 'p:r,p:r' (output marked partial)")
    ap.add_argument("--T-s", type=float, help="episode length override (output marked partial)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--threads", type=int, default=1, help="torch threads per episode")
    ap.add_argument("--out", default=str(DEFAULT_OUT_DIR))
    a = ap.parse_args(argv)
    try:
        if a.ckpt not in ("oracle", "nominal") and not Path(a.ckpt).exists():
            raise FileNotFoundError(f"checkpoint {a.ckpt} not found")
        settings = load_settings(a.config)
        eps = _episodes_arg(a.episodes)
        rep = run_smoke(a.ckpt, settings, warm_start=a.warm_start, episodes=eps, T_s=a.T_s,
                        workers=a.workers, threads=a.threads)
        path = write(rep, a.out, stem_of(a.ckpt, a.warm_start, partial=not rep["full"]))
    except (OSError, ValueError, KeyError) as exc:
        print(f"smoke: error: {exc}", file=sys.stderr)
        return 1
    print(f"{path}: {rep['n_crashes']}/{rep['n_episodes']} crashes ({rep['model']}, warm start {rep['warm_start']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
