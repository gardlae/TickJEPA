#!/usr/bin/env python3
"""Run the closed-loop harness WITHOUT the JEPA model: NominalPhysics or your own model.

  python3 examples/harness_without_our_model.py                       # NominalPhysics, QUANTILE clock
  python3 examples/harness_without_our_model.py --model user          # the toy model defined below
  python3 examples/harness_without_our_model.py --clock CONSTANT --trace examples/timing-card/orin-nano/MAXN_SUPER/exact/<file>.csv
  python3 examples/harness_without_our_model.py --json                # one JSON summary line at the end

What it shows
-------------
* Any object with ``name``, ``rollout(x_hist, a_hist, a_fut)`` and ``cost_per_rollout_step()``
  satisfies :class:`latmpc.models.api.DynamicsModel` and can plan inside MPPI
  (``latmpc.runtime.loop.run_episode``). ``UserRigidBody`` below is such a model, written from
  scratch (no training, no checkpoint): rigid-body equations with the nominal mass, inertia and
  motor mixer, explicit Euler, and NO motor lag, NO drag and NO gyroscopic term. It is
  deliberately simpler than the plant, so expect it to track worse than ``NominalPhysics``.
* The latency layer: a latency trace (synthetic, from the injector ``latmpc.runtime.inject``, or a
  recorded timing-card CSV with ``--trace``) is turned into a clock (``latmpc.runtime.clock``):
  CONSTANT charges the trace mean, QUANTILE a trace quantile (``--q``, default p95), REPLAY the
  trace row by row. Each episode is run twice, PAIRED (same reference, same seed): once under a
  zero-latency clock (the ideal loop) and once under the chosen clock.

Printed per episode: RMSE position error (m), miss rate (fraction of planner calls whose charged
latency exceeds the 10 ms deadline), stale fraction (ticks executing an outdated plan).
CPU only, deterministic given ``--seed``; nothing is written to any manifest. The numbers are a
demonstration of the harness, not results.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

# In the release tree this file lives in examples/; make the sibling latmpc/ importable without
# an install (an editable install from `make venv`, or PYTHONPATH, works too).
_ROOT = Path(__file__).resolve().parents[1]
if (_ROOT / "latmpc").is_dir() and str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import torch  # noqa: E402

from latmpc.models.api import DynamicsModel  # noqa: E402
from latmpc.models.baselines import NominalPhysics  # noqa: E402
from latmpc.plan.mppi import MPPIConfig  # noqa: E402
from latmpc.plan.sched import Fixed  # noqa: E402
from latmpc.runtime import clock as ck  # noqa: E402
from latmpc.runtime import inject  # noqa: E402
from latmpc.runtime.loop import STEP_TICKS, TICK_DT, episode_reference, run_episode  # noqa: E402
from latmpc.sim.quad import G, QuadParams, load_nominal  # noqa: E402
from latmpc.utils import so3_exp  # noqa: E402


# --------------------------------------------------------------------------- a user model


class UserRigidBody:
    """A minimal user-written DynamicsModel (see the module docstring for what it leaves out).

    State layout: p(0:3), v(3:6), R row-major (6:15), body rates w(15:18).
    Alignment: ``x_hist[:, -1]`` is the current state and ``a_fut[:, j]`` (4 motor thrusts, N)
    is applied during model step ``j`` (50 ms) and produces output state ``j``.
    """

    name = "user_rigid_body"

    def __init__(self, params: QuadParams | None = None, dt: float = 0.05, substeps: int = 5):
        p = params or load_nominal()
        self.m, self.dt, self.n = float(p.mass), float(dt), int(substeps)
        self.inv_J = torch.tensor([1.0 / j for j in p.inertia], dtype=torch.float64)
        d = p.arm / math.sqrt(2.0)
        # [F_z, tau_x, tau_y, tau_z] = f @ mix.T  (X configuration, latmpc.sim.quad docstring)
        self.mix = torch.tensor([[1.0, 1.0, 1.0, 1.0],
                                 [d, d, -d, -d],
                                 [-d, d, d, -d],
                                 [p.km, -p.km, p.km, -p.km]], dtype=torch.float64)
        self.action_bounds = (p.a_min, p.a_max)   # optional: MPPI clamps its samples to these

    @torch.no_grad()
    def rollout(self, x_hist, a_hist, a_fut):
        dtype = x_hist.dtype
        x = x_hist[:, -1].double()
        p, v, R, w = x[:, 0:3], x[:, 3:6], x[:, 6:15].reshape(-1, 3, 3), x[:, 15:18]
        mix, inv_J = self.mix.to(x.device), self.inv_J.to(x.device)
        h = self.dt / self.n
        e3 = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64, device=x.device)
        out = []
        for k in range(a_fut.shape[1]):
            u = a_fut[:, k].double() @ mix.T                     # (B, 4): F_z, tau
            for _ in range(self.n):
                acc = R[:, :, 2] * (u[:, :1] / self.m) - G * e3   # thrust along body z, gravity
                p = p + h * v
                v = v + h * acc
                R = R @ so3_exp(h * w)
                w = w + h * u[:, 1:4] * inv_J
            out.append(torch.cat((p, v, R.reshape(-1, 9), w), -1))
        return torch.stack(out, 1).to(dtype)

    def cost_per_rollout_step(self) -> dict:
        return {"flops": 200 * self.n, "params": 0}


# --------------------------------------------------------------------------- the harness


def build_model(kind: str, dt_sim: float) -> DynamicsModel:
    if kind == "nominal":
        model = NominalPhysics(dt_sim=dt_sim)
    elif kind == "user":
        model = UserRigidBody()
    else:
        raise SystemExit(f"--model must be nominal or user, got {kind!r}")
    if not isinstance(model, DynamicsModel):          # structural check of the protocol
        raise SystemExit(f"{type(model).__name__} does not satisfy DynamicsModel")
    return model


def latency_trace(a) -> ck.Trace:
    if a.trace:
        return ck.read_trace(a.trace)                  # a timing-card / trace CSV
    # Synthetic, bursty: p95 = lam * deadline, miss rate m, mean miss-run length (calls).
    return inject.from_envelope(200, lam=a.lam, m=a.miss, mean_run=a.mean_run, seed=a.seed)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", choices=("nominal", "user"), default="nominal")
    ap.add_argument("--clock", choices=("CONSTANT", "QUANTILE", "REPLAY"), default="QUANTILE")
    ap.add_argument("--q", type=float, default=0.95, help="QUANTILE clock quantile")
    ap.add_argument("--trace", default=None, help="latency CSV (timing card or trace); default synthetic")
    ap.add_argument("--lam", type=float, default=1.5, help="synthetic trace: p95 / deadline")
    ap.add_argument("--miss", type=float, default=0.1, help="synthetic trace: miss rate")
    ap.add_argument("--mean-run", type=float, default=2.0, help="synthetic trace: mean miss run (calls)")
    ap.add_argument("--episodes", type=int, default=3)
    ap.add_argument("--T", type=float, default=2.0, help="episode length (s)")
    ap.add_argument("--S", type=int, default=64)
    ap.add_argument("--U", type=int, default=10)
    ap.add_argument("--dt-sim", type=float, default=0.025, help="NominalPhysics RK4 substep (s)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--json", action="store_true", help="print one JSON summary line at the end")
    a = ap.parse_args(argv)

    torch.set_num_threads(max(1, min(4, torch.get_num_threads())))
    t0 = time.perf_counter()
    nom = load_nominal()
    model = build_model(a.model, a.dt_sim)
    # MPPI settings of configs/episode_smoke.yaml (small, CPU-friendly).
    cfg = MPPIConfig(S=a.S, U=a.U, lam=100.0, chunk=32, use_cuda_graphs=False, cost_norm=False)
    trace = latency_trace(a)
    kw = {"q": a.q} if a.clock == "QUANTILE" else {}
    clock = ck.make_clock(a.clock, trace, **kw)
    ideal = ck.make_clock("CONSTANT", inject.constant(1, 0.0))
    n_ref = int(round(a.T / TICK_DT)) + STEP_TICKS * (a.U + 2) + 1
    print(f"model={model.name} clock={a.clock} trace: n={len(trace)} "
          f"mean={trace.latency_s.mean() * 1e3:.2f} ms p95={trace.stats()['p95'] * 1e3:.2f} ms")
    rows = []
    for ep in range(a.episodes):
        ref, _ = episode_reference({"ref_seed": a.seed + ep}, n_ref, nom)
        res = {}
        for label, c in (("ideal", ideal), (a.clock.lower(), clock)):
            r = run_episode(model, cfg, Fixed(a.S, a.U), c, ref, nom, seed=a.seed + ep, T_s=a.T,
                            warm_start="hover")
            m = r.metrics
            res[label] = {"rmse_pos": m["rmse_pos"], "miss_rate": m["miss_rate"],
                          "stale_frac": m["stale_frac"], "n_calls": m["n_calls"]}
        rows.append({"episode": ep, **res})
        lat = res[a.clock.lower()]
        print(f"episode {ep}: ideal rmse_pos {res['ideal']['rmse_pos']:.3f} m | "
              f"{a.clock} rmse_pos {lat['rmse_pos']:.3f} m, miss rate {lat['miss_rate']:.2f}, "
              f"stale {lat['stale_frac']:.2f} ({lat['n_calls']} calls)")
    wall = time.perf_counter() - t0
    ok = all(math.isfinite(r[k]["rmse_pos"]) for r in rows for k in r if k != "episode")
    print(f"done in {wall:.1f} s (demonstration numbers, not results)")
    if a.json:
        print(json.dumps({"model": model.name, "clock": a.clock, "wall_s": wall, "episodes": rows}))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
