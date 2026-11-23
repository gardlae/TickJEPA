"""Action-response check of a dynamics model against the true simulator (L-23; D-036 pending).

CLI::

    python3 -m latmpc.analysis.response --ckpt <pt | nominal> --data <h5> [--split test] [--n 1000] \
        [--out results/response]

Why: a model that is accurate open loop on expert data can still ignore its inputs (in expert data the
thrust tracks m_true g, so "thrust has no effect" fits well; see the 2026-11-09 G1 preview diagnosis).
MPC needs the model's response to a changed action. This tool perturbs the action of N windows, rolls the
model out, and divides the model's response by the TRUE-parameter response.

Windows: ``--n`` (default 1000) evenly strided windows of the split, H = 10, a 20-step future.
Perturbations (the same for the model and the truth; clamped to the nominal [a_min, a_max]):

* collective: ``a_fut + 0.3 N`` on all four motors, for all 20 steps (an ABSOLUTE step, not relative to the
  history thrust);
* roll: ``a_fut + 0.3 N * (+1, +1, -1, -1)`` (the tau_x row of ``_MIX``) for the first 5 steps only.

Responses: collective = change of the world z position at k = 10 and 20; roll = the body-x component of
``so3_log(R_base^T R_pert)`` at k = 5 and 10. The ratio is model response / truth response per window.
Truth: ``QuadSim`` batched with each window's own episode parameters (the h5 episode attrs), RK4 at 5 ms, the
motor-lag state started by running the exact lag over ``a_hist`` from hover (as ``ExactQuadModel``).

Report per mass tercile (windows by that window's true mass): the median ratio; the slope of
``log(ratio)`` against ``log(m / 1.3)`` over the windows with ratio > 0 (1.3 kg is the nominal mass); the
fraction of windows with the same sign as the truth. Only windows with ``|truth| >= 1 %`` of the median
``|truth|`` count (the others give unstable ratios); the counts are reported.

No manifest row and no pass/fail field: the gate thresholds are D-036's to set. For reference only, the
critic's proposal was: collective ratio in [0.8, 1.25] per tercile, |slope| < 0.3, sign agreement >= 95 %.

[assume] list
-------------
* The perturbation is clamped to the NOMINAL motor limits for both model and truth (the planner does the
  same); the truth sim clamps again to the episode's own limits (equal in the default data recipe).
* Terciles are quantile cuts of the evaluated windows' true masses (equal counts), not fixed mass bands.
* The model runs in its own dtype (float32 for checkpoints); the truth runs in float64.
* ``nominal`` is ``NominalPhysics`` (RK4, lag, drag with the nominal parameters).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Callable, Sequence

import h5py
import numpy as np
import torch
from torch import Tensor

from latmpc import manifest as mf
from latmpc.data.dataset import windows
from latmpc.sim.quad import QuadParams, QuadSim, load_nominal
from latmpc.utils import so3_log, vec9_to_mat

DEFAULT_OUT_DIR = mf.EXPERIMENT_DIR / "results" / "response"
STEP_N = 0.3                    # N per motor
ROLL_STEPS = 5
ROLL_SIGN = (1.0, 1.0, -1.0, -1.0)       # tau_x row of _MIX
KS = {"collective": (10, 20), "roll": (5, 10)}
M_NOM = 1.3
REFERENCE = ("Reference only (critic's proposal, not a gate; D-036 sets the thresholds): collective ratio "
             "in [0.8, 1.25] per tercile, |slope| < 0.3, sign agreement >= 95 %.")


def select_windows(data: str | Path, n: int = 1000, split: str = "test", H: int = 10, U: int = 20):
    """Evenly strided windows: (dataset, indices, x_hist, a_hist, a_fut), float32 tensors."""
    ds = windows(data, H, U, split=split)
    if len(ds) == 0:
        raise ValueError(f"{data}: no {split} windows for H={H}, U={U}")
    n = len(ds) if n <= 0 else min(int(n), len(ds))
    idx = np.linspace(0, len(ds) - 1, n).round().astype(int)
    xh, ah, af, _ = (torch.stack(t) for t in zip(*[ds[int(i)] for i in idx]))
    return ds, idx, xh, ah, af


def episode_params(data: str | Path, ds, idx: Sequence[int]) -> list[QuadParams]:
    """Each window's episode parameters from the h5 episode attrs."""
    out = []
    with h5py.File(data, "r") as f:
        cache: dict[int, QuadParams] = {}
        for i in idx:
            e = int(ds.index[int(i)][0])
            if e not in cache:
                a = f["episodes"][ds.episode_keys[e]].attrs
                cache[e] = QuadParams(
                    mass=float(a["mass"]), inertia=tuple(float(v) for v in a["inertia"]), arm=float(a["arm"]),
                    kf=float(a["kf"]), km=float(a["km"]), motor_tau=float(a["motor_tau"]),
                    drag=tuple(float(v) for v in a["drag"]), a_min=float(a["a_min"]), a_max=float(a["a_max"]))
            out.append(cache[e])
    return out


def perturb(a_fut: Tensor, a_min: float, a_max: float) -> tuple[Tensor, Tensor]:
    """(collective, roll) perturbed futures (module docstring)."""
    coll = (a_fut + STEP_N).clamp(a_min, a_max)
    roll = a_fut.clone()
    sign = torch.tensor(ROLL_SIGN, dtype=a_fut.dtype, device=a_fut.device)
    roll[:, :ROLL_STEPS] = (a_fut[:, :ROLL_STEPS] + STEP_N * sign).clamp(a_min, a_max)
    return coll, roll


def responses(rollout: Callable[[Tensor, Tensor, Tensor], Tensor], xh: Tensor, ah: Tensor, af: Tensor,
              a_min: float, a_max: float) -> dict[str, Tensor]:
    """{'collective10', 'collective20', 'roll5', 'roll10'} (B,) float64 for one rollout function."""
    coll, roll = perturb(af, a_min, a_max)
    base, pc, pr = rollout(xh, ah, af), rollout(xh, ah, coll), rollout(xh, ah, roll)
    out = {}
    for k in KS["collective"]:
        out[f"collective{k}"] = (pc[:, k - 1, 2] - base[:, k - 1, 2]).double()
    for k in KS["roll"]:
        Rb = vec9_to_mat(base[:, k - 1, 6:15].double())
        Rp = vec9_to_mat(pr[:, k - 1, 6:15].double())
        out[f"roll{k}"] = so3_log(Rb.transpose(1, 2) @ Rp)[:, 0]
    return out


def true_rollout_fn(params: Sequence[QuadParams], dt_sim: float = 5e-3, dt: float = 0.05):
    """Rollout of the TRUE per-window parameters (batched QuadSim; same logic as ExactQuadModel)."""
    sim = QuadSim(list(params), dt_sim=dt_sim)

    def roll(xh: Tensor, ah: Tensor, af: Tensor) -> Tensor:
        xh, ah, af = xh.double(), ah.double(), af.double()
        sim.reset(xh[:, -1])
        e = torch.exp(-dt / sim.motor_tau)
        f = sim.motor_thrust
        for k in range(ah.shape[1]):
            ak = sim.clamp_action(ah[:, k])
            f = ak + (f - ak) * e
        sim.motor_thrust = f
        return torch.stack([sim.step(af[:, j], dt) for j in range(af.shape[1])], 1)
    return roll


def truth_responses(params: Sequence[QuadParams], xh: Tensor, ah: Tensor, af: Tensor, a_min: float,
                    a_max: float, chunk: int = 500) -> dict[str, Tensor]:
    parts: list[dict[str, Tensor]] = []
    for s in range(0, len(xh), chunk):
        sl = slice(s, s + chunk)
        parts.append(responses(true_rollout_fn(params[sl]), xh[sl], ah[sl], af[sl], a_min, a_max))
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


@torch.no_grad()
def model_responses(model, xh: Tensor, ah: Tensor, af: Tensor, a_min: float, a_max: float,
                    chunk: int = 500) -> dict[str, Tensor]:
    parts = [responses(model.rollout, xh[s:s + chunk], ah[s:s + chunk], af[s:s + chunk], a_min, a_max)
             for s in range(0, len(xh), chunk)]
    return {k: torch.cat([p[k] for p in parts]) for k in parts[0]}


def ratio_stats(model_r: Tensor, true_r: Tensor, mass: np.ndarray) -> dict:
    """Median ratio, log-log slope vs mass, sign agreement over the windows with |truth| >= 1 % of the median."""
    dm, dt = model_r.double().numpy(), true_r.double().numpy()
    thr = 0.01 * np.median(np.abs(dt))
    use = np.abs(dt) >= thr
    out = {"n": int(len(dt)), "n_used": int(use.sum())}
    if not use.any():
        return {**out, "ratio_median": None, "slope": None, "sign_agree": None, "n_slope": 0}
    r = dm[use] / dt[use]
    out["ratio_median"] = float(np.median(r))
    out["sign_agree"] = float(np.mean(np.sign(dm[use]) == np.sign(dt[use])))
    pos = r > 0
    lm = np.log(mass[use][pos] / M_NOM)
    out["n_slope"] = int(pos.sum())
    out["slope"] = float(np.polyfit(lm, np.log(r[pos]), 1)[0]) if pos.sum() >= 3 and np.ptp(lm) > 0 else None
    return out


def terciles(mass: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """[(label, boolean mask)] for the low / mid / high mass thirds (quantile cuts)."""
    lo, hi = np.quantile(mass, [1 / 3, 2 / 3])
    cuts = ((mass <= lo), (mass > lo) & (mass <= hi), (mass > hi))
    names = ("low", "mid", "high")
    return [(f"{nm} (m {mass[m].min():.2f}-{mass[m].max():.2f} kg)" if m.any() else f"{nm} (empty)", m)
            for nm, m in zip(names, cuts)]


def action_response(model, data: str | Path, n: int = 1000, split: str = "test") -> dict:
    """The full report dict for ``model`` (any DynamicsModel) on ``data``."""
    nom = load_nominal()
    ds, idx, xh, ah, af = select_windows(data, n, split)
    params = episode_params(data, ds, idx)
    mass = np.array([p.mass for p in params])
    truth = truth_responses(params, xh, ah, af, nom.a_min, nom.a_max)
    resp = model_responses(model, xh, ah, af, nom.a_min, nom.a_max)
    rep = {"model": getattr(model, "name", type(model).__name__), "split": split, "n_windows": int(len(idx)),
           "step_N": STEP_N, "roll_steps": ROLL_STEPS, "H": int(xh.shape[1]), "U": int(af.shape[1]),
           "reference": REFERENCE, "metrics": {}}
    for key in truth:
        groups = {"all": ratio_stats(resp[key], truth[key], mass)}
        for label, m in terciles(mass):
            if m.any():
                groups[label] = ratio_stats(resp[key][torch.as_tensor(m)], truth[key][torch.as_tensor(m)], mass[m])
        rep["metrics"][key] = groups
    return rep


def _f(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


def render_md(rep: dict, title: str = "") -> str:
    L = [f"# Action response: {title or rep['model']}", "",
         f"Model `{rep['model']}`, split `{rep['split']}`, {rep['n_windows']} windows (H = {rep['H']}, U = {rep['U']}). "
         f"Collective: +{rep['step_N']} N per motor for {rep['U']} steps (absolute), z response. "
         f"Roll: +-{rep['step_N']} N on the tau_x pairs for {rep['roll_steps']} steps, body-x rotation. "
         "Ratio = model response / true-parameter response (QuadSim, per-window episode parameters).", "",
         rep["reference"], "", "No pass/fail is stated here.", ""]
    for key, groups in rep["metrics"].items():
        L += [f"## {key}", "", "| mass group | n used / n | median ratio | slope (log ratio vs log m/1.3) | sign agreement |",
              "| --- | --- | --- | --- | --- |"]
        for g, s in groups.items():
            L.append(f"| {g} | {s['n_used']} / {s['n']} | {_f(s['ratio_median'])} | {_f(s['slope'])} | "
                     f"{'n/a' if s['sign_agree'] is None else format(100 * s['sign_agree'], '.1f') + ' %'} |")
        L.append("")
    return "\n".join(L)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="checkpoint .pt or 'nominal'")
    ap.add_argument("--data", required=True, help="dataset .h5")
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--n", type=int, default=1000, help="evenly strided windows (0 = all)")
    ap.add_argument("--out", default=str(DEFAULT_OUT_DIR), help="output directory (JSON + md)")
    a = ap.parse_args(argv)
    from latmpc.train import load_model
    model = load_model(a.ckpt)
    rep = action_response(model, a.data, a.n, a.split)
    rep.update(ckpt=str(a.ckpt), data=str(a.data), git=mf.git_state())
    stem = "nominal" if str(a.ckpt) == "nominal" else Path(a.ckpt).stem
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"response-{stem}.json").write_text(json.dumps(rep, indent=1) + "\n", encoding="utf-8")
    (out / f"response-{stem}.md").write_text(render_md(rep, stem), encoding="utf-8")
    c = rep["metrics"]["collective10"]["all"]
    print(f"{out / ('response-' + stem + '.json')}: collective k=10 median ratio {_f(c['ratio_median'])}, "
          f"slope {_f(c['slope'])}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
