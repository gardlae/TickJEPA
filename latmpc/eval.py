"""Open-loop evaluation of a dynamics model on held-out windows (DESIGN §3.3 metrics).

CLI::

    python3 -m latmpc.eval --ckpt <runs/train/...pt | nominal | nominal_mhat> --data <h5> \
        [--split test] [--K 60] [--max-windows N] [--batch 512] [--seed 0] \
        [--manifest PATH] [--out DIR]

For every window ``(x_hist, a_hist, a_fut, x_fut)`` of ``windows(h5, H, K, split)``
the model rolls out the K recorded actions from the history; errors are taken against
the recorded states at k = 1..K (k = model steps of 0.05 s; K = 60 is 3 s).

Metrics, per k (all windows pooled)
-----------------------------------
* ``pos_rmse[k]   = sqrt(mean_n ||p_hat - p||^2)``           (m)
* ``vel_rmse[k]   = sqrt(mean_n ||v_hat - v||^2)``           (m/s)
* ``att_deg[k]    = mean_n angle(R_hat^T R)``, ``att_rms_deg[k]`` its RMS; the angle is
  the norm of the SO(3) log (``latmpc.utils.rotation_angle_deg``), degrees.
* Compounding ratio and error growth, as SkyJEPA defines them (Eq. 28-30, re-read from
  arXiv 2606.23444 on 2026-11-09; this replaces the earlier [assume] definitions)::

      e_k     = sqrt(||x_hat_k - x_k||^2 / D_s)        (Eq. 28, per window; D_s = 18 here)
      CR_k    = E[e_k, rollout] / E[e_k, TF]           (Eq. 29)
      ER_k    = E[e_k - e_{k-1}],  e_0 = 0             (Eq. 30)

  where "rollout" is the open-loop K-step rollout and "TF" (teacher forced) is the
  one-step prediction of x_k from the TRUE history ending at step k-1 (the same
  ``rollout`` call with U = 1). D_s = 18, the dimension of SkyJEPA's own state
  (Eq. 2: p, v, R as 9 entries, omega; confirmed in the L-06d review). [assume] the
  expectation is the mean over windows, and e_0 = 0 (the start state is given).

Outputs: ``<out>/<name>-<model>-<run id>.json`` (config, per-k curves, CR/ER, summary) and
a ``.md`` table beside it; one ``eval`` manifest row with ``model``, ``U = K``,
``rmse_pos = pos_rmse[K]``, ``rmse_att = att_rms_deg[K]`` (degrees), ``wall_s``, and
``notes`` (CR_K, ER_K, vel_rmse[K], number of windows, checkpoint run id, results path).

[assume] list
-------------
* Windows are float32 for every model (NominalPhysics included); the error is computed
  in float64.
* ``--max-windows`` keeps an evenly strided, deterministic subset (no RNG); ``seed`` only
  seeds torch for models that might use randomness (none do).
* The eval config hash covers the checkpoint path (or "nominal" / "nominal_mhat"), data path, split,
  H, K, max_windows and batch.
* L-42: ``--ckpt nominal_mhat`` evaluates ``NominalMhatPhysics`` (``latmpc.models.baselines``: the
  nominal platform with the per-window history mass estimate m_hat, D-036 a ablation); its manifest
  ``model`` is ``nominal_mhat`` and, like ``nominal``, it has no training run.
* The row's ``git_commit``/``dirty`` are those at the start of the eval (``git_start``); if
  HEAD moved during the run, ``notes`` ends with ``git_moved=<start>..<end>``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch

from latmpc import manifest as mf
from latmpc.config import BaseConfig, config_hash, to_dict
from latmpc.data.dataset import windows
from latmpc.train import load_model
from latmpc.utils import rotation_angle_deg, seed_all, vec9_to_mat

DEFAULT_OUT_DIR = mf.EXPERIMENT_DIR / "runs" / "eval"
NO_CKPT_MODELS = ("nominal", "nominal_mhat")     # --ckpt values that name a model, not a file


def _load(ckpt: str, device: str = "cpu"):
    """``load_model`` plus L-42's ``nominal_mhat`` (NominalMhatPhysics)."""
    if str(ckpt) == "nominal_mhat":
        from latmpc.models.baselines import NominalMhatPhysics
        return NominalMhatPhysics(device=device)
    return load_model(ckpt, device)


@dataclasses.dataclass
class EvalConfig(BaseConfig):
    name: str = "eval"
    seed: int = 0
    ckpt: str = "nominal"
    data: str = ""
    split: str = "test"
    H: int = 10
    K: int = 60
    max_windows: int = 0            # 0 = all
    batch: int = 512
    device: str = "cpu"


def ratios(e_roll: np.ndarray, e_tf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SkyJEPA Eq. 29-30 from mean per-step errors of shape (K,): CR_k = e_roll_k / e_tf_k,
    ER_k = e_roll_k - e_roll_{k-1} with e_roll_0 = 0 (module docstring)."""
    e_roll = np.asarray(e_roll, dtype=np.float64)
    cr = e_roll / np.maximum(np.asarray(e_tf, dtype=np.float64), 1e-12)
    er = np.diff(np.concatenate(([0.0], e_roll)))
    return cr, er


def _state_err(xp: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Eq. 28 per window and step: sqrt(||x_hat - x||^2 / D_s), shape (B, K)."""
    return (((xp - x) ** 2).sum(-1) / x.shape[-1]).sqrt()


def teacher_forced(model, xh, ah, af, xf) -> torch.Tensor:
    """One-step predictions of x_k from the true history ending at k-1, for k = 1..K: (B, K, D)."""
    B, H, _ = xh.shape
    K = af.shape[1]
    xs = torch.cat((xh, xf), 1)          # states at steps 1-H .. K
    acts = torch.cat((ah, af), 1)        # a[j] applies over [t_j, t_j+1)
    xh_k = torch.stack([xs[:, k - 1:k - 1 + H] for k in range(1, K + 1)], 1)    # (B,K,H,18)
    ah_k = torch.stack([acts[:, k - 1:k - 1 + H] for k in range(1, K + 1)], 1)  # (B,K,H,4)
    af_k = af.unsqueeze(2)                                                       # (B,K,1,4)
    pred = model.rollout(xh_k.reshape(B * K, H, -1), ah_k.reshape(B * K, H, -1),
                         af_k.reshape(B * K, 1, -1))
    return pred.reshape(B, K, -1)


@torch.no_grad()
def open_loop_errors(model, ds, batch: int = 512, max_windows: int = 0, device: str = "cpu") -> dict:
    """Per-k error curves of ``model`` over the windows of ``ds`` (module docstring)."""
    n = len(ds)
    idx = np.arange(n)
    if max_windows and n > max_windows:
        idx = np.linspace(0, n - 1, int(max_windows)).round().astype(np.int64)
    sp = sv = sa = sa2 = se = st = None
    count = 0
    for s in range(0, len(idx), batch):
        items = [ds[int(i)] for i in idx[s:s + batch]]
        xh, ah, af, xf = (torch.stack(t).to(device) for t in zip(*items))
        xp = model.rollout(xh, ah, af).double()
        xf = xf.double()
        ep = ((xp[..., 0:3] - xf[..., 0:3]) ** 2).sum(-1).sum(0)
        ev = ((xp[..., 3:6] - xf[..., 3:6]) ** 2).sum(-1).sum(0)
        ang = rotation_angle_deg(vec9_to_mat(xp[..., 6:15]), vec9_to_mat(xf[..., 6:15]))
        er_roll = _state_err(xp, xf).sum(0)
        er_tf = _state_err(teacher_forced(model, xh, ah, af, xf).double(), xf).sum(0)
        se = er_roll if se is None else se + er_roll
        st = er_tf if st is None else st + er_tf
        sp = ep if sp is None else sp + ep
        sv = ev if sv is None else sv + ev
        sa = ang.sum(0) if sa is None else sa + ang.sum(0)
        sa2 = (ang ** 2).sum(0) if sa2 is None else sa2 + (ang ** 2).sum(0)
        count += xh.shape[0]
    if count == 0:
        raise ValueError("no evaluation windows")
    out = {"n_windows": count,
           "pos_rmse": (sp / count).sqrt().cpu().numpy(),
           "vel_rmse": (sv / count).sqrt().cpu().numpy(),
           "att_deg": (sa / count).cpu().numpy(),
           "att_rms_deg": (sa2 / count).sqrt().cpu().numpy()}
    out["e_rollout"] = (se / count).cpu().numpy()      # Eq. 28, mean over windows
    out["e_tf"] = (st / count).cpu().numpy()
    out["CR"], out["ER"] = ratios(out["e_rollout"], out["e_tf"])
    return out


def _markdown(res: dict, K: int) -> str:
    ks = [k for k in (1, 5, 10, 20, 40, 60) if k <= K]
    if K not in ks:
        ks.append(K)
    lines = [f"# Open-loop eval: {res['model']} ({res['run_id']})", "",
             f"Data `{res['config']['data']}`, split `{res['config']['split']}`, "
             f"{res['n_windows']} windows, H = {res['config']['H']}, K = {K}. "
             "e_k, CR_k and ER_k follow SkyJEPA Eq. 28-30 (latmpc/eval.py).", "",
             "| k | pos RMSE (m) | vel RMSE (m/s) | att mean (deg) | att RMS (deg) | e_k rollout | e_k TF | CR_k | ER_k |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    c = res["curves"]
    for k in ks:
        i = k - 1
        lines.append(f"| {k} | {c['pos_rmse'][i]:.4g} | {c['vel_rmse'][i]:.4g} | {c['att_deg'][i]:.4g} | "
                     f"{c['att_rms_deg'][i]:.4g} | {c['e_rollout'][i]:.4g} | {c['e_tf'][i]:.4g} | {c['CR'][i]:.4g} | {c['ER'][i]:.4g} |")
    return "\n".join(lines) + "\n"


def evaluate(cfg: EvalConfig, *, manifest_path: str | Path = mf.DEFAULT_MANIFEST,
             out_dir: str | Path | None = None) -> dict:
    """Run the evaluation, write JSON + markdown, append one ``eval`` row. Returns the results."""
    t0 = time.perf_counter()
    git0 = mf.git_state()               # the commit the run starts on (manifest git_start)
    seed_all(cfg.seed)
    run_id = mf.new_run_id()
    model = _load(cfg.ckpt, cfg.device)
    train_run = ""
    if cfg.ckpt not in NO_CKPT_MODELS:
        train_run = torch.load(cfg.ckpt, map_location="cpu", weights_only=False).get("run_id", "")
    ds = windows(cfg.data, cfg.H, cfg.K, split=cfg.split)
    err = open_loop_errors(model, ds, cfg.batch, cfg.max_windows, cfg.device)
    K = cfg.K
    out = Path(out_dir) if out_dir is not None else DEFAULT_OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    stem = out / f"{cfg.name}-{model.name}-{run_id}"
    res = {"run_id": run_id, "model": model.name, "config": to_dict(cfg),
           "config_hash": config_hash(cfg), "train_run_id": train_run,
           "n_windows": err["n_windows"], "cost": model.cost_per_rollout_step(),
           "curves": {k: [float(x) for x in v] for k, v in err.items() if k != "n_windows"},
           "at_K": {k: float(v[K - 1]) for k, v in err.items() if k != "n_windows"}}
    res["cost"] = {k: v for k, v in res["cost"].items() if not isinstance(v, dict)}
    Path(f"{stem}.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    Path(f"{stem}.md").write_text(_markdown(res, K), encoding="utf-8")
    wall = time.perf_counter() - t0
    a = res["at_K"]
    notes = (f"K={K}; CR={a['CR']:.6g}; ER={a['ER']:.6g}; e_rollout={a['e_rollout']:.6g}; "
             f"e_tf={a['e_tf']:.6g}; vel_rmse={a['vel_rmse']:.6g}; att_mean_deg={a['att_deg']:.6g}; "
             f"windows={err['n_windows']}; split={cfg.split}; train_run={train_run or 'none'}; "
             f"results={stem}.json; rmse_att in degrees")
    mf.append_row({"run_id": run_id, "kind": "eval", "seed": cfg.seed, "device": cfg.device,
                   "model": model.name, "U": K, "rmse_pos": a["pos_rmse"], "rmse_att": a["att_rms_deg"],
                   "wall_s": round(wall, 3), "notes": notes}, manifest_path, cfg=cfg, git_start=git0)
    res["results_path"] = f"{stem}.json"
    return res


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="checkpoint .pt, 'nominal' or 'nominal_mhat'")
    ap.add_argument("--data", required=True)
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--K", type=int, default=60)
    ap.add_argument("--H", type=int, default=10)
    ap.add_argument("--max-windows", type=int, default=0)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--name", default="eval")
    ap.add_argument("--manifest", default=str(mf.DEFAULT_MANIFEST))
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    cfg = EvalConfig(name=a.name, seed=a.seed, ckpt=a.ckpt, data=a.data, split=a.split, H=a.H, K=a.K,
                     max_windows=a.max_windows, batch=a.batch, device=a.device)
    r = evaluate(cfg, manifest_path=a.manifest, out_dir=a.out)
    at = r["at_K"]
    print(f"{r['run_id']} {r['model']} k={a.K}: pos {at['pos_rmse']:.4g} m, att {at['att_rms_deg']:.4g} deg, "
          f"CR {at['CR']:.4g}; {r['results_path']}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
