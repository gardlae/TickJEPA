"""JEPA latent-health diagnostic: per-dimension std, participation ratio, SIGReg, zero-latent prober.

CLI::

    python3 -m latmpc.analysis.latent_diag --ckpt <jepa .pt> --data <h5> [--split test] [--n 2000] \
        [--seed 0] [--probe-steps 400] [--probe-batch 256] [--out <file.md | file.json>]

Why: until 2026-11-09 ``sigreg()`` lacked the Epps-Pulley 2N factor and the latent collapsed in a
scratch check; the fix (PR #26) is necessary, not shown sufficient
(notes/outputs/discussions/2026-11-09-skyjepa-forks-and-reimplementations.md §5a-b). This tool runs the
checks §5a proposed on a trained checkpoint.

The checkpoint is loaded as ``latmpc.eval`` loads it (``latmpc.train.load_model``; the train run ID
is read from the file); only ``jepa`` checkpoints are accepted. Up to ``--n`` windows of ``--split``
(H and U from the checkpoint's config) are encoded into latents s = Enc(x_hist), shape (n, D).
Reported:

* the per-dimension std of the latents: min, median, max (all D values in the JSON);
* the participation ratio PR = (sum_i lambda_i)^2 / sum_i lambda_i^2 of the latent covariance, and
  D (PR = 1: one direction holds all the variance; PR = D: isotropic);
* ``sigreg()`` of ``models/jepa.py`` on those latents, 2N-scaled (the training loss's convention,
  N = n here) and unscaled, beside the same statistic, with the same projections, for N(0, I)
  samples and for a constant latent of the same shape (computed, not quoted);
* a zero-latent prober control (``--probe-steps`` > 0; 0 skips it). One freshly initialised
  ``PIProber`` is copied twice; ``fit_prober`` fits each copy for the same steps on the same
  training-split batches, one on the frozen JEPA's latents and one on all-zero latents (a stand-in
  whose ``latents()`` returns zeros, so psi sees no information). Both held-out Eq. 17 losses are
  reported, on the n windows above, with the untrained prober's loss. Beating this control rules
  out total collapse only: any latents that vary with x_hist give psi something to fit, and a
  randomly initialised encoder beat it by a wide margin (scratch checks in the 2026-11-09 review,
  not manifest runs). The margin is not evidence of learned content.
  The control always uses the paper-form ``PIProber()``: for a checkpoint with L-23 ``prober_opts``
  (``jepa_p2``/``jepa_p4``) it measures the latent against the published prober, not against
  the flagged one.

Output: Markdown, or JSON when ``--out`` ends in ``.json``; without ``--out`` the Markdown goes to
stdout. Nothing is appended to the manifest: this diagnoses an existing run and is not a run. The
output names the checkpoint, its train run ID, the data file and the current ``git_state()``.

[assume] list
-------------
* The latents are the encoder outputs Enc(x_hist), (n, D). Training applies SIGReg to the
  predicted latents (T, B, D) averaged over T (models/jepa.py); the encoder output is the
  representation the predictor and the prober start from.
* The window subset is evenly strided and deterministic, as ``eval.py --max-windows``. ``--seed``
  seeds the SIGReg projections, the N(0, I) reference (seed + 1) and the prober control
  (initialisation and batch order), not the subset.
* std is the sample std (ddof 1), the covariance uses ddof 1, and the median of an even count is
  the mean of the middle two. PR is n/a (JSON null) when the covariance is zero.
* SIGReg is computed over all n latents at once (B = n). The scaled value is O(1) (about 1.05) for
  N(0, I) and grows like B when collapsed, so it is not comparable with a training-batch value at
  another B; the references are computed at the same B with the same projections.
* Prober control: ``fit_prober``'s defaults are replaced by the checkpoint config's ``prober_lr``,
  ``weight_decay`` and ``clip``; batch ``min(--probe-batch, training windows)``. The checkpoint's
  own prober is not used. The "untrained" loss is the copy before fitting, on zero latents (psi's
  last layer is zero-initialised, so it is then the nominal physics integrator whatever it sees).
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from latmpc import manifest as mf
from latmpc.config import from_dict
from latmpc.data.dataset import windows
from latmpc.models.jepa import JEPA, sigreg
from latmpc.models.prober import JEPAModel, PIProber, fit_prober
from latmpc.train import TrainConfig, load_model


class ZeroLatents(nn.Module):
    """Stands in for the JEPA in ``fit_prober``: ``latents()`` of the JEPA's shape, all zero."""

    def __init__(self, dim: int):
        super().__init__()
        self.dim = int(dim)

    def latents(self, x_hist: Tensor, a_hist: Tensor, a_fut: Tensor) -> Tensor:
        return x_hist.new_zeros(x_hist.shape[0], a_fut.shape[1] + 1, self.dim)


def load_jepa(ckpt: str | Path) -> tuple[JEPA, TrainConfig, dict]:
    """(JEPA, its TrainConfig, the raw checkpoint) via ``load_model``, as ``latmpc.eval`` loads it."""
    if str(ckpt) == "nominal":
        raise ValueError("latent_diag needs a jepa checkpoint, not 'nominal'")
    blob = torch.load(ckpt, map_location="cpu", weights_only=False)
    if blob.get("model") != "jepa":
        raise ValueError(f"{ckpt}: model {blob.get('model')!r}; latent_diag needs a jepa checkpoint")
    model = load_model(ckpt, "cpu")
    assert isinstance(model, JEPAModel)
    return model.jepa, from_dict(TrainConfig, blob["config"]), blob


def pick(n_available: int, n: int) -> np.ndarray:
    """Evenly strided, deterministic window indices (as ``eval.py --max-windows``)."""
    if n_available == 0:
        raise ValueError("no windows")
    if n and n_available > n:
        return np.linspace(0, n_available - 1, int(n)).round().astype(np.int64)
    return np.arange(n_available)


@torch.no_grad()
def encode(jepa: JEPA, x_hist: Tensor, batch: int = 1024) -> Tensor:
    """Enc(x_hist) for (n, H, 18) histories -> (n, D)."""
    jepa.eval()
    return torch.cat([jepa.encode_state(x_hist[s:s + batch]) for s in range(0, len(x_hist), batch)])


def std_stats(Z: Tensor) -> dict:
    """Per-dimension sample std (ddof 1): min, median, max and all values."""
    sd = Z.double().std(0).numpy() if len(Z) > 1 else np.zeros(Z.shape[1])
    return {"min": float(sd.min()), "median": float(np.median(sd)), "max": float(sd.max()),
            "per_dim": [float(v) for v in sd]}


def participation_ratio(Z: Tensor) -> float | None:
    """(sum lambda)^2 / sum lambda^2 over the eigenvalues of the latent covariance; None if zero."""
    Zd = Z.double()
    Zc = Zd - Zd.mean(0)
    C = Zc.T @ Zc / max(len(Zd) - 1, 1)
    lam = torch.linalg.eigvalsh(C).clamp_min(0.0)
    den = float((lam ** 2).sum())
    return float(lam.sum() ** 2 / den) if den > 0.0 else None


@torch.no_grad()
def sigreg_values(Z: Tensor, n_proj: int, n_knots: int, seed: int) -> dict:
    """``sigreg`` (scaled and unscaled) on Z and on N(0, I) / constant references, same projections."""
    def both(S: Tensor) -> dict:
        g = lambda: torch.Generator().manual_seed(int(seed))
        return {"scaled": float(sigreg(S, n_proj, n_knots, generator=g())),
                "unscaled": float(sigreg(S, n_proj, n_knots, generator=g(), n_scaled=False))}
    gauss = torch.randn(Z.shape, generator=torch.Generator().manual_seed(int(seed) + 1), dtype=Z.dtype)
    return {"B": int(Z.shape[0]), "n_proj": int(n_proj), "n_knots": int(n_knots), "latents": both(Z),
            "gaussian": both(gauss), "constant": both(torch.zeros_like(Z))}


@torch.no_grad()
def heldout_loss(src, prober: PIProber, x_hist: Tensor, a_hist: Tensor, a_fut: Tensor, x_fut: Tensor,
                 batch: int = 512) -> float:
    """Eq. 17 as ``fit_prober`` computes it (sum over the 18 state numbers, mean over windows and
    steps), with the latents of ``src`` (a JEPA or :class:`ZeroLatents`)."""
    prober.eval()
    tot, cnt = 0.0, 0
    for s in range(0, len(x_hist), batch):
        xh, ah, af, xf = (t[s:s + batch] for t in (x_hist, a_hist, a_fut, x_fut))
        lat = src.latents(xh, ah, af)[:, :-1]
        se = ((prober.integrate(xh[:, -1], af, lat) - xf) ** 2).sum(-1)
        tot += float(se.sum())
        cnt += se.numel()
    return tot / cnt


def prober_control(jepa: JEPA, cfg: TrainConfig, ds_train, held: Sequence[Tensor], *, steps: int,
                   batch: int, seed: int) -> dict:
    """Fit one initial prober on the JEPA's latents and a copy on zero latents; held-out losses."""
    if len(ds_train) == 0:
        raise ValueError("no training-split windows for the prober control")
    b = min(int(batch), len(ds_train))
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(int(seed))
        p0 = PIProber()
    zero = ZeroLatents(jepa.pred.head.out_features)
    out = {"steps": int(steps), "batch": b, "lr": cfg.prober_lr, "weight_decay": cfg.weight_decay,
           "clip": cfg.clip, "train_split": "train", "train_windows": len(ds_train),
           "heldout_windows": int(len(held[0])), "loss_untrained": heldout_loss(zero, copy.deepcopy(p0), *held)}
    for name, src in (("jepa", jepa), ("zero", zero)):
        p = copy.deepcopy(p0)
        loader = DataLoader(ds_train, batch_size=b, shuffle=True, drop_last=True,
                            generator=torch.Generator().manual_seed(int(seed)))
        hist = fit_prober(src, p, loader, int(steps), lr=cfg.prober_lr, weight_decay=cfg.weight_decay,
                          clip=cfg.clip)
        m = max(1, min(10, len(hist)))
        out[f"train_loss_final_{name}"] = float(sum(hist[-m:]) / m)
        out[f"loss_{name}"] = heldout_loss(src, p, *held)
    return out


def diagnose(ckpt: str | Path, data: str | Path, *, split: str = "test", n: int = 2000, seed: int = 0,
             probe_steps: int = 400, probe_batch: int = 256) -> dict:
    """Run every check; returns the report dict (module docstring)."""
    jepa, cfg, blob = load_jepa(ckpt)
    ds = windows(data, cfg.H, cfg.U, split=split)
    idx = pick(len(ds), n)
    held = tuple(torch.stack(t) for t in zip(*[ds[int(i)] for i in idx]))
    Z = encode(jepa, held[0])
    commit, dirty = mf.git_state()
    rep = {"tool": "latmpc.analysis.latent_diag", "ckpt": str(ckpt), "train_run_id": blob.get("run_id", ""),
           "config_hash": blob.get("config_hash", ""), "data": str(data), "split": split,
           "n_windows": int(len(idx)), "n_available": len(ds), "H": cfg.H, "U": cfg.U, "seed": int(seed),
           "git_commit": commit, "dirty": dirty, "latent_dim": int(Z.shape[1]), "std": std_stats(Z),
           "participation_ratio": participation_ratio(Z),
           "sigreg": sigreg_values(Z, jepa.n_proj, jepa.n_knots, seed), "prober_control": None}
    if probe_steps > 0:
        rep["prober_control"] = prober_control(jepa, cfg, windows(data, cfg.H, cfg.U, split="train"), held,
                                               steps=probe_steps, batch=probe_batch, seed=seed)
    return rep


def _g(v) -> str:
    return "n/a" if v is None else f"{v:.4g}"


def render_md(r: dict) -> str:
    s, sg, pc = r["std"], r["sigreg"], r["prober_control"]
    L = ["# JEPA latent diagnostic (generated)", "",
         "Generated by `python3 -m latmpc.analysis.latent_diag` (nothing is written to the manifest). "
         "Background: notes/outputs/discussions/2026-11-09-skyjepa-forks-and-reimplementations.md §5a-b.", "",
         f"- checkpoint: `{r['ckpt']}` (train run `{r['train_run_id'] or 'unknown'}`, config hash "
         f"`{r['config_hash'] or 'unknown'}`)",
         f"- data: `{r['data']}`, split `{r['split']}`: {r['n_windows']} of {r['n_available']} windows "
         f"(evenly strided), H = {r['H']}, U = {r['U']}",
         f"- code: git `{r['git_commit'] or 'unknown'}` (dirty: {r['dirty'] or 'unknown'}); seed {r['seed']}", "",
         f"## Latents s = Enc(x_hist) (D = {r['latent_dim']})", "",
         "| quantity | value |", "| --- | --- |",
         f"| per-dimension std, min / median / max | {_g(s['min'])} / {_g(s['median'])} / {_g(s['max'])} |",
         f"| participation ratio (D = {r['latent_dim']}) | {_g(r['participation_ratio'])} |"]
    for key, label in (("scaled", f"SIGReg, 2N-scaled (training convention, N = {sg['B']})"),
                       ("unscaled", "SIGReg, unscaled")):
        L.append(f"| {label} | {_g(sg['latents'][key])} (N(0, I): {_g(sg['gaussian'][key])}; "
                 f"constant: {_g(sg['constant'][key])}) |")
    L += ["", f"SIGReg: {sg['n_proj']} projections, {sg['n_knots']} knots; the references use the same "
          "projections and shape.", "", "## Zero-latent prober control", ""]
    if pc is None:
        L.append("Skipped (`--probe-steps 0`).")
    else:
        rel = (pc["loss_zero"] - pc["loss_jepa"]) / pc["loss_zero"] if pc["loss_zero"] else None
        L += ["| prober | held-out Eq. 17 loss | final train loss (mean of the last <= 10 steps) |",
              "| --- | --- | --- |",
              f"| untrained (zero latents) | {_g(pc['loss_untrained'])} | |",
              f"| fitted on the JEPA latents | {_g(pc['loss_jepa'])} | {_g(pc['train_loss_final_jepa'])} |",
              f"| fitted on zero latents | {_g(pc['loss_zero'])} | {_g(pc['train_loss_final_zero'])} |", "",
              f"Both copies start from one initialisation and see the same batches: {pc['steps']} steps, batch "
              f"{pc['batch']}, lr {pc['lr']:g}, on split `{pc['train_split']}` ({pc['train_windows']} windows); "
              f"held out: the {pc['heldout_windows']} windows above. (zero - jepa) / zero = "
              + ("n/a" if rel is None else f"{rel:.3g}") + ".", "",
              "Beating this control rules out total collapse only: an untrained (randomly initialised) "
              "encoder beats it too, so the margin is not evidence of learned content."]
    return "\n".join(L) + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--ckpt", required=True, help="jepa checkpoint .pt (train.py)")
    ap.add_argument("--data", required=True, help="dataset .h5")
    ap.add_argument("--split", default="test", choices=("train", "val", "test"))
    ap.add_argument("--n", type=int, default=2000, help="at most this many windows, evenly strided (0 = all)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--probe-steps", type=int, default=400, help="prober control steps per arm (0 = skip)")
    ap.add_argument("--probe-batch", type=int, default=256)
    ap.add_argument("--out", help="output .md or .json (default: Markdown to stdout)")
    a = ap.parse_args(argv)
    rep = diagnose(a.ckpt, a.data, split=a.split, n=a.n, seed=a.seed, probe_steps=a.probe_steps,
                   probe_batch=a.probe_batch)
    if a.out is None:
        sys.stdout.write(render_md(rep))
        return 0
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(rep, indent=1) + "\n" if out.suffix.lower() == ".json" else render_md(rep)
    out.write_text(text, encoding="utf-8")
    print(f"{out}: {rep['n_windows']} latents, PR {_g(rep['participation_ratio'])} of {rep['latent_dim']}",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
