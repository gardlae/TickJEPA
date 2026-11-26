"""Sealed held-out prediction for any compute unit (PREREG amendment A6, draft; D-065): A3, generalised.

    python3 -m latmpc.analysis.sealed_any seal  --stage v1 --held-out rtx5070 --out-dir results/prereg [--variant V ...]
    python3 -m latmpc.analysis.sealed_any score --sealed results/prereg/a6_v1_rtx5070_hurdle_sealed.json --out results/prereg
    python3 -m latmpc.analysis.sealed_any trace --sealed results/prereg/a6_v1_rtx5070_hurdle_sealed.json TRACE.csv [...]
    python3 -m latmpc.analysis.sealed_any retrodict --sealed results/prereg/a6_esc2_rtx5070_hurdle_sealed.json

A3 (:mod:`latmpc.analysis.sealed`, unchanged; PREREG section 10 lists its sha256) sealed one prediction: the Pi
5, fitted on the three other v1 LIVE units. A6 repeats the test on a unit that has never flown a confirmatory
row (the laptop's ``rtx5070`` and ``laptop-cpu``, flown by ``configs/prereg/pilot_laptop_{gpu,cpu}.yaml``),
trained on every v1 LIVE unit (now the Pi too), and seals more than one predictor:

* ``frozen``: A3's procedure exactly (OLS of log failure-aware RMSE on log B, log Lambda, m; the rows as recorded,
  including the v1 Orin rows whose plant ran at about half real time, D-064). It calls ``sealed``'s and
  ``prereg``'s functions; nothing of their maths is copied.
* ``hurdle``: a cap-respecting predictor (coordinator, 2026-11-22, after the exploratory diagnosis of the A3 and
  A4 misses): the same training rows; a logistic regression of the crash flag (the L-37 notes flag, i.e. the
  rows at the 5 m cap) on the same features (maximum likelihood, numpy IRLS; a ridge of 1e-6 only if the plain
  fit does not converge, recorded); the envelope's log-linear OLS on the non-crashed rows; and the prediction
  ``p log(cap) + (1 - p) min(mu_surv, log(cap))`` with ``p = sigmoid(x beta_crash)``, never above log(cap).
* ``hinge`` (comparison, A5 track only; proposed 2026-11-23 after the v1 data): the hurdle's crash part, and an
  OLS of the survivors' log RMSE on ``[1, max(0, log Lambda)]`` (flat while plans meet the deadline, knee fixed
  at Lambda = 1); the hurdle's prediction and band rule. A v1 seal of it is refused (:func:`refusal`), and the
  default variants of a stage leave it out there (:func:`default_variants`).

``hurdle`` is A6's primary predictor and ``frozen`` the comparison (:data:`PRIMARY_VARIANT`). Two tracks
(:data:`STAGES`): ``v1`` (A3's rule, the laptop's ``pilot_laptop_*`` grids) and ``esc2`` (A5's in-between track,
A3's rule on A5's L1 grids, the laptop's ``esc2_pilot_laptop_*`` grids; registered 2026-11-24 after A5's freeze).
Beside A3's log-RMSE rule each score applies the crash-probability rule (:func:`crash_score`: Brier skill
against the training crash rate > 0 and calibration gap <= 0.10; ``frozen`` with its implied p, a description).
Each variant seals into its own file (``a6_<track>_<unit>_<variant>_sealed.json``). More variants are added to
:data:`VARIANTS` with :func:`register_variant`, before their seal. The refusals are A3's: the held-out unit must
have no ``prereg=v1`` episode row (nor any row of its A6 grid); one seal per file (no overwrite); the commit,
tree state and manifest sha256 are recorded. The score rule is A3's (PREREG section 6 steps 2-4: bias CI within
+-log 1.25, RMS <= 1.5 sigma_pair), on the held-out unit's confirmatory LIVE rows of the primary model
(``jepa_p2``); ``exact`` is sealed and scored the same way as a description only (the fit drops a regressor
that is constant in its training rows, recorded). For ``hurdle``, sigma_pair is the frozen envelope's on the
same training rows (the same threshold for every variant), and the (ref, seed) offsets and residuals are the
hurdle's own [assume]; its own in-sample sigma_pair is reported beside it.

Timing-only predictions (the deployment claim of README section 1) come from the held-out unit's fixed-clock
``what=plan`` traces (``traces/<unit>/default-perf/timing/<model>/``, U = 10, fp32, S 64-512) and are stored
in the seal. The unit's exploratory LIVE rows (no ``prereg=v1``; the Nov 21 device points) are listed in the
seal as "seen, not in the fit", with the sealed predictor's per-cell predictions beside their observed values.

``twocause`` (exploratory, post hoc; 2026-11-25, after the laptop's A5-track score): two crash causes by noisy-OR,
a budget cause on log B and a deadline cause on max(0, log Lambda) and m (knee at Lambda = 1), and a constant
survivor part. It is never sealed (:func:`refusal` on every track); ``retrodict`` refits it on a committed seal's
training rows, scores it on the rows the committed score used, and writes
``results/exploratory/<seal stem>_twocause_retro.json`` labelled ``exploratory`` and ``post_hoc``.

Two more retrodiction-only variants (2026-11-25, after the critic of the twocause retrodiction; refused everywhere
like ``twocause``, files ``<seal stem>_<variant>_retro.json``): ``budget_rate``, the baseline, a Laplace-smoothed
crash fraction of the fit rows per rounded B level (nearest level in log B) with twocause's constant survivor; and
``simcal``, twocause's form with its crash part fitted on the track's simulation rows (:func:`sim_rows`: episode
rows with ``exploratory=sim-cliff; track=<stage>``, device ``sim-cpu``, the ``configs/exploratory/cliff_*`` grids)
instead of the seal's training rows, its survivor constant the seal's training LIVE survivors' (``Variant.fit_rows``
lets a variant choose its fit rows; the record names them). Every retrodiction's ``crash`` block adds
``brier_ref_budget`` and ``brier_skill_vs_budget_rate`` (skill against the per-budget crash rate of the variant's
fit rows), and ``retrodict --ridge`` fixes the ridge of ``twocause``/``simcal`` (``ridge_mode`` fixed | fallback).
``score`` and its committed files are untouched by all of this.

Pure numpy at import time. The CLI writes only its ``--out``/``--out-dir`` files.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Mapping, Sequence

import numpy as np

from latmpc.analysis import envelope as env
from latmpc.analysis import prereg as P
from latmpc.analysis import sealed as SA

AMENDMENT = "A6"
TRAIN_UNITS = P.LIVE_UNITS                    # every v1 LIVE unit (orin-nano, orin-nano-cpu, pi5, cloud-x86)
A6_GRIDS = {                                  # config hash -> grid name; tests check these against the draft's table
    "8086d7d33d1e": "pilot_laptop_gpu",
    "dce9c0ac3f92": "pilot_laptop_cpu",
}
A6_GRID_JOBS = {"pilot_laptop_gpu": 60, "pilot_laptop_cpu": 60,
                "esc2_pilot_laptop_gpu": 120, "esc2_pilot_laptop_cpu": 60,   # + A5 track (A6 line of 2026-11-24)
                "esc2_pilot_rtx5080": 90}                                    # + A7 (D-071 a, 2026-11-25)
A6_UNITS = {"rtx5070": "pilot_laptop_gpu", "laptop-cpu": "pilot_laptop_cpu"}   # unit -> its A6 grid
HELD_OUT_UNITS = tuple(P.LIVE_UNITS) + tuple(A6_UNITS)        # v1 track; see held_out_units(stage)
PRIMARY_VARIANT = "hurdle"                    # A6's primary predictor (coordinator, 2026-11-22); frozen = comparison
DESCRIPTION_MODELS = P.DESCRIPTION_MODELS     # ("exact",)
TRACE_MODE = {"rtx5070": "default-perf", "laptop-cpu": "default-perf", "pi5": "default-perf"}
TRACE_S = (64, 128, 256, 512)
TRACE_U = 10
CAP_M = env.FAILURE_PENALTY_M
LOG_CAP = math.log(CAP_M)
RIDGE_FALLBACK = 1e-6
_HERE = Path(__file__).resolve()
CODE_FILES = ("latmpc/analysis/sealed_any.py", "latmpc/analysis/sealed.py", "latmpc/analysis/prereg.py",
              "latmpc/analysis/envelope.py", "latmpc/crash.py")


# --------------------------------------------------------------------------- variants

@dataclass(frozen=True)
class Variant:
    """One sealed predictor. ``fit(ers, features) -> fit block`` (stored in the seal); ``predict(block, rows)
    -> log predictions``; ``p_crash(block, rows) -> crash probabilities or None``; ``same_fit(a, b)`` is the
    score's refit check; ``paired(tr, te, key_of, block, n_boot, seed)`` is section 6 steps 2-4. ``role`` ""
    = "primary" for :data:`PRIMARY_VARIANT`, else "comparison"; ``refused_stages`` are ``(stage, reason)`` pairs
    on which :func:`seal` refuses the variant (and :func:`default_variants` leaves it out); ``refused_everywhere``
    (a reason) refuses it on every track.

    Retrodiction-only options (:func:`retrodict`, :func:`_variant_fit`): ``fit_rows(raw, sealed) -> list[dict]``
    lets a variant choose its own fit rows from the manifest (default None = the seal's ``train_run_ids``); such
    a fit is called ``fit(ers, features, live=<the seal's training rows>, raw={run_id: raw row})``. ``ridged``
    = the fit takes ``ridge=`` (None = the fallback rule, a float = always that ridge; recorded as ``ridge_mode``)."""
    name: str
    description: str
    fit: Callable
    predict: Callable
    p_crash: Callable
    same_fit: Callable
    paired: Callable
    role: str = ""
    refused_stages: tuple = ()
    refused_everywhere: str = ""      # a reason: refused on every track, present and future (retrodiction only)
    fit_rows: Callable | None = None  # retrodiction only: the variant's own fit rows (None = the seal's)
    ridged: bool = False              # the fit takes ridge= (retrodict --ridge)


VARIANTS: dict = {}


def register_variant(v: Variant) -> Variant:
    if v.name in VARIANTS:
        raise ValueError(f"variant {v.name!r} is already registered")
    VARIANTS[v.name] = v
    return v


def refusal(variant: str, stage: str) -> str | None:
    """Why ``variant`` may not be sealed on ``stage``, or None."""
    v = VARIANTS[variant]
    return v.refused_everywhere or dict(v.refused_stages).get(stage)


def default_variants(stage: str = "v1") -> list:
    """The variants a ``seal --stage <stage>`` writes by default: every registered one not refused there."""
    return sorted(v for v in VARIANTS if refusal(v, stage) is None)


def variant_of(sealed: Mapping) -> Variant:
    """An A3 seal (no ``variant`` key) is the frozen variant."""
    name = sealed.get("variant", "frozen")
    if name not in VARIANTS:
        raise ValueError(f"unknown variant {name!r}; registered: {sorted(VARIANTS)}")
    return VARIANTS[name]


def _rowx(B: float, lam: float, m: float) -> env.EpisodeRow:
    return env.EpisodeRow(run_id="", device="", seed="", cell=(), B=B, lam=lam, m=m, y=1.0)


def _X(rows: Sequence, features) -> tuple[np.ndarray, tuple]:
    X, _, names = env.design_matrix(list(rows), features)
    return X, names


def _logy(rows: Sequence) -> np.ndarray:
    return np.log([r.y for r in rows])


def _coef_close(a, b) -> bool:
    return np.allclose(np.asarray(a, float), np.asarray(b, float), rtol=0, atol=1e-9)


# frozen: A3 --------------------------------------------------------------------------------------------------

def _frozen_fit(ers, features) -> dict:
    return env.fit(ers, features, target=env.FA_TARGET).as_dict()


def _frozen_predict(block, rows) -> np.ndarray:
    return np.array([SA.predict_log(block, r.B, r.lam, r.m) for r in rows])


def _frozen_paired(tr, te, key_of, block, n_boot, seed) -> dict:
    return P.heldout_paired(tr, te, key_of, block["features"], n_boot, seed)


register_variant(Variant(
    name="frozen",
    description="A3's procedure: OLS of log failure-aware RMSE on the features over every training row "
                "(rows as recorded); section 6 by latmpc.analysis.prereg.heldout_paired",
    fit=_frozen_fit, predict=_frozen_predict, p_crash=lambda block, rows: None,
    same_fit=lambda a, b: _coef_close(a["coef"], b["coef"]), paired=_frozen_paired))


# hurdle -------------------------------------------------------------------------------------------------------

def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def logistic_irls(X: np.ndarray, y: np.ndarray, ridge: float = 0.0, max_iter: int = 100,
                  tol: float = 1e-10) -> dict:
    """Maximum-likelihood logistic regression by iteratively reweighted least squares (Newton), with an
    optional ridge ``ridge * |beta|^2 / 2`` on every coefficient. -> ``{coef, iterations, converged, loglik}``."""
    n, p = X.shape
    beta = np.zeros(p)
    converged = False
    it = 0
    for it in range(1, max_iter + 1):
        mu = _sigmoid(X @ beta)
        w = mu * (1.0 - mu)
        g = X.T @ (y - mu) - ridge * beta
        H = X.T @ (X * w[:, None]) + ridge * np.eye(p)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        if not np.all(np.isfinite(step)):
            break
        beta = beta + step
        if float(np.max(np.abs(step))) < tol:
            converged = True
            break
    mu = np.clip(_sigmoid(X @ beta), 1e-300, 1 - 1e-16)
    ll = float(np.sum(y * np.log(mu) + (1 - y) * np.log1p(-mu)))
    return {"coef": beta, "iterations": it, "converged": converged, "loglik": ll}


def _crash_flag(rows) -> np.ndarray:
    return np.array([1.0 if r.crashed is True else 0.0 for r in rows])


def _crash_part(X: np.ndarray, yc: np.ndarray) -> dict:
    """The crash part of ``hurdle`` and ``hinge``: ML logistic of the crash flag on X (IRLS); the ridge
    :data:`RIDGE_FALLBACK` only if the plain fit does not converge. -> the seal's ``crash`` block."""
    ridge = 0.0
    lg = logistic_irls(X, yc)
    if not lg["converged"]:
        ridge = RIDGE_FALLBACK
        lg = logistic_irls(X, yc, ridge=ridge)
        if not lg["converged"]:
            raise env.EnvelopeError(f"crash logistic did not converge (ridge {ridge} too)")
    return {"coef": list(map(float, lg["coef"])), "ridge": ridge, "iterations": lg["iterations"],
            "converged": lg["converged"], "loglik": lg["loglik"], "n_crashed": int(yc.sum()),
            "flag": "crashed is True (L-37 notes flag; the failure-aware target is the 5 m cap there)"}


def _capped_mix(p: np.ndarray, mu: np.ndarray) -> np.ndarray:
    """``p log(cap) + (1 - p) min(mu, log(cap))``: never above log(cap)."""
    return p * LOG_CAP + (1.0 - p) * np.minimum(mu, LOG_CAP)


def _hurdle_fit(ers, features) -> dict:
    X, names = _X(ers, features)
    yc = _crash_flag(ers)
    crash = _crash_part(X, yc)
    surv = [r for r in ers if r.crashed is not True]
    sf = env.fit(surv, features, target=env.FA_TARGET).as_dict()
    sf.pop("run_ids", None)              # the survivor IDs are the training IDs whose crash flag is 0
    block = {"kind": "hurdle", "names": list(names), "features": list(names[1:]), "target": env.FA_TARGET,
             "cap_m": CAP_M, "n": len(ers), "crash": crash,
             "survivor": sf, "n_at_cap_not_crashed": sum(1 for r in ers if r.crashed is not True and r.y >= CAP_M)}
    e = _logy(ers) - _hurdle_logpred(block, X)
    dof = max(len(ers) - 2 * X.shape[1], 1)
    block["resid_std"] = float(math.sqrt(float(e @ e) / dof))   # [assume] band: ddof = both parts' parameters
    block["resid_ddof"] = 2 * X.shape[1]
    return block


def _hurdle_parts(block, X) -> tuple[np.ndarray, np.ndarray]:
    p = _sigmoid(X @ np.asarray(block["crash"]["coef"], float))
    mu = X @ np.asarray(block["survivor"]["coef"], float)
    return p, mu


def _hurdle_logpred(block, X) -> np.ndarray:
    return _capped_mix(*_hurdle_parts(block, X))


def _hurdle_predict(block, rows) -> np.ndarray:
    X, names = _X(rows, block["fit"]["features"])
    assert list(names) == list(block["fit"]["names"])
    return _hurdle_logpred(block["fit"], X)


def _hurdle_p_crash(block, rows) -> np.ndarray:
    X, _ = _X(rows, block["fit"]["features"])
    return _hurdle_parts(block["fit"], X)[0]


def paired_rule(train: Sequence, e_tr: np.ndarray, test: Sequence, e_te: np.ndarray, key_of: Callable,
                n_boot: int = P.N_BOOT, seed: int = P.BOOT_SEED, sigma_pair: float | None = None) -> dict:
    """Section 6 steps 2-4 on given log residuals (observed - predicted) of any predictor: subtract the training
    rows' mean residual at the same (ref, seed), bootstrap the bias CI over (ref, seed) clusters
    (:func:`latmpc.analysis.prereg._boot_ci`), and test it against +-log 1.25 and the RMS against 1.5 sigma_pair.
    ``sigma_pair`` None = the residuals' own in-sample paired RMS (what ``heldout_paired`` uses; the frozen
    variant's output equals ``heldout_paired``'s, tested). Same keys as ``heldout_paired``."""
    res = {"n_train": len(train), "n_test": len(test), "n_used": 0, "n_left_out": 0, "n_pairs": 0,
           "bias": None, "ci": None, "rms": None, "sigma_pair": None, "bias_ok": None, "spread_ok": None,
           "passes": None, "unpaired_bias": None, "unpaired_rms": None, "note": ""}
    if not len(test):
        res["note"] = "no held-out rows"
        return res
    by_key: dict = {}
    for r, e in zip(train, e_tr):
        by_key.setdefault(key_of(r), []).append(float(e))
    delta = {k: float(np.mean(v)) for k, v in by_key.items()}
    paired_tr = np.array([e - delta[key_of(r)] for r, e in zip(train, e_tr)])
    own = float(np.sqrt(np.mean(paired_tr ** 2))) if len(paired_tr) else float("nan")
    sigma = own if sigma_pair is None else float(sigma_pair)
    res["sigma_pair_own"] = own
    e_te = np.asarray(e_te, float)
    res["unpaired_bias"] = float(e_te.mean())
    res["unpaired_rms"] = float(np.sqrt(np.mean(e_te ** 2)))
    clusters: dict = {}
    for r, e in zip(test, e_te):
        k = key_of(r)
        if k not in delta:
            res["n_left_out"] += 1
            continue
        clusters.setdefault(k, []).append(float(e) - delta[k])
    used = np.concatenate([np.array(v) for v in clusters.values()]) if clusters else np.zeros(0)
    res.update(n_used=int(len(used)), n_pairs=len(clusters), sigma_pair=sigma)
    if len(clusters) < 2:
        res["note"] = (f"{len(clusters)} (ref, seed) pair(s) shared with the training rows: "
                       "needs 2 for a bootstrap CI")
        return res
    b, rms = float(used.mean()), float(np.sqrt(np.mean(used ** 2)))
    lo, hi = P._boot_ci([np.array(clusters[k]) for k in sorted(clusters)], n_boot, seed)
    bias_ok = (-P.LODO_BIAS <= lo) and (hi <= P.LODO_BIAS)
    spread_ok = bool(sigma == sigma and rms <= P.LODO_SPREAD * sigma)
    res.update(bias=b, ci=[lo, hi], rms=rms, bias_ok=bias_ok, spread_ok=spread_ok,
               passes=bool(bias_ok and spread_ok))
    return res


def _own_residual_paired(predict: Callable) -> Callable:
    """Section 6 steps 2-4 on the variant's own log residuals (``predict``), with the frozen envelope's
    sigma_pair on the same training rows (one threshold for every variant)."""
    def paired(tr, te, key_of, block, n_boot, seed) -> dict:
        ref = P.heldout_paired(tr, te, key_of, block["features"], n_boot, seed)    # frozen envelope, same rows
        if not te:
            return ref
        e_tr = _logy(tr) - predict(block, tr)
        e_te = _logy(te) - predict(block, te)
        out = paired_rule(tr, e_tr, te, e_te, key_of, n_boot, seed, sigma_pair=ref["sigma_pair"])
        out["sigma_pair_source"] = "frozen envelope on the same training rows (heldout_paired)"
        return out
    return paired


_hurdle_paired = _own_residual_paired(_hurdle_predict)


def _two_part_same_fit(a, b) -> bool:
    """The refit check of a crash + survivor variant: both parts' coefficients and the ridge."""
    return (_coef_close(a["crash"]["coef"], b["crash"]["coef"])
            and _coef_close(a["survivor"]["coef"], b["survivor"]["coef"])
            and a["crash"]["ridge"] == b["crash"]["ridge"])


register_variant(Variant(
    name="hurdle",
    description="cap-respecting: logistic crash part (IRLS ML on the features; ridge 1e-6 only if needed) and "
                "OLS survivor part on non-crashed rows; log prediction p log(cap) + (1 - p) min(mu_surv, log(cap))",
    fit=_hurdle_fit, predict=_hurdle_predict, p_crash=_hurdle_p_crash,
    same_fit=_two_part_same_fit, paired=_hurdle_paired))


# hinge --------------------------------------------------------------------------------------------------------
# Proposed 2026-11-23 after the v1 data (notes/outputs/discussions/2026-11-23-last-week-prediction-plan.md; the
# user: "Yes, propose it"): survivor error has a floor while plans meet the deadline and rises with log Lambda
# above it. Registered for the A5 track only; a v1 seal is refused.

HINGE_KNEE_LOG_LAMBDA = 0.0          # Lambda = 1: fixed, never fitted
HINGE_SURVIVOR_NAMES = ("intercept", "max0_log_lambda")


def _hinge_survivor_X(rows) -> np.ndarray:
    """[1, max(0, log Lambda)] (log Lambda as the envelope's, floored at LAMBDA_FLOOR)."""
    h = np.maximum(0.0, env._column(rows, "log_lambda") - HINGE_KNEE_LOG_LAMBDA) if len(rows) else np.zeros(0)
    return np.column_stack([np.ones(len(rows)), h]) if len(rows) else np.zeros((0, 2))


def _hinge_parts(fit, rows) -> tuple[np.ndarray, np.ndarray]:
    X, names = _X(rows, fit["features"])
    assert list(names) == list(fit["names"])
    p = _sigmoid(X @ np.asarray(fit["crash"]["coef"], float))
    mu = _hinge_survivor_X(rows) @ np.asarray(fit["survivor"]["coef"], float)
    return p, mu


def _hinge_fit(ers, features) -> dict:
    X, names = _X(ers, features)
    crash = _crash_part(X, _crash_flag(ers))
    surv = [r for r in ers if r.crashed is not True]
    coef, se, r2, s, rank, _ = env._ols(_hinge_survivor_X(surv), _logy(surv))
    block = {"kind": "hinge", "names": list(names), "features": list(names[1:]), "target": env.FA_TARGET,
             "cap_m": CAP_M, "n": len(ers), "crash": crash,
             "survivor": {"names": list(HINGE_SURVIVOR_NAMES), "coef": list(map(float, coef)),
                          "se": list(map(float, se)), "r2": float(r2), "resid_std": float(s), "n": len(surv),
                          "rank": int(rank), "target": env.FA_TARGET, "knee_log_lambda": HINGE_KNEE_LOG_LAMBDA,
                          "knee": "fixed at Lambda = 1 (log Lambda = 0), never fitted"},
             "n_at_cap_not_crashed": sum(1 for r in ers if r.crashed is not True and r.y >= CAP_M)}
    e = _logy(ers) - _capped_mix(*_hinge_parts(block, ers))
    ddof = X.shape[1] + len(HINGE_SURVIVOR_NAMES)
    block["resid_std"] = float(math.sqrt(float(e @ e) / max(len(ers) - ddof, 1)))   # hurdle's band rule [assume]
    block["resid_ddof"] = ddof
    return block


def _hinge_predict(block, rows) -> np.ndarray:
    return _capped_mix(*_hinge_parts(block["fit"], rows))


def _hinge_p_crash(block, rows) -> np.ndarray:
    return _hinge_parts(block["fit"], rows)[0]


register_variant(Variant(
    name="hinge",
    description="cap-respecting, hinged survivor: the hurdle's logistic crash part (same features, IRLS ML; ridge "
                "1e-6 only if needed) and OLS of the survivors' log RMSE on [1, max(0, log Lambda)], knee fixed at "
                "Lambda = 1; log prediction p log(cap) + (1 - p) min(mu_surv, log(cap))",
    fit=_hinge_fit, predict=_hinge_predict, p_crash=_hinge_p_crash,
    same_fit=_two_part_same_fit, paired=_own_residual_paired(_hinge_predict),
    role="comparison (A6, registered for the A5 track only)",
    refused_stages=(("v1", "hinge was chosen after the v1 data (proposed 2026-11-23, after the A3 and A6 v1 "
                           "scores); it is registered for the A5 track only"),)))


# twocause (exploratory, post hoc) -----------------------------------------------------------------------------
# Proposed 2026-11-25 after the A5-track score (notes/outputs/discussions/2026-11-25-improving-the-crash-prediction.md):
# two crash mechanisms in the training rows, a small budget (S = 64 crashed on cloud-x86, orin-nano and pi5, no larger
# S did) and a missed deadline (orin-nano-cpu, Lambda 7-58), combined by noisy-OR. The deadline term has a knee at
# Lambda = 1, so a unit faster than every training unit (the laptop, Lambda 0.2-0.6) is not extrapolated to "safer".
# Chosen after the laptop's A5-track rows were seen: :func:`seal` refuses it on every track; it is only fitted by
# :func:`retrodict`, which labels its output exploratory and post hoc.

TWOCAUSE_KNEE_LOG_LAMBDA = 0.0       # Lambda = 1: fixed, never fitted
TWOCAUSE_CRASH_NAMES = ("budget_intercept", "budget_log_B", "deadline_intercept", "deadline_max0_log_lambda",
                        "deadline_m")
TWOCAUSE_MAX_ITER = 500
TWOCAUSE_TOL = 1e-10


def _twocause_X(rows) -> tuple[np.ndarray, np.ndarray]:
    """``(Xa, Xb)``: the budget cause's ``[1, log B]`` and the deadline cause's ``[1, max(0, log Lambda), m]``
    (log Lambda as the envelope's, floored at LAMBDA_FLOOR)."""
    n = len(rows)
    if not n:
        return np.zeros((0, 2)), np.zeros((0, 3))
    one = np.ones(n)
    h = np.maximum(0.0, env._column(rows, "log_lambda") - TWOCAUSE_KNEE_LOG_LAMBDA)
    return (np.column_stack([one, env._column(rows, "log_B")]),
            np.column_stack([one, h, env._column(rows, "m")]))


def noisy_or_p(theta, Xa: np.ndarray, Xb: np.ndarray) -> np.ndarray:
    """``1 - (1 - sigmoid(Xa a)) (1 - sigmoid(Xb b))`` with ``theta = [a, b]``."""
    theta = np.asarray(theta, float)
    ka = Xa.shape[1]
    return 1.0 - (1.0 - _sigmoid(Xa @ theta[:ka])) * (1.0 - _sigmoid(Xb @ theta[ka:]))


def _noisy_or_terms(theta, Xa, Xb, y, ridge):
    """Penalised log-likelihood, gradient and Hessian of the noisy-OR. With ``s = softplus(za) + softplus(zb)``,
    ``1 - p = exp(-s)``; ``l = y log(1 - exp(-s)) - (1 - y) s``."""
    ka = Xa.shape[1]
    za, zb = Xa @ theta[:ka], Xb @ theta[ka:]
    s = np.logaddexp(0.0, za) + np.logaddexp(0.0, zb)
    s_ll = np.maximum(s, 1e-300)
    ll = float(np.sum(y * np.log(-np.expm1(-s_ll)) - (1.0 - y) * s)) - 0.5 * ridge * float(theta @ theta)
    s_d = np.clip(s, 1e-150, 700.0)                       # past 700, dl/ds = -(1 - y) and d2l/ds2 = 0 in floats
    em1 = np.expm1(s_d)
    l1 = y / em1 - (1.0 - y)                              # dl/ds
    l2 = -y * np.exp(s_d) / em1 ** 2                      # d2l/ds2
    sa, sb = _sigmoid(za), _sigmoid(zb)
    g = np.concatenate([Xa.T @ (l1 * sa), Xb.T @ (l1 * sb)]) - ridge * theta
    waa = l2 * sa * sa + l1 * sa * (1.0 - sa)
    wbb = l2 * sb * sb + l1 * sb * (1.0 - sb)
    wab = l2 * sa * sb
    H = np.block([[Xa.T @ (Xa * waa[:, None]), Xa.T @ (Xb * wab[:, None])],
                  [Xb.T @ (Xa * wab[:, None]), Xb.T @ (Xb * wbb[:, None])]]) - ridge * np.eye(len(theta))
    return ll, g, H


def noisy_or_fit(Xa: np.ndarray, Xb: np.ndarray, y: np.ndarray, ridge: float = 0.0,
                 max_iter: int = TWOCAUSE_MAX_ITER, tol: float = TWOCAUSE_TOL) -> dict:
    """Maximum-likelihood noisy-OR of two logistic causes (numpy; deterministic): damped Newton (Levenberg) from
    both causes at the same rate, chosen so that the start predicts the training crash rate; the plain Newton step
    is taken whenever ``-H`` is positive definite and it does not lower the (penalised) log-likelihood.
    Converged = a plain Newton step below ``tol`` (as :func:`logistic_irls`). -> ``{coef, iterations, converged,
    loglik}`` (loglik unpenalised)."""
    y = np.asarray(y, float)
    k = Xa.shape[1] + Xb.shape[1]
    rate = float(np.clip(np.mean(y) if len(y) else 0.5, 1e-6, 1 - 1e-6))
    q = 1.0 - math.sqrt(1.0 - rate)
    theta = np.zeros(k)
    theta[0] = theta[Xa.shape[1]] = math.log(q / (1.0 - q))
    converged, it = False, 0
    for it in range(1, max_iter + 1):
        ll, g, H = _noisy_or_terms(theta, Xa, Xb, y, ridge)
        if not (np.all(np.isfinite(g)) and np.all(np.isfinite(H))):
            break
        scale = max(float(np.max(np.abs(np.diag(H)))), 1e-12)
        damp, accepted, plain = 0.0, False, False
        while damp <= 1e12 * scale:
            A = -H + damp * np.eye(k)
            try:
                np.linalg.cholesky(A)
                step = np.linalg.solve(A, g)
            except np.linalg.LinAlgError:
                step = None
            if step is not None and np.all(np.isfinite(step)):
                if damp == 0.0 and float(np.max(np.abs(step))) < tol:
                    theta, accepted, plain, converged = theta + step, True, True, True
                    break
                ll_new = _noisy_or_terms(theta + step, Xa, Xb, y, ridge)[0]
                if ll_new >= ll:
                    theta, accepted, plain = theta + step, True, damp == 0.0
                    break
            damp = 1e-8 * scale if damp == 0.0 else damp * 10.0
        if converged or not accepted:
            break
    p = np.clip(noisy_or_p(theta, Xa, Xb), 1e-300, 1 - 1e-16)
    ll = float(np.sum(y * np.log(p) + (1 - y) * np.log1p(-p)))
    return {"coef": theta, "iterations": it, "converged": converged, "loglik": ll}


def _twocause_crash_part(rows, ridge: float | None = None) -> dict:
    """ML noisy-OR of the crash flag (:func:`_crash_flag`). ``ridge`` None (``ridge_mode`` "fallback"): the ridge
    :data:`RIDGE_FALLBACK` only if the plain fit does not converge (separated training rows), recorded; a float
    ("fixed", ``retrodict --ridge``): always that ridge."""
    Xa, Xb = _twocause_X(rows)
    yc = _crash_flag(rows)
    if ridge is None:
        mode, ridge = "fallback", 0.0
        nf = noisy_or_fit(Xa, Xb, yc)
        if not nf["converged"]:
            ridge = RIDGE_FALLBACK
            nf = noisy_or_fit(Xa, Xb, yc, ridge=ridge)
            if not nf["converged"]:
                raise env.EnvelopeError(f"two-cause crash fit did not converge (ridge {ridge} too)")
    else:
        mode, ridge = "fixed", float(ridge)
        nf = noisy_or_fit(Xa, Xb, yc, ridge=ridge)
        if not nf["converged"]:
            raise env.EnvelopeError(f"two-cause crash fit did not converge with the fixed ridge {ridge}")
    return {"names": list(TWOCAUSE_CRASH_NAMES), "coef": list(map(float, nf["coef"])), "ridge": ridge,
            "ridge_mode": mode,
            "iterations": nf["iterations"], "converged": nf["converged"], "loglik": nf["loglik"],
            "n_crashed": int(yc.sum()), "knee_log_lambda": TWOCAUSE_KNEE_LOG_LAMBDA,
            "model": "p = 1 - (1 - sigmoid(a0 + a1 log B)) (1 - sigmoid(b0 + b1 max(0, log Lambda) + b2 m))",
            "flag": "crashed is True (L-37 notes flag; the failure-aware target is the 5 m cap there)"}


def _twocause_parts(fit, rows) -> tuple[np.ndarray, np.ndarray]:
    Xa, Xb = _twocause_X(rows)
    p = noisy_or_p(fit["crash"]["coef"], Xa, Xb)
    mu = np.full(len(rows), float(fit["survivor"]["coef"][0]))
    return p, mu


def _constant_survivor(ers) -> dict:
    """The constant survivor part of ``twocause``, ``budget_rate`` and ``simcal``: the mean log failure-aware RMSE
    of the non-crashed rows of ``ers``."""
    surv = [r for r in ers if r.crashed is not True]
    ly = _logy(surv)
    return {"names": ["intercept"], "coef": [float(np.mean(ly)) if len(ly) else float("nan")],
            "resid_std": float(np.std(ly, ddof=1)) if len(ly) > 1 else float("nan"), "n": len(surv),
            "target": env.FA_TARGET, "kind": "constant: mean log failure-aware RMSE of non-crashed rows"}


def _twocause_fit(ers, features, ridge: float | None = None) -> dict:
    if tuple(env._features(features)) != env.FEATURE_SETS["base"]:
        raise ValueError(f"twocause uses the base features (log B, log Lambda, m); got {features!r}")
    X, names = _X(ers, features)
    crash = _twocause_crash_part(ers, ridge)
    surv = [r for r in ers if r.crashed is not True]
    hs = env.fit(surv, features, target=env.FA_TARGET).as_dict()    # the hurdle's survivor fit, for comparison
    hs.pop("run_ids", None)
    block = {"kind": "twocause", "names": list(names), "features": list(names[1:]), "target": env.FA_TARGET,
             "cap_m": CAP_M, "n": len(ers), "crash": crash,
             "survivor": _constant_survivor(ers),
             "hurdle_survivor_for_comparison": hs,
             "n_at_cap_not_crashed": sum(1 for r in ers if r.crashed is not True and r.y >= CAP_M)}
    e = _logy(ers) - _capped_mix(*_twocause_parts(block, ers))
    ddof = len(TWOCAUSE_CRASH_NAMES) + 1
    block["resid_std"] = float(math.sqrt(float(e @ e) / max(len(ers) - ddof, 1)))   # hurdle's band rule [assume]
    block["resid_ddof"] = ddof
    return block


def _twocause_predict(block, rows) -> np.ndarray:
    return _capped_mix(*_twocause_parts(block["fit"], rows))


def _twocause_p_crash(block, rows) -> np.ndarray:
    return _twocause_parts(block["fit"], rows)[0]


TWOCAUSE_REFUSAL = ("twocause was chosen after the laptop's A5-track rows were seen (2026-11-25): exploratory, "
                    "fitted only by the retrodict subcommand, never sealed")

register_variant(Variant(
    name="twocause",
    description="cap-respecting, two crash causes: noisy-OR of a budget cause sigmoid(a0 + a1 log B) and a deadline "
                "cause sigmoid(b0 + b1 max(0, log Lambda) + b2 m) (knee fixed at Lambda = 1; joint ML, damped Newton; "
                "ridge 1e-6 only if needed); survivor part the training survivors' mean log RMSE; log prediction "
                "p log(cap) + (1 - p) min(mu_surv, log(cap))",
    fit=_twocause_fit, predict=_twocause_predict, p_crash=_twocause_p_crash,
    same_fit=_two_part_same_fit, paired=_own_residual_paired(_twocause_predict),
    role="comparison (exploratory, post hoc; retrodiction only)",
    refused_everywhere=TWOCAUSE_REFUSAL, ridged=True))


# budget_rate (exploratory baseline, post hoc) ------------------------------------------------------------------
# The critic of the twocause retrodiction (2026-11-25): under separation the noisy-OR is a step function in log B,
# and the crash-skill reference (the training crash rate, one constant) is weak. This baseline is the per-budget
# crash rate of the fit rows: a Laplace-smoothed crash fraction per rounded B level (fixed S x U gives B = 640,
# 1280, 2560, 5120), a row mapping to the nearest level in log B; survivor part as twocause's. It is never sealed;
# retrodict fits it, and reports every retrodicted variant's Brier skill against it (``brier_skill_vs_budget_rate``).

BUDGET_RATE_LAPLACE = 1.0            # (crashed + 1) / (n + 2)


def _budget_levels(rows) -> list[int]:
    """The rows' distinct rounded B levels, ascending."""
    return sorted({int(round(float(r.B))) for r in rows})


def _nearest_level(levels: Sequence[int], rows) -> np.ndarray:
    """Index of the level nearest to each row's B in log B."""
    if not len(rows):
        return np.zeros(0, dtype=int)
    ll = np.log(np.asarray(levels, float))
    return np.argmin(np.abs(np.log([r.B for r in rows])[:, None] - ll[None, :]), axis=1)


def _budget_rate_crash_part(rows) -> dict:
    """Laplace-smoothed crash fraction per rounded B level of ``rows``. -> ``{levels, n, crashed, p, ...}``."""
    levels = _budget_levels(rows)
    if not levels:
        raise env.EnvelopeError("budget_rate: no fit rows")
    idx = _nearest_level(levels, rows)
    yc = _crash_flag(rows)
    n = [int(np.sum(idx == k)) for k in range(len(levels))]
    crashed = [int(yc[idx == k].sum()) for k in range(len(levels))]
    a = BUDGET_RATE_LAPLACE
    return {"levels_B": levels, "n": n, "crashed": crashed,
            "p": [(c + a) / (k + 2 * a) for c, k in zip(crashed, n)], "laplace": a, "n_crashed": int(yc.sum()),
            "model": "p = (crashed + 1) / (n + 2) of the fit rows at the nearest rounded B level (in log B); no "
                     "dependence on Lambda or m",
            "flag": "crashed is True (L-37 notes flag; the failure-aware target is the 5 m cap there)"}


def _budget_rate_p(crash: Mapping, rows) -> np.ndarray:
    p = np.asarray(crash["p"], float)
    return p[_nearest_level(crash["levels_B"], rows)] if len(rows) else np.zeros(0)


def _budget_rate_parts(fit, rows) -> tuple[np.ndarray, np.ndarray]:
    return _budget_rate_p(fit["crash"], rows), np.full(len(rows), float(fit["survivor"]["coef"][0]))


def _budget_rate_fit(ers, features) -> dict:
    X, names = _X(ers, features)
    crash = _budget_rate_crash_part(ers)
    block = {"kind": "budget_rate", "names": list(names), "features": list(names[1:]), "target": env.FA_TARGET,
             "cap_m": CAP_M, "n": len(ers), "crash": crash, "survivor": _constant_survivor(ers),
             "n_at_cap_not_crashed": sum(1 for r in ers if r.crashed is not True and r.y >= CAP_M)}
    e = _logy(ers) - _capped_mix(*_budget_rate_parts(block, ers))
    ddof = len(crash["levels_B"]) + 1
    block["resid_std"] = float(math.sqrt(float(e @ e) / max(len(ers) - ddof, 1)))   # hurdle's band rule [assume]
    block["resid_ddof"] = ddof
    return block


def _budget_rate_predict(block, rows) -> np.ndarray:
    return _capped_mix(*_budget_rate_parts(block["fit"], rows))


def _budget_rate_p_crash(block, rows) -> np.ndarray:
    return _budget_rate_parts(block["fit"], rows)[0]


def _budget_rate_same_fit(a, b) -> bool:
    return (list(a["crash"]["levels_B"]) == list(b["crash"]["levels_B"])
            and _coef_close(a["crash"]["p"], b["crash"]["p"])
            and _coef_close(a["survivor"]["coef"], b["survivor"]["coef"]))


BUDGET_RATE_REFUSAL = ("budget_rate is the critic's baseline for the twocause retrodiction (2026-11-25): exploratory, "
                       "fitted only by the retrodict subcommand, never sealed")

register_variant(Variant(
    name="budget_rate",
    description="baseline: Laplace-smoothed crash fraction of the fit rows per rounded B level (nearest level in "
                "log B; no Lambda, no m); survivor part the fit survivors' mean log RMSE; log prediction "
                "p log(cap) + (1 - p) min(mu_surv, log(cap))",
    fit=_budget_rate_fit, predict=_budget_rate_predict, p_crash=_budget_rate_p_crash,
    same_fit=_budget_rate_same_fit, paired=_own_residual_paired(_budget_rate_predict),
    role="comparison baseline (exploratory, post hoc; retrodiction only)",
    refused_everywhere=BUDGET_RATE_REFUSAL))


# simcal (exploratory, post hoc) -------------------------------------------------------------------------------
# The twocause form, its crash part fitted on the track's simulation rows (configs/exploratory/cliff_*.yaml: the
# planner on the sim-cpu host, no device; ``exploratory=sim-cliff; track=<stage>``) instead of the seal's LIVE
# training rows; the survivor constant stays the seal's training LIVE survivors' (the sim rows' is recorded beside).
# Zero-delay sim rows have Lambda 0 (floored to LAMBDA_FLOOR by envelope._column, so max(0, log Lambda) = 0 and
# m = 0): they anchor the budget cause.

SIMCAL_DEVICE = "sim-cpu"
SIMCAL_TAG = ("exploratory", "sim-cliff")
SIMCAL_GRIDS = {                             # sweep_grid hash -> name (configs/exploratory/<name>.yaml)
    "7512076ecf23": "cliff_samples_const0_esc2",
    "b05de6780bda": "cliff_samples_const0_v1",
    "e8d05f702e40": "cliff_lambda_const_esc2",
    "a6fd76e72ad9": "cliff_bursty_esc2",          # first version (mean miss run 4 at every point)
    "2a29502b8f79": "cliff_bursty_esc2",
}


def sim_rows(raw: Sequence[Mapping], stage: str, model: str = P.PRIMARY_MODEL) -> list[dict]:
    """The track's simulation rows: ``kind=episode`` rows with the notes ``exploratory=sim-cliff`` and
    ``track=<stage>``, ``model``, device :data:`SIMCAL_DEVICE`, ``dirty`` not true (any clock, any grid)."""
    out = []
    for r in raw:
        if r.get("kind") != "episode" or r.get("model") != model or r.get("device") != SIMCAL_DEVICE:
            continue
        n = P.notes_of(r)
        if n.get(SIMCAL_TAG[0]) != SIMCAL_TAG[1] or n.get("track") != stage:
            continue
        if (r.get("dirty") or "").strip().lower() == "true":
            continue
        out.append(dict(r))
    return out


def _simcal_fit_rows(raw, sealed) -> list[dict]:
    stage = stage_of(sealed).name
    model = sealed.get("model", P.PRIMARY_MODEL)
    rows = sim_rows(raw, stage, model)
    if not rows:
        raise ValueError(f"simcal: the manifest has no simulation rows on track {stage} (episode rows with notes "
                         f"{SIMCAL_TAG[0]}={SIMCAL_TAG[1]}; track={stage}, model {model}, device {SIMCAL_DEVICE}, "
                         "not dirty): run the configs/exploratory/cliff_*.yaml grids first")
    return rows


def _simcal_fit(ers, features, live=None, raw=None, ridge: float | None = None) -> dict:
    """``ers`` are the track's simulation rows (:func:`sim_rows`), ``live`` the seal's training rows (the survivor
    constant), ``raw`` {run_id: manifest row} of ``ers`` (the per-grid counts)."""
    if live is None:
        raise ValueError("simcal needs the seal's training rows (live=) for the survivor constant")
    if tuple(env._features(features)) != env.FEATURE_SETS["base"]:
        raise ValueError(f"simcal uses the base features (log B, log Lambda, m); got {features!r}")
    X, names = _X(live, features)
    crash = _twocause_crash_part(ers, ridge)
    ids = sorted(r.run_id for r in ers)
    by_grid: dict = {}
    for r in ers:
        h = P.notes_of((raw or {}).get(r.run_id, {})).get("sweep_grid", "") if raw is not None else "?"
        g = by_grid.setdefault(SIMCAL_GRIDS.get(h, h or "?"), {"hash": h, "n": 0, "crashed": 0})
        g["n"] += 1
        g["crashed"] += int(r.crashed is True)
    sim_surv = _constant_survivor(ers)
    block = {"kind": "simcal", "names": list(names), "features": list(names[1:]), "target": env.FA_TARGET,
             "cap_m": CAP_M, "n": len(ers), "crash": crash,
             "fit_rows": {"kind": f"simulation rows ({SIMCAL_TAG[0]}={SIMCAL_TAG[1]}, device {SIMCAL_DEVICE}), NOT "
                                  "the seal's training rows; the crash part is fitted on them alone",
                          "n": len(ids), "n_crashed": crash["n_crashed"], "run_ids": ids,
                          "run_ids_sha256": SA._ids_sha(ids), "by_grid": dict(sorted(by_grid.items()))},
             "survivor": {**_constant_survivor(live),
                          "kind": "constant: mean log failure-aware RMSE of the seal's training LIVE survivors "
                                  "(not the simulation rows')", "n_live": len(live)},
             "sim_survivor_for_comparison": {"mean_log_rmse": sim_surv["coef"][0], "resid_std": sim_surv["resid_std"],
                                             "n": sim_surv["n"]},
             "n_at_cap_not_crashed": sum(1 for r in ers if r.crashed is not True and r.y >= CAP_M)}
    e = _logy(ers) - _capped_mix(*_twocause_parts(block, ers))        # on the sim rows, with the LIVE constant
    ddof = len(TWOCAUSE_CRASH_NAMES) + 1
    block["resid_std"] = float(math.sqrt(float(e @ e) / max(len(ers) - ddof, 1)))   # hurdle's band rule [assume]
    block["resid_ddof"] = ddof
    return block


SIMCAL_REFUSAL = ("simcal is fitted on simulation rows chosen after the laptop's rows were seen (2026-11-25): "
                  "exploratory, fitted only by the retrodict subcommand, never sealed")

register_variant(Variant(
    name="simcal",
    description="twocause's form (noisy-OR of a budget cause on log B and a deadline cause on max(0, log Lambda), m; "
                "knee at Lambda = 1; ridge 1e-6 only if needed unless fixed), its crash part fitted on the track's "
                "simulation rows (exploratory=sim-cliff, device sim-cpu) instead of the seal's training rows; "
                "survivor part the seal's training LIVE survivors' mean log RMSE; log prediction "
                "p log(cap) + (1 - p) min(mu_surv, log(cap))",
    fit=_simcal_fit, predict=_twocause_predict, p_crash=_twocause_p_crash,
    same_fit=_two_part_same_fit, paired=_own_residual_paired(_twocause_predict),
    role="comparison (exploratory, post hoc; retrodiction only; simulation-calibrated crash part)",
    refused_everywhere=SIMCAL_REFUSAL, fit_rows=_simcal_fit_rows, ridged=True))


def predict_log(block: Mapping, B: float, lam: float, m: float) -> float:
    """Predicted log failure-aware RMSE at (B, Lambda, m) from a sealed block (any variant)."""
    return float(variant_of(block).predict(block, [_rowx(B, lam, m)])[0])


def interval(block: Mapping, logy: float) -> tuple[float, float, float]:
    """``(prediction, lo, hi)`` in metres, capped at 5 m: :func:`latmpc.analysis.sealed.interval` with the
    block's ``fit.resid_std`` [assume, as A3]."""
    return SA.interval(block, logy)


# --------------------------------------------------------------------------- tracks (stages)

@dataclass(frozen=True)
class Stage:
    """One track of A6. ``train_grids`` None = A3's rule (:func:`latmpc.analysis.prereg._l1_rows`, the v1 L1 grids);
    otherwise the {hash: name} of the track's confirmatory grids on the v1 LIVE units. ``a6_grids`` {hash: name}
    and ``a6_units`` {unit: grid name} are the held-out units' grids on the track; ``trace_mode`` {unit: mode folder}
    or, for a unit whose models were timed in different device modes, {unit: {model: mode folder}}
    (:func:`trace_mode_of`)."""
    name: str
    description: str
    train_grids: dict | None
    a6_grids: dict
    a6_units: dict
    trace_mode: dict


# A5 track (A6's dated line of 2026-11-24). Training grids: A3's rule as on v1, "the confirmatory LIVE jepa_p2 rows of
# the L1 grids, A1 rows excluded", on A5's stage: prereg.stage_grids("esc2", L1_GRIDS), the four esc2_ pilots of the v1
# LIVE units. A5's L3 grids are not L1 grids, and every row of theirs is an A1 (Table I plant) row, which the rule drops
# anyway; its REPLAY grids are not LIVE. The laptop's grids are device-swapped copies of A5's Orin GPU grid (rtx5070,
# vit30 level included) and of A5's Pi grid (laptop-cpu). Timing-only traces: the laptop's default-perf device point
# (plan time does not depend on the reference, A5), and the Pi's as on v1.
# A7 (D-071 a, 2026-11-25): the RTX 5080 desktop joins the esc2 track only (not v1) with its own grid,
# configs/prereg/esc2_pilot_rtx5080.yaml (jepa_p2 with CUDA graphs, jepa_p2 eager, exact; 5 policies; no vit30;
# 90 jobs). Its traces were timed on Nov 14 in two folders: jepa_p2 under default+cudagraphs (the grid's graphs
# setup), exact under default (exact has no CUDA-graphs variant), hence the per-model trace mode.
ESC2_TRAIN_GRIDS = {h: n for h, n in P.ESC2_GRIDS.items() if n in P.stage_grids(P.ESC2, P.L1_GRIDS)}
ESC2_A6_GRIDS = {"238d69a85e21": "esc2_pilot_laptop_gpu", "83ee9d16f38d": "esc2_pilot_laptop_cpu",
                 "903eba868730": "esc2_pilot_rtx5080"}
ESC2_A6_UNITS = {"rtx5070": "esc2_pilot_laptop_gpu", "laptop-cpu": "esc2_pilot_laptop_cpu",
                 "rtx5080": "esc2_pilot_rtx5080"}
ESC2_TRACE_MODE = {**TRACE_MODE, "rtx5080": {"jepa_p2": "default+cudagraphs", "exact": "default"}}

STAGES: dict = {
    "v1": Stage("v1", "v1 regime (calibrated 2 m/s GP refs, base_episode.yaml): A3's training rule on every v1 "
                      "LIVE unit; the laptop flies configs/prereg/pilot_laptop_{gpu,cpu}.yaml",
                None, A6_GRIDS, A6_UNITS, TRACE_MODE),
    # A5's in-between track (D-066), registered by A6's dated line of 2026-11-24 (configs/PREREG.md section 10).
    "esc2": Stage("esc2", "A5's in-between track (lemniscate at 3 m/s): A3's training rule on A5's L1 grids of "
                          "every v1 LIVE unit; the laptop flies configs/prereg/esc2_pilot_laptop_{gpu,cpu}.yaml, "
                          "the RTX 5080 desktop configs/prereg/esc2_pilot_rtx5080.yaml (A7)",
                  ESC2_TRAIN_GRIDS, ESC2_A6_GRIDS, ESC2_A6_UNITS, ESC2_TRACE_MODE),
}


def stage_of(sealed: Mapping) -> Stage:
    """An A3 seal or a seal without ``stage`` is the v1 track."""
    name = sealed.get("stage", "v1")
    if name not in STAGES:
        raise ValueError(f"unknown stage {name!r}; one of {sorted(STAGES)}")
    return STAGES[name]


def held_out_units(stage: str = "v1") -> tuple:
    return tuple(P.LIVE_UNITS) + tuple(STAGES[stage].a6_units)


def trace_mode_of(stage: str, unit: str, model: str) -> str | None:
    """The device-mode folder of ``unit``'s timing-only traces of ``model`` on the track: the unit's single mode,
    or its per-model mode when the models were timed in different modes (rtx5080 on esc2). None = no traces
    registered for that (unit, model)."""
    mode = STAGES[stage].trace_mode.get(unit)
    if isinstance(mode, Mapping):
        return mode.get(model)
    return mode


# --------------------------------------------------------------------------- rows

def _check_units(held_out: str, train_units, stage: str = "v1") -> tuple:
    if held_out not in held_out_units(stage):
        raise ValueError(f"held_out must be one of {held_out_units(stage)} on stage {stage}")
    units = tuple(u for u in TRAIN_UNITS if u != held_out) if train_units is None else tuple(train_units)
    bad = [u for u in units if u not in TRAIN_UNITS]
    if bad:
        raise ValueError(f"training units must be v1 LIVE units {TRAIN_UNITS}; got {bad}")
    if held_out in units:
        raise ValueError(f"{held_out} is both held out and a training unit")
    if not units:
        raise ValueError("no training units")
    return units


def _grid_rows(raw: Sequence[Mapping], hashes, model: str, units) -> tuple[list[dict], list[dict]]:
    """Confirmatory rows of the grids ``hashes``: ``kind=episode``, ``prereg=v1``, ``sweep_grid=`` one of them,
    device in ``units``, LIVE, ``model``, not A1, from a clean tree. -> ``(rows, excluded)``."""
    keep, excl = [], []
    for r in raw:
        if r.get("kind") != "episode" or "prereg=v1" not in (r.get("notes") or ""):
            continue
        if P.notes_of(r).get("sweep_grid", "") not in hashes or r.get("device") not in units:
            continue
        if r.get("clock") != "LIVE" or r.get("model") != model or P._is_a1(r):
            continue
        if (r.get("dirty") or "").strip().lower() == "true":
            excl.append({"run_id": r.get("run_id", ""), "reason": "dirty=true"})
            continue
        keep.append(dict(r))
    return keep, excl


def training_rows(raw: Sequence[Mapping], model: str, units: Sequence[str], stage: str = "v1") -> list[dict]:
    """v1: A3's selection rule on ``units`` (confirmatory LIVE rows of ``model`` from the L1 grids, pilot and
    sweep, A1 rows excluded: :func:`latmpc.analysis.prereg._l1_rows`). Other tracks: the same rule on the
    track's own grids (:func:`_grid_rows`); refused while the track has no frozen grids."""
    st = STAGES[stage]
    if st.train_grids is None:
        return [r for r in P._l1_rows(raw, "sweep", model) if r.get("device") in units]
    if not st.train_grids:
        raise ValueError(f"stage {stage}: no training grids registered yet ({st.description})")
    return _grid_rows(raw, set(st.train_grids), model, units)[0]


def a6_rows(raw: Sequence[Mapping], unit: str, model: str, stage: str = "v1") -> tuple[list[dict], list[dict]]:
    """Confirmatory rows of ``unit``'s laptop grid on the track (:func:`_grid_rows`). -> ``(rows, excluded)``."""
    st = STAGES[stage]
    want = {h for h, g in st.a6_grids.items() if g == st.a6_units[unit]}
    return _grid_rows(raw, want, model, (unit,))


def heldout_rows(raw: Sequence[Mapping], unit: str, model: str, stage: str = "v1") -> tuple[list[dict], list[dict]]:
    """The held-out unit's scored rows: its laptop grid on the track, or a v1 unit's own rows of the track (A3)."""
    st = STAGES[stage]
    if unit in st.a6_units:
        return a6_rows(raw, unit, model, stage)
    if st.train_grids is None:
        return [r for r in P._l1_rows(raw, "sweep", model) if r["device"] == unit], []
    return _grid_rows(raw, set(st.train_grids), model, (unit,))


def flown_rows(raw: Sequence[Mapping], unit: str, stage: str = "v1") -> list[str]:
    """Run IDs that make the track's seal too late. v1: any ``prereg=v1`` episode row of the unit (A3's rule) plus
    any row of its v1 laptop grid whatever its tags. Other tracks: any row of the unit on the track's grids
    (training grids or laptop grid), whatever its tags; its rows on another track are reported, not refused."""
    st = STAGES[stage]
    ids = list(SA._prereg_rows_of(raw, unit)) if stage == "v1" else []
    want = set(st.a6_grids) | set(st.train_grids or {})
    ids += [r.get("run_id", "") for r in raw if r.get("device") == unit
            and P.notes_of(r).get("sweep_grid", "") in want and r.get("run_id", "") not in ids]
    return ids


def other_track_rows(raw: Sequence[Mapping], unit: str, stage: str) -> list[str]:
    """The unit's ``prereg=v1`` episode rows that are not on this track (seen before the seal, not in the fit)."""
    if stage == "v1":
        return []
    st = STAGES[stage]
    want = set(st.a6_grids) | set(st.train_grids or {})
    return sorted(r.get("run_id", "") for r in raw if r.get("kind") == "episode" and r.get("device") == unit
                  and "prereg=v1" in (r.get("notes") or "") and P.notes_of(r).get("sweep_grid", "") not in want)


def exploratory_rows(raw: Sequence[Mapping], unit: str, model: str) -> list[dict]:
    """The unit's LIVE episode rows without ``prereg=v1`` (for the laptop: the Nov 21 device points)."""
    return [dict(r) for r in raw if r.get("kind") == "episode" and r.get("device") == unit
            and r.get("clock") == "LIVE" and r.get("model") == model and "prereg=v1" not in (r.get("notes") or "")]


def identifiable_features(ers: Sequence, features) -> tuple[list, list]:
    """``features`` without any column that is constant over ``ers`` (description models only: on ``exact``,
    m = 1 on every training row). -> ``(kept, dropped)``."""
    feats = list(env._features(features))
    keep = [f for f in feats if len(ers) and float(np.ptp(env._column(ers, f))) > 0]
    return keep, [f for f in feats if f not in keep]


def discover_traces(unit: str, model: str, base, stage: str = "v1") -> list[Path]:
    """The unit's fixed-clock ``what=plan`` traces of ``model`` on the track: one fp32, U = 10 file per S in
    :data:`TRACE_S` under ``traces/<unit>/<mode>/timing/<model>/`` (more than one for an S is an error; a missing
    S is skipped). The mode folder is :func:`trace_mode_of`; a (unit, model) without one has no traces."""
    mode = trace_mode_of(stage, unit, model)
    if not mode:
        return []
    d = Path(base) / "traces" / unit / mode / "timing" / model
    out = []
    for S in TRACE_S:
        hits = sorted(d.glob(f"timing_plan_*_fp32_S{S}_U{TRACE_U}_*.csv"))
        if len(hits) > 1:
            raise ValueError(f"{len(hits)} candidate traces for {unit}/{model} S {S} in {d}: pick one with --trace")
        out += hits
    return out


# --------------------------------------------------------------------------- crash-probability score

CRASH_CALIBRATION_MAX = 0.10


def crash_probability(block: Mapping, rows: Sequence) -> tuple[np.ndarray, str]:
    """Per-row crash probability: the variant's own (hurdle) or, for a variant without one (frozen), the implied
    one, 1 where the predicted log RMSE reaches log(cap) and 0 elsewhere. -> ``(p, "model" | "implied")``."""
    var = variant_of(block)
    p = var.p_crash(block, rows)
    if p is not None:
        return np.asarray(p, float), "model"
    return (np.asarray(var.predict(block, rows), float) >= LOG_CAP - 1e-12).astype(float), "implied"


UNINFORMATIVE_MAX_CRASHES = 1     # A6: a unit with at most this many crashed rows ...
UNINFORMATIVE_MAX_P = 0.05        # ... or whose largest predicted p is below this: a pass is "uninformative"


def crash_score(p: Sequence[float], y: Sequence[float], base_rate: float) -> dict:
    """A6's crash-probability rule on one held-out unit: Brier skill against the constant ``base_rate`` (the
    training crash rate) must be > 0, and |observed crash fraction - mean p| <= 0.10. Pass = both."""
    p, y = np.asarray(p, float), np.asarray(y, float)
    out = {"n": int(len(y)), "n_crashed": int(y.sum()) if len(y) else 0, "train_crash_rate": float(base_rate),
           "observed_crash_fraction": None, "mean_p": None, "brier": None, "brier_ref": None, "brier_skill": None,
           "calibration_gap": None, "skill_ok": None, "calibration_ok": None, "passes": None, "note": ""}
    if not len(y):
        out["note"] = "no held-out rows"
        return out
    brier = float(np.mean((p - y) ** 2))
    ref = float(np.mean((base_rate - y) ** 2))
    gap = abs(float(y.mean()) - float(p.mean()))
    skill = (1.0 - brier / ref) if ref > 0 else None
    out.update(observed_crash_fraction=float(y.mean()), mean_p=float(p.mean()), brier=brier, brier_ref=ref,
               brier_skill=skill, calibration_gap=gap, calibration_ok=bool(gap <= CRASH_CALIBRATION_MAX))
    if skill is None:
        out["note"] = "the constant predictor is exact on these rows (Brier 0): skill undefined"
        out["skill_ok"] = False
    else:
        out["skill_ok"] = bool(skill > 0)
    out["passes"] = bool(out["skill_ok"] and out["calibration_ok"])
    # A6 (PREREG section 10, critic fix 1, declared before the data): with at most 1 crash, or a largest p below
    # 0.05, a pass says nothing about the cliff (a constant p = 0 passes the same rule).
    out["max_p"] = float(p.max())
    out["uninformative"] = bool(out["n_crashed"] <= UNINFORMATIVE_MAX_CRASHES or out["max_p"] < UNINFORMATIVE_MAX_P)
    if out["passes"] and out["uninformative"]:
        out["note"] = "few crashes predicted and observed: uninformative about the cliff"
    out["reading"] = ("crash prediction fails" if not out["passes"] else
                      out["note"] if out["uninformative"] else "crash prediction holds")
    return out


# --------------------------------------------------------------------------- seal

def _by_unit(ers) -> dict:
    out: dict = {}
    for r in ers:
        t = out.setdefault(r.device, {"n": 0, "crashed": 0})
        t["n"] += 1
        t["crashed"] += int(r.crashed is True)
    return dict(sorted(out.items()))


def _cells(block: Mapping, ers: Sequence, by_raw: Mapping) -> list[dict]:
    """Per (policy, S) cell: the block's predicted RMSE (mean log prediction, band as A3), the observed geometric
    mean, crashes, and (hurdle) the mean crash probability."""
    var = variant_of(block)
    cells: dict = {}
    for r in ers:
        cells.setdefault((r.policy, int(round(float(by_raw[r.run_id].get("S") or 0)))), []).append(r)
    table = []
    for (pol, S), rs in sorted(cells.items()):
        logp = var.predict(block, rs)
        pred, lo, hi = interval(block, float(np.mean(logp)))
        c = {"policy": pol, "S": S, "n": len(rs), "predicted_m": pred, "band_m": [lo, hi],
             "observed_geo_mean_m": float(np.exp(np.mean(np.log([r.y for r in rs])))),
             "n_crashed": sum(1 for r in rs if r.crashed is True)}
        pc = var.p_crash(block, rs)
        if pc is not None:
            c["p_crash_mean"] = float(np.mean(pc))
        table.append(c)
    return table


def predict_from_trace(block: Mapping, path) -> dict:
    """(B, Lambda, m) of a plan trace (:func:`latmpc.analysis.sealed.trace_coordinates`), then the block's
    prediction and band; for ``frozen`` this equals :func:`latmpc.analysis.sealed.predict_from_trace`."""
    c = SA.trace_coordinates(path)
    var = variant_of(block)
    row = [_rowx(c["B"], c["lambda"], c["m"])]
    pred, lo, hi = interval(block, float(var.predict(block, row)[0]))
    out = {**c, "sha256": hashlib.sha256(Path(path).read_bytes()).hexdigest(), "predicted_rmse_m": pred,
           "band_m": [lo, hi]}
    pc = var.p_crash(block, row)
    if pc is not None:
        out["p_crash"] = float(pc[0])
    return out


def _seal_block(raw, held_out, model, features, var, units, trace_base, traces, describe: bool,
                stage: str = "v1") -> dict:
    ers, skipped, _ = P._fa(training_rows(raw, model, units, stage), trace_base)
    dropped: list = []
    if describe:
        features, dropped = identifiable_features(ers, features)
    ids = sorted(r.run_id for r in ers)
    block = {"variant": var.name, "model": model, "features": features, "target": env.FA_TARGET,
             "units": sorted({r.device for r in ers}), "train_units": list(units), "train_run_ids": ids,
             "train_run_ids_sha256": SA._ids_sha(ids), "n_train": len(ids), "n_skipped": len(skipped),
             "n_train_by_unit": _by_unit(ers), "train_crash_rate": float(np.mean(_crash_flag(ers))) if ers else None,
             "fit": var.fit(ers, features), "train_range": SA._range(ers)}
    if describe:
        block["features_dropped"] = dropped
    block["trace_predictions"] = []
    for p in traces:
        tp = predict_from_trace(block, p)
        try:
            tp["trace"] = str(Path(p).resolve().relative_to(Path(trace_base).resolve()))
        except (TypeError, ValueError):
            tp["trace"] = str(p)
        tp["outside_train_range"] = SA._outside(_rowx(tp["B"], tp["lambda"], tp["m"]), block["train_range"])
        block["trace_predictions"].append(tp)
    ex = exploratory_rows(raw, held_out, model)
    ex_ers, ex_skipped, ex_by = P._fa(ex, trace_base)
    modes: dict = {}
    for r in ex_ers:
        modes.setdefault(ex_by[r.run_id].get("device_mode", ""), []).append(r)
    block["exploratory_seen_not_in_fit"] = {
        "note": "the held-out unit's LIVE rows without prereg=v1 (seen by the authors before the seal; not in the "
                "fit, not in the score); predictions from this seal, a description",
        "n": len(ex_ers), "n_skipped": len(ex_skipped),
        "by_mode": {mode: {"n": len(rs), "run_ids": sorted(r.run_id for r in rs), "cells": _cells(block, rs, ex_by)}
                    for mode, rs in sorted(modes.items())}}
    return block


def _code_sha(root: Path) -> dict:
    out = {}
    for rel in CODE_FILES:
        p = root / rel
        out[rel] = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
    return out


def seal(raw: Sequence[Mapping], held_out: str, *, variant: str = "frozen", model: str = P.PRIMARY_MODEL,
         features: str = "base", train_units: Sequence[str] | None = None, git_commit: str = "", dirty: str = "",
         manifest_sha256: str = "", trace_base=None, traces: Mapping | None = None,
         describe: Sequence[str] = DESCRIPTION_MODELS, stage: str = "v1") -> dict:
    """Fit ``variant`` on the track's training rows of ``train_units`` (default: every v1 LIVE unit except
    ``held_out``; v1 = A3's rule) and return the sealed record. Refuses when ``held_out`` has flown on the track
    (:func:`flown_rows`). ``traces`` maps a model to its plan traces (timing-only predictions); ``describe`` are
    the description models sealed beside."""
    if stage not in STAGES:
        raise ValueError(f"unknown stage {stage!r}; one of {sorted(STAGES)}")
    st = STAGES[stage]
    units = _check_units(held_out, train_units, stage)
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant!r}; registered: {sorted(VARIANTS)}")
    var = VARIANTS[variant]
    why = refusal(variant, stage)
    if why:
        raise ValueError(f"variant {variant!r} is not sealed on stage {stage}: {why}")
    already = flown_rows(raw, held_out, stage)
    if already:
        raise ValueError(f"{held_out} already has {len(already)} confirmatory row(s) (first {already[0]}): "
                         "too late to seal")
    traces = dict(traces or {})
    rec = _seal_block(raw, held_out, model, features, var, units, trace_base, traces.get(model, ()), False, stage)
    test_grid = ({"name": st.a6_units[held_out],
                  "hash": [h for h, g in st.a6_grids.items() if g == st.a6_units[held_out]]}
                 if held_out in st.a6_units else {"name": "the unit's own rows of the track (A3 rule on v1)"})
    head = {"amendment": AMENDMENT, "stage": stage, "variant": var.name,
            "role": var.role or ("primary" if var.name == PRIMARY_VARIANT else "comparison"),
            "variant_description": var.description, "held_out": held_out, "test_grid": test_grid,
            "sealed_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "git_commit": git_commit, "dirty": dirty, "manifest_sha256": manifest_sha256,
            "n_manifest_rows": len(raw), "code_sha256": _code_sha(_HERE.parents[2]),
            "rule": "PREREG section 6 steps 2-4 on the held-out unit (bias CI within +-log 1.25, RMS <= 1.5 "
                    "sigma_pair); A6 reports each variant's bias sign and size, with no directional claim",
            "crash_rule": "Brier skill vs the training crash rate > 0 and |observed crash fraction - mean p| <= "
                          f"{CRASH_CALIBRATION_MAX} (hurdle: its p; frozen: implied p = 1 at the cap, a description)"}
    rec = {**head, **rec}
    rec["seen_other_track_rows"] = other_track_rows(raw, held_out, stage)
    rec["description"] = {}
    for dm in describe:
        if dm == model:
            continue
        try:
            rec["description"][dm] = _seal_block(raw, held_out, dm, features, var, units, trace_base,
                                                 traces.get(dm, ()), True, stage)
        except env.EnvelopeError as e:
            rec["description"][dm] = {"variant": var.name, "model": dm, "error": str(e)}
    return env._jsonable(rec)


# --------------------------------------------------------------------------- score

OUTSIDE_PROTOCOL = Path(__file__).resolve().parents[2] / "results" / "prereg" / "a6_outside_protocol.json"


def outside_protocol_ids(path: Path = OUTSIDE_PROTOCOL) -> set:
    """Run IDs set aside as flown outside A6's protocol (D-067): never scored, listed with the reason in the file."""
    try:
        return set(json.loads(Path(path).read_text(encoding="utf-8")).get("run_ids", []))
    except FileNotFoundError:
        return set()


WALL_SIM_MAX = 1.05          # A6: a laptop row whose plant ran slower than this is excluded from both rules (D-064)
SLOW_PLANT_MAX_SHARE = 0.10  # A6: more excluded rows than this share and the unit's verdicts read "not scored"


def wall_per_sim(r: Mapping) -> float | None:
    """Wall seconds per simulated second of a LIVE row: (loop_unix1 - loop_unix0) / sweep_T_s, from its notes."""
    n = P.notes_of(r)
    try:
        return (float(n["loop_unix1"]) - float(n["loop_unix0"])) / float(n["sweep_T_s"])
    except (KeyError, ValueError, ZeroDivisionError):
        return None


def split_slow_plant(rows: Sequence[Mapping]) -> tuple[list, list]:
    """(kept rows, [{run_id, wall_per_sim}] of excluded rows). A row without the notes is kept and flagged None.
    An A2 planner blow-up ends the controller window early (wall/sim < 1); only rows above WALL_SIM_MAX go."""
    kept, slow = [], []
    for r in rows:
        w = wall_per_sim(r)
        if w is not None and w > WALL_SIM_MAX:
            slow.append({"run_id": r.get("run_id", ""), "wall_per_sim": round(w, 4)})
        else:
            kept.append(r)
    return kept, slow


def _variant_fit(var: Variant, raw, sealed: Mapping, tr: Sequence, features, trace_base,
                 ridge: float | None = None) -> tuple[dict, list]:
    """``var``'s fit block and its fit rows: ``tr`` (the seal's training rows) for a sealed variant, or the rows a
    retrodiction-only variant chooses (``var.fit_rows``, given ``tr`` as ``live``). ``ridge`` only for a ``ridged``
    variant; None = the recorded ``ridge_mode`` "fallback"."""
    kw: dict = {}
    if ridge is not None:
        if not var.ridged:
            raise ValueError(f"variant {var.name!r} has no ridge: --ridge applies to "
                             f"{sorted(v for v in VARIANTS if VARIANTS[v].ridged)}")
        kw["ridge"] = float(ridge)
    if var.fit_rows is None:
        return var.fit(tr, features, **kw), list(tr)
    fit_raw = var.fit_rows(raw, sealed)
    ers, skipped, by = P._fa(fit_raw, trace_base)
    if skipped:
        raise ValueError(f"{len(skipped)} of {var.name}'s fit rows have no failure-aware target "
                         f"(first {skipped[0]})")
    return var.fit(ers, features, live=tr, raw=by, **kw), ers


def _recorded_ridge(var: Variant, fit: Mapping) -> float | None:
    """The fixed ridge a fit block records (``ridge_mode`` "fixed"), else None (fallback rule on refit)."""
    c = fit.get("crash") or {}
    return float(c["ridge"]) if var.ridged and c.get("ridge_mode") == "fixed" else None


def _score_block(raw, block, held_out, n_boot, seed, trace_base, stage: str = "v1") -> tuple[dict, list]:
    var = variant_of(block)
    by_id = {r.get("run_id", ""): r for r in raw}
    missing = [i for i in block["train_run_ids"] if i not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} sealed training rows are not in the manifest (first {missing[0]})")
    train_raw = [by_id[i] for i in block["train_run_ids"]]
    tr, _, _ = P._fa(train_raw, trace_base)
    refit, _ = _variant_fit(var, raw, {**block, "stage": stage}, tr, block["features"], trace_base,
                            _recorded_ridge(var, block["fit"]))
    if not var.same_fit(refit, block["fit"]):
        raise ValueError("refit on the sealed rows does not reproduce the sealed coefficients")
    test_raw, excluded = heldout_rows(raw, held_out, block["model"], stage)
    outside = outside_protocol_ids()
    n_before = len(test_raw)
    test_raw = [r for r in test_raw if r.get("run_id", "") not in outside]   # D-067: set aside, listed in the file
    n_outside = n_before - len(test_raw)
    test_raw, slow = split_slow_plant(test_raw)     # A6: declared real-time rule (D-064), before the data
    te, te_skipped, te_by = P._fa(test_raw, trace_base)
    ref_of = {**{r["run_id"]: r.get("ref_id", "") for r in train_raw},
              **{k: v.get("ref_id", "") for k, v in te_by.items()}}
    key_of = lambda r: (ref_of.get(r.run_id, ""), str(r.seed))  # noqa: E731
    out = {"variant": var.name, "model": block["model"], "n_test": len(te), "coefficients_reproduced": True,
           "test": var.paired(tr, te, key_of, block, n_boot, seed), "run_ids": sorted(r.run_id for r in te),
           "n_test_skipped": len(te_skipped), "n_test_excluded_dirty": len(excluded),
           "excluded_slow_plant": slow, "n_test_excluded_slow_plant": len(slow),
           "n_test_excluded_outside_protocol": n_outside}
    n_all = len(te) + len(slow)
    if n_all and len(slow) > SLOW_PLANT_MAX_SHARE * n_all:
        out["not_scored"] = (f"plant not real time: {len(slow)} of {n_all} rows have wall/sim > {WALL_SIM_MAX} "
                             f"(more than {SLOW_PLANT_MAX_SHARE:.0%})")
    rng = block.get("train_range")
    out["n_outside_train_range"] = (sum(1 for r in te if SA._outside(r, rng)) if rng else None)
    out["cells"] = _cells(block, te, te_by)
    p, kind = crash_probability(block, te) if te else (np.zeros(0), "")
    cs = crash_score(p, _crash_flag(te), float(np.mean(_crash_flag(tr))))
    cs["p_kind"] = kind or ("implied" if var.name == "frozen" else "model")
    out["crash"] = cs
    return out, te


def score(raw: Sequence[Mapping], sealed: Mapping, n_boot: int = P.N_BOOT, seed: int = P.BOOT_SEED,
          trace_base=None) -> dict:
    """Refit the sealed variant on the sealed run IDs (must reproduce the sealed coefficients), then section 6 on
    the held-out unit's confirmatory rows of the primary model; the description models the same way."""
    held_out = sealed["held_out"]
    stage = stage_of(sealed).name
    out, te = _score_block(raw, sealed, held_out, n_boot, seed, trace_base, stage)
    out["held_out"] = held_out
    out["stage"] = stage
    out["role"] = sealed.get("role", "comparison (A3)")
    # Prospectiveness, as A3: run IDs carry the recording host's local time, so only stamps more than 14 h
    # before the seal (UTC) are certainly older than it; rows within 14 h of it are counted as uncertain.
    sealed_at = _dt.datetime.fromisoformat(sealed["sealed_utc"]).replace(tzinfo=None)
    before, unsure = [], []
    for r in te:
        st = SA._stamp(r.run_id)
        if st is None or abs((st - sealed_at).total_seconds()) <= 14 * 3600:
            unsure.append(r.run_id)
        elif st < sealed_at:
            before.append(r.run_id)
    out["rows_before_seal"] = sorted(before)
    out["rows_near_seal_uncertain"] = len(unsure)
    t = out["test"]
    out["verdict"] = ("not run (" + t["note"] + ")" if t["passes"] is None
                      else ("prediction holds" if t["passes"] else "prediction fails"))
    if before:
        out["verdict"] = "not prospective (" + str(len(before)) + " held-out rows recorded before the seal)"
    if t.get("bias") is not None:
        out["bias_sign"] = "negative (flew better than predicted)" if t["bias"] < 0 else "positive (flew worse)"
    c = out["crash"]
    out["crash_verdict"] = ("not run (" + c["note"] + ")" if c["passes"] is None
                            else ("crash prediction holds" if c["passes"] else "crash prediction fails"))
    if c.get("p_kind") == "implied":
        out["crash_verdict"] += " (implied p: a description)"
    if before:
        out["crash_verdict"] = out["verdict"]
    out["description"] = {}
    for dm, blk in (sealed.get("description") or {}).items():
        if "error" in blk:
            out["description"][dm] = {"error": blk["error"]}
            continue
        d, _ = _score_block(raw, blk, held_out, n_boot, seed, trace_base, stage)
        out["description"][dm] = d
    return env._jsonable(out)


# --------------------------------------------------------------------------- retrodiction (exploratory)

RETRO_VARIANT = "twocause"
RETRO_DIR = Path(__file__).resolve().parents[2] / "results" / "exploratory"


def retro_variants() -> list[str]:
    """The variants ``retrodict`` fits: every registered one refused on every track (twocause, budget_rate, simcal)."""
    return sorted(v for v in VARIANTS if VARIANTS[v].refused_everywhere)


def retro_name(sealed_path, variant: str = RETRO_VARIANT) -> str:
    """``<seal stem minus _sealed>_<variant>_retro.json``."""
    stem = Path(sealed_path).stem
    stem = stem[: -len("_sealed")] if stem.endswith("_sealed") else stem
    return f"{stem}_{variant}_retro.json"


def budget_rate_reference(fit_rows: Sequence, te: Sequence, brier: float | None) -> dict:
    """The critic's crash-skill reference (2026-11-25): the Brier score of ``budget_rate``'s crash part fitted on
    ``fit_rows`` (:func:`_budget_rate_crash_part`), on the held-out rows ``te``, and the skill ``1 - brier / ref``
    of a variant's ``brier`` against it. -> ``{brier_ref_budget, brier_skill_vs_budget_rate, ...}``."""
    out = {"brier_ref_budget": None, "brier_skill_vs_budget_rate": None,
           "brier_ref_budget_source": "Laplace-smoothed per-budget crash rate of the variant's fit rows "
                                      "(budget_rate's crash part), nearest rounded B level in log B"}
    if not len(te) or not len(fit_rows):
        return out
    part = _budget_rate_crash_part(fit_rows)
    y = _crash_flag(te)
    ref = float(np.mean((_budget_rate_p(part, te) - y) ** 2))
    out["brier_ref_budget"] = ref
    out["brier_ref_budget_levels"] = {"levels_B": part["levels_B"], "n": part["n"], "crashed": part["crashed"],
                                      "p": part["p"]}
    if brier is not None and ref > 0:
        out["brier_skill_vs_budget_rate"] = 1.0 - float(brier) / ref
    return out


def retrodict(raw: Sequence[Mapping], sealed: Mapping, *, variant: str = RETRO_VARIANT,
              committed_score: Mapping | None = None, n_boot: int = P.N_BOOT, seed: int = P.BOOT_SEED,
              trace_base=None, ridge: float | None = None) -> dict:
    """Exploratory, post hoc: fit ``variant`` on exactly the committed seal's ``train_run_ids`` (its features and
    track), or on the rows the variant chooses for itself (``Variant.fit_rows``: ``simcal``'s simulation rows), and
    score it on the held-out rows the committed score used (A6's selection, as :func:`score`), with the same paired
    rule and :func:`crash_score`, plus the Brier skill against the per-budget crash rate of the fit rows
    (:func:`budget_rate_reference`). ``ridge``: a fixed ridge for a ``ridged`` variant (None = the fallback rule).
    Raises if the rows differ from ``committed_score``'s ``run_ids``. The seal's description models are not
    refitted. -> the record (no file)."""
    var = VARIANTS[variant]
    by_id = {r.get("run_id", ""): r for r in raw}
    missing = [i for i in sealed["train_run_ids"] if i not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} sealed training rows are not in the manifest (first {missing[0]})")
    tr, skipped, _ = P._fa([by_id[i] for i in sealed["train_run_ids"]], trace_base)
    if skipped or len(tr) != len(sealed["train_run_ids"]):
        raise ValueError(f"{len(skipped)} of the seal's training rows have no failure-aware target")
    stage = stage_of(sealed).name
    fit, fit_rows = _variant_fit(var, raw, sealed, tr, sealed["features"], trace_base, ridge)
    block = {"variant": var.name, "model": sealed["model"], "features": sealed["features"],
             "target": env.FA_TARGET, "train_run_ids": list(sealed["train_run_ids"]),
             "train_run_ids_sha256": SA._ids_sha(sorted(sealed["train_run_ids"])), "n_train": len(tr),
             "n_train_by_unit": _by_unit(tr), "train_crash_rate": float(np.mean(_crash_flag(tr))),
             "fit": fit, "train_range": sealed.get("train_range") or SA._range(tr)}
    out, te = _score_block(raw, block, sealed["held_out"], n_boot, seed, trace_base, stage)
    if committed_score is not None and sorted(committed_score.get("run_ids", [])) != out["run_ids"]:
        a, b = set(committed_score.get("run_ids", [])), set(out["run_ids"])
        raise ValueError(f"held-out rows differ from the committed score's ({len(b - a)} new, {len(a - b)} gone)")
    out["crash"] = {**out["crash"], **budget_rate_reference(fit_rows, te, out["crash"].get("brier"))}
    t, c = out["test"], out["crash"]
    own = (f"; its crash part is fitted on {len(fit_rows)} rows it chose itself (see fit.fit_rows), not on the "
           "seal's training rows" if var.fit_rows is not None else "")
    rec = {"exploratory": True, "post_hoc": True,
           "note": f"{var.name} was chosen after these held-out rows were seen: a retrodiction, not a prediction; "
                   "no claim of the sealed protocol rests on it" + own,
           "variant": var.name, "variant_description": var.description, "stage": stage,
           "held_out": sealed["held_out"],
           "fit_rows_source": ("the seal's train_run_ids" if var.fit_rows is None
                               else f"{var.name}'s own rows (fit.fit_rows); train_run_ids below are the seal's, "
                                    "used for the paired rule and the survivor constant"),
           **{k: v for k, v in block.items() if k != "variant"},
           "verdict": ("not run (" + t["note"] + ")" if t["passes"] is None
                       else "retrodiction holds (post hoc)" if t["passes"] else "retrodiction fails (post hoc)"),
           "crash_verdict": ("not run (" + c["note"] + ")" if c["passes"] is None
                             else c["reading"] + " (post hoc)")}
    if t.get("bias") is not None:
        rec["bias_sign"] = "negative (flew better than predicted)" if t["bias"] < 0 else "positive (flew worse)"
    rec.update({k: out[k] for k in ("test", "crash", "cells", "run_ids", "n_test", "n_test_skipped",
                                     "n_test_excluded_dirty", "n_test_excluded_slow_plant",
                                     "n_test_excluded_outside_protocol", "n_outside_train_range")})
    if "not_scored" in out:
        rec["not_scored"] = out["not_scored"]
    if committed_score is not None:
        rec["committed_score_same_rows"] = True
        cs = committed_score
        rec["sealed_comparison"] = {"variant": cs.get("variant", sealed.get("variant", "frozen")),
                                    "verdict": cs.get("verdict"), "crash_verdict": cs.get("crash_verdict"),
                                    "test": cs.get("test"), "crash": cs.get("crash")}
    return env._jsonable(rec)


# --------------------------------------------------------------------------- CLI

def seal_name(unit: str, variant: str, stage: str = "v1") -> str:
    return f"a6_{stage}_{unit}_{variant}_sealed.json"


def _summary(rec: Mapping) -> list[str]:
    bu = ", ".join(f"{u} {t['n']} ({t['crashed']} crashed)" for u, t in rec["n_train_by_unit"].items())
    lines = [f"[{rec.get('stage', 'v1')}/{rec['variant']} ({rec.get('role', '')})] held out {rec['held_out']}, model "
             f"{rec['model']}: {rec['n_train']} training rows ({bu}); skipped {rec['n_skipped']}; training crash rate "
             f"{rec.get('train_crash_rate', float('nan')):.3f}"]
    for tp in rec.get("trace_predictions", []):
        pc = f", p_crash {tp['p_crash']:.2f}" if "p_crash" in tp else ""
        lines.append(f"  trace S {tp['S']:.0f}: B {tp['B']:.0f}, Lambda {tp['lambda']:.2f}, m {tp['m']:.2f} -> "
                     f"{tp['predicted_rmse_m']:.2f} m [{tp['band_m'][0]:.2f}, {tp['band_m'][1]:.2f}]{pc}"
                     + (" (outside the training range)" if tp["outside_train_range"] else ""))
    ex = rec.get("exploratory_seen_not_in_fit") or {}
    for mode, t in (ex.get("by_mode") or {}).items():
        cells = "; ".join(f"{c['policy'].split('/')[0]} S{c['S']} pred {c['predicted_m']:.2f} obs "
                          f"{c['observed_geo_mean_m']:.2f}" for c in t["cells"])
        lines.append(f"  seen, not in the fit ({mode}, {t['n']} rows): {cells}")
    for dm, blk in (rec.get("description") or {}).items():
        if "error" in blk:
            lines.append(f"  description {dm}: {blk['error']}")
            continue
        preds = ", ".join(f"S {tp['S']:.0f} {tp['predicted_rmse_m']:.2f} m" for tp in blk.get("trace_predictions", []))
        lines.append(f"  description {dm}: {blk['n_train']} rows, features {blk['features']} (dropped "
                     f"{blk.get('features_dropped')}); traces: {preds or 'none'}")
    return lines


def main(argv=None) -> int:
    here = _HERE.parents[2]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seal")
    s.add_argument("--manifest", default=str(here / "manifest.csv"))
    s.add_argument("--stage", default="v1", choices=sorted(STAGES), help="track: v1 or esc2 (A5's in-between track)")
    s.add_argument("--held-out", required=True,
                   choices=sorted({u for st in STAGES for u in held_out_units(st)}))
    s.add_argument("--variant", action="append", default=None,
                   help="repeatable; default every registered variant not refused on the stage ("
                        + "; ".join(f"{st}: {default_variants(st)}" for st in sorted(STAGES)) + ")")
    s.add_argument("--train-unit", action="append", default=None,
                   help="repeatable; default every v1 LIVE unit except the held-out one")
    s.add_argument("--trace", action="append", default=None, help="MODEL=PATH (repeatable); default: discovered")
    s.add_argument("--no-traces", action="store_true")
    s.add_argument("--trace-base", default=None, help="per-tick log base (default: the manifest's folder)")
    s.add_argument("--out-dir", required=True)
    t = sub.add_parser("trace")
    t.add_argument("--sealed", required=True)
    t.add_argument("traces", nargs="+")
    c = sub.add_parser("score")
    c.add_argument("--manifest", default=str(here / "manifest.csv"))
    c.add_argument("--sealed", required=True)
    c.add_argument("--trace-base", default=None, help="per-tick log base (default: the manifest's folder)")
    c.add_argument("--out", required=True)
    r = sub.add_parser("retrodict", help="exploratory, post hoc: fit a retrodiction-only variant (twocause, "
                                         "budget_rate: on a committed seal's training rows; simcal: on the track's "
                                         "simulation rows) and score it on the rows its committed score used")
    r.add_argument("--manifest", default=str(here / "manifest.csv"))
    r.add_argument("--sealed", required=True)
    r.add_argument("--score", default=None, help="the committed score (default: the seal's sibling *_score.json)")
    r.add_argument("--variant", default=RETRO_VARIANT, choices=retro_variants())
    r.add_argument("--ridge", type=float, default=None,
                   help="twocause, simcal: always this ridge on the crash fit (recorded ridge_mode=fixed); default: "
                        f"none, {RIDGE_FALLBACK} only if the plain fit does not converge (ridge_mode=fallback)")
    r.add_argument("--trace-base", default=None, help="per-tick log base (default: the manifest's folder)")
    r.add_argument("--out-dir", default=str(RETRO_DIR))
    a = ap.parse_args(argv)
    if a.cmd == "retrodict":
        sp = Path(a.sealed)
        stem = sp.stem[: -len("_sealed")] if sp.stem.endswith("_sealed") else sp.stem
        scp = Path(a.score) if a.score else sp.with_name(f"{stem}_score.json")
        sealed = json.loads(sp.read_text(encoding="utf-8"))
        committed = json.loads(scp.read_text(encoding="utf-8"))
        base = Path(a.trace_base).resolve() if a.trace_base else Path(a.manifest).resolve().parent
        rec = retrodict(P.read_manifest(a.manifest), sealed, variant=a.variant, committed_score=committed,
                        trace_base=base, ridge=a.ridge)
        from latmpc.manifest import git_state
        commit, dirty = git_state()
        prov = {"source_seal": sp.name, "source_seal_sha256": hashlib.sha256(sp.read_bytes()).hexdigest(),
                "source_score": scp.name, "source_score_sha256": hashlib.sha256(scp.read_bytes()).hexdigest(),
                "manifest_sha256": hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),
                "git_commit": commit, "dirty": dirty, "code_sha256": _code_sha(here)}
        rec = {**{k: rec[k] for k in ("exploratory", "post_hoc", "note")}, **prov, **rec}
        out = Path(a.out_dir) / retro_name(sp, a.variant)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(rec, indent=1, sort_keys=False) + "\n", encoding="utf-8")
        t, cr, sc = rec["test"], rec["crash"], rec.get("sealed_comparison") or {}
        fc = rec["fit"].get("crash") or {}
        print(f"[{rec['stage']}/{rec['held_out']}/{rec['variant']}] {rec['verdict']}: bias {t['bias']}, CI {t['ci']}; "
              f"crash {cr['n_crashed']}/{cr['n']}, mean p {cr['mean_p']}, skill {cr['brier_skill']} (vs training "
              f"rate), {cr['brier_skill_vs_budget_rate']} (vs per-budget rate) -> {rec['crash_verdict']}")
        print(f"  fit rows: {rec['fit_rows_source']} (n {rec['fit']['n']}); ridge "
              f"{fc.get('ridge_mode', 'none')} {fc.get('ridge', '')}")
        print(f"  sealed {sc.get('variant')}: {sc.get('verdict')}; {sc.get('crash_verdict')}")
        print(f"  wrote {out}; sha256 {hashlib.sha256(out.read_bytes()).hexdigest()}")
        return 0
    if a.cmd == "seal":
        from latmpc.manifest import git_state
        variants = a.variant or default_variants(a.stage)
        unknown = [v for v in variants if v not in VARIANTS]
        if unknown:
            raise SystemExit(f"unknown variant(s) {unknown}; registered: {sorted(VARIANTS)}")
        refused = [f"{v}: {refusal(v, a.stage)}" for v in variants if refusal(v, a.stage)]
        if refused:
            raise SystemExit(f"stage {a.stage} refuses " + "; ".join(refused))
        _check_units(a.held_out, a.train_unit, a.stage)
        if STAGES[a.stage].train_grids == {}:
            raise SystemExit(f"stage {a.stage}: {STAGES[a.stage].description}")
        outs = {v: Path(a.out_dir) / seal_name(a.held_out, v, a.stage) for v in variants}
        exist = [str(p) for p in outs.values() if p.exists()]
        if exist:
            raise SystemExit(f"{', '.join(exist)} exists: the first committed seal counts; write any other seal "
                             "elsewhere and report it")
        base = Path(a.trace_base).resolve() if a.trace_base else Path(a.manifest).resolve().parent
        traces: dict = {}
        if a.trace:
            for item in a.trace:
                m, sep, p = item.partition("=")
                if not sep:
                    raise SystemExit("--trace takes MODEL=PATH")
                traces.setdefault(m, []).append(Path(p))
        elif not a.no_traces:
            for m in (P.PRIMARY_MODEL,) + tuple(DESCRIPTION_MODELS):
                traces[m] = discover_traces(a.held_out, m, base, a.stage)
        commit, dirty = git_state()
        raw = P.read_manifest(a.manifest)
        msha = hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest()
        recs = {v: seal(raw, a.held_out, variant=v, train_units=a.train_unit, git_commit=commit, dirty=dirty,
                        manifest_sha256=msha, trace_base=base, traces=traces, stage=a.stage)
                for v in variants}     # every variant fits before any file is written (no half set of seals)
        for v in variants:
            rec = recs[v]
            outs[v].parent.mkdir(parents=True, exist_ok=True)
            outs[v].write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
            print("\n".join(_summary(rec)))
            print(f"  wrote {outs[v]} (commit {commit[:8]}, dirty={dirty}); sha256 of the file:",
                  hashlib.sha256(outs[v].read_bytes()).hexdigest())
        return 0
    sealed = json.loads(Path(a.sealed).read_text(encoding="utf-8"))
    if a.cmd == "trace":
        for p in a.traces:
            r = predict_from_trace(sealed, p)
            pc = f", p_crash {r['p_crash']:.2f}" if "p_crash" in r else ""
            print(f"{Path(p).name}: B {r['B']:.0f}, Lambda {r['lambda']:.2f}, m {r['m']:.2f} -> "
                  f"{r['predicted_rmse_m']:.2f} m [{r['band_m'][0]:.2f}, {r['band_m'][1]:.2f}]{pc}")
        return 0
    rep = score(P.read_manifest(a.manifest), sealed,
                trace_base=Path(a.trace_base).resolve() if a.trace_base else Path(a.manifest).resolve().parent)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"a6_{stage_of(sealed).name}_{sealed['held_out']}_{variant_of(sealed).name}_score"
    (out / f"{name}.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    t = rep["test"]
    print(rep["verdict"], f"(bias {t['bias']}, CI {t['ci']}, RMS {t['rms']} vs 1.5 x {t['sigma_pair']}; outside the "
          f"training range: {rep['n_outside_train_range']} of {rep['n_test']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
