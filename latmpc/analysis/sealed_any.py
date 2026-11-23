"""Sealed held-out prediction for any compute unit (PREREG amendment A6, draft; D-065): A3, generalised.

    python3 -m latmpc.analysis.sealed_any seal  --stage v1 --held-out rtx5070 --out-dir results/prereg [--variant V ...]
    python3 -m latmpc.analysis.sealed_any score --sealed results/prereg/a6_v1_rtx5070_hurdle_sealed.json --out results/prereg
    python3 -m latmpc.analysis.sealed_any trace --sealed results/prereg/a6_v1_rtx5070_hurdle_sealed.json TRACE.csv [...]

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

``hurdle`` is A6's primary predictor and ``frozen`` the comparison (:data:`PRIMARY_VARIANT`). Two tracks
(:data:`STAGES`): ``v1`` (A3's rule, the laptop's ``pilot_laptop_*`` grids) and ``esc2`` (A5's in-between track,
refused until A5 is frozen and its grids are registered). Beside A3's log-RMSE rule each score applies the
crash-probability rule (:func:`crash_score`: Brier skill against the training crash rate > 0 and calibration gap
<= 0.10; ``frozen`` with its implied p, a description). Each variant seals into its own file
(``a6_<track>_<unit>_<variant>_sealed.json``). More variants are added to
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
A6_GRID_JOBS = {"pilot_laptop_gpu": 60, "pilot_laptop_cpu": 60}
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
    score's refit check; ``paired(tr, te, key_of, block, n_boot, seed)`` is section 6 steps 2-4."""
    name: str
    description: str
    fit: Callable
    predict: Callable
    p_crash: Callable
    same_fit: Callable
    paired: Callable


VARIANTS: dict = {}


def register_variant(v: Variant) -> Variant:
    if v.name in VARIANTS:
        raise ValueError(f"variant {v.name!r} is already registered")
    VARIANTS[v.name] = v
    return v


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


def _hurdle_fit(ers, features) -> dict:
    X, names = _X(ers, features)
    yc = _crash_flag(ers)
    ridge = 0.0
    lg = logistic_irls(X, yc)
    if not lg["converged"]:
        ridge = RIDGE_FALLBACK
        lg = logistic_irls(X, yc, ridge=ridge)
        if not lg["converged"]:
            raise env.EnvelopeError(f"crash logistic did not converge (ridge {ridge} too)")
    surv = [r for r in ers if r.crashed is not True]
    sf = env.fit(surv, features, target=env.FA_TARGET).as_dict()
    sf.pop("run_ids", None)              # the survivor IDs are the training IDs whose crash flag is 0
    block = {"kind": "hurdle", "names": list(names), "features": list(names[1:]), "target": env.FA_TARGET,
             "cap_m": CAP_M, "n": len(ers),
             "crash": {"coef": list(map(float, lg["coef"])), "ridge": ridge, "iterations": lg["iterations"],
                       "converged": lg["converged"], "loglik": lg["loglik"], "n_crashed": int(yc.sum()),
                       "flag": "crashed is True (L-37 notes flag; the failure-aware target is the 5 m cap there)"},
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
    p, mu = _hurdle_parts(block, X)
    return p * LOG_CAP + (1.0 - p) * np.minimum(mu, LOG_CAP)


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


def _hurdle_paired(tr, te, key_of, block, n_boot, seed) -> dict:
    ref = P.heldout_paired(tr, te, key_of, block["features"], n_boot, seed)    # frozen envelope, same rows
    if not te:
        return ref
    e_tr = _logy(tr) - _hurdle_predict(block, tr)
    e_te = _logy(te) - _hurdle_predict(block, te)
    out = paired_rule(tr, e_tr, te, e_te, key_of, n_boot, seed, sigma_pair=ref["sigma_pair"])
    out["sigma_pair_source"] = "frozen envelope on the same training rows (heldout_paired)"
    return out


register_variant(Variant(
    name="hurdle",
    description="cap-respecting: logistic crash part (IRLS ML on the features; ridge 1e-6 only if needed) and "
                "OLS survivor part on non-crashed rows; log prediction p log(cap) + (1 - p) min(mu_surv, log(cap))",
    fit=_hurdle_fit, predict=_hurdle_predict, p_crash=_hurdle_p_crash,
    same_fit=lambda a, b: (_coef_close(a["crash"]["coef"], b["crash"]["coef"])
                           and _coef_close(a["survivor"]["coef"], b["survivor"]["coef"])
                           and a["crash"]["ridge"] == b["crash"]["ridge"]),
    paired=_hurdle_paired))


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
    and ``a6_units`` {unit: grid name} are the laptop's grids on the track; ``trace_mode`` {unit: mode folder}."""
    name: str
    description: str
    train_grids: dict | None
    a6_grids: dict
    a6_units: dict
    trace_mode: dict


STAGES: dict = {
    "v1": Stage("v1", "v1 regime (calibrated 2 m/s GP refs, base_episode.yaml): A3's training rule on every v1 "
                      "LIVE unit; the laptop flies configs/prereg/pilot_laptop_{gpu,cpu}.yaml",
                None, A6_GRIDS, A6_UNITS, TRACE_MODE),
    # A5's in-between track (D-066). A5 is not frozen: after its freeze, fill train_grids with its esc2_* L1 grids
    # on the v1 LIVE units and a6_grids / a6_units with A6's A5-track laptop grids (copies of A5's Pi grid for
    # laptop-cpu and of A5's Orin GPU grid, vit30 level included, for rtx5070), and add them to A6_GRID_JOBS.
    "esc2": Stage("esc2", "A5's in-between track; not frozen, so not sealable yet", {}, {}, {}, {}),
}


def stage_of(sealed: Mapping) -> Stage:
    """An A3 seal or a seal without ``stage`` is the v1 track."""
    name = sealed.get("stage", "v1")
    if name not in STAGES:
        raise ValueError(f"unknown stage {name!r}; one of {sorted(STAGES)}")
    return STAGES[name]


def held_out_units(stage: str = "v1") -> tuple:
    return tuple(P.LIVE_UNITS) + tuple(STAGES[stage].a6_units)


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
    S is skipped)."""
    mode = STAGES[stage].trace_mode.get(unit)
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
            "role": "primary" if var.name == PRIMARY_VARIANT else "comparison",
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


def _score_block(raw, block, held_out, n_boot, seed, trace_base, stage: str = "v1") -> tuple[dict, list]:
    var = variant_of(block)
    by_id = {r.get("run_id", ""): r for r in raw}
    missing = [i for i in block["train_run_ids"] if i not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} sealed training rows are not in the manifest (first {missing[0]})")
    train_raw = [by_id[i] for i in block["train_run_ids"]]
    tr, _, _ = P._fa(train_raw, trace_base)
    if not var.same_fit(var.fit(tr, block["features"]), block["fit"]):
        raise ValueError("refit on the sealed rows does not reproduce the sealed coefficients")
    test_raw, excluded = heldout_rows(raw, held_out, block["model"], stage)
    test_raw, slow = split_slow_plant(test_raw)     # A6: declared real-time rule (D-064), before the data
    te, te_skipped, te_by = P._fa(test_raw, trace_base)
    ref_of = {**{r["run_id"]: r.get("ref_id", "") for r in train_raw},
              **{k: v.get("ref_id", "") for k, v in te_by.items()}}
    key_of = lambda r: (ref_of.get(r.run_id, ""), str(r.seed))  # noqa: E731
    out = {"variant": var.name, "model": block["model"], "n_test": len(te), "coefficients_reproduced": True,
           "test": var.paired(tr, te, key_of, block, n_boot, seed), "run_ids": sorted(r.run_id for r in te),
           "n_test_skipped": len(te_skipped), "n_test_excluded_dirty": len(excluded),
           "excluded_slow_plant": slow, "n_test_excluded_slow_plant": len(slow)}
    n_all = len(te) + len(slow)
    if n_all and len(slow) > SLOW_PLANT_MAX_SHARE * n_all:
        out["not_scored"] = (f"plant not real time: {len(slow)} of {n_all} rows have wall/sim > {WALL_SIM_MAX} "
                             f"(more than {SLOW_PLANT_MAX_SHARE:.0%})")
    rng = block.get("train_range")
    out["n_outside_train_range"] = (sum(1 for r in te if SA._outside(r, rng)) if rng else None)
    out["cells"] = _cells(block, te, te_by)
    p, kind = crash_probability(block, te) if te else (np.zeros(0), "")
    cs = crash_score(p, _crash_flag(te), float(np.mean(_crash_flag(tr))))
    cs["p_kind"] = kind or ("model" if var.name == "hurdle" else "implied")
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
    s.add_argument("--stage", default="v1", choices=sorted(STAGES), help="track: v1 now; esc2 once A5 is frozen")
    s.add_argument("--held-out", required=True,
                   choices=sorted({u for st in STAGES for u in held_out_units(st)}))
    s.add_argument("--variant", action="append", default=None, help=f"repeatable; default all of {sorted(VARIANTS)}")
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
    a = ap.parse_args(argv)
    if a.cmd == "seal":
        from latmpc.manifest import git_state
        variants = a.variant or sorted(VARIANTS)
        unknown = [v for v in variants if v not in VARIANTS]
        if unknown:
            raise SystemExit(f"unknown variant(s) {unknown}; registered: {sorted(VARIANTS)}")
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
