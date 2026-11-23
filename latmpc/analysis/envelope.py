"""Envelope fit core (L-16a): tracking error as a function of (B, Lambda, m).

    python3 -m latmpc.analysis.envelope --manifest manifest.csv [--target rmse_pos] [--out dir]
        [--sensitivity-pos-err 2]

Reads the ``kind=episode`` rows of a manifest (DESIGN §3.6), fits the envelope by ordinary
least squares and runs the checks bet L1 needs (README §2) plus the L-09 critic's collinearity
checks:

* :func:`fit` / :func:`predict`: ``log(target) ~ b0 + b1 log B + b2 log Lambda + b3 m``
  (``features="interaction"`` adds ``log Lambda * m``);
* :func:`leave_one_device_out`: fit on all devices but one, predict the held-out one, and set the
  prediction error against that device's seed-to-seed spread (L1 "within seed noise");
* :func:`device_variance`: variance explained by (B, Lambda, m) vs by device identity, and the
  partial R^2 of device identity beyond the envelope (L1 kill criterion);
* :func:`vif` and :func:`leave_one_regressor_out`: Lambda and m are near-collinear (L-09 critic);
* :func:`crash_table`: crashes per config cell and per device, with a Wilson upper bound.

Crashes (:mod:`latmpc.crash`, the L-37 rule: non-finite state, position error > 5 m or tilt > 60 deg)
enter two surfaces (L-53, user decision 2026-11-17, discussion 2026-11-17-crash-rule-literature):

* **failure-aware (primary; the L1 surface and the LODO prediction target)**: every episode is kept;
  a crashed episode enters with its position error set to :data:`FAILURE_PENALTY_M` (= the 5 m crash
  threshold) and a finite RMSE is capped there too, so the metric is bounded and consistent with the
  threshold (arXiv 2607.18482 §6.1, which uses 2 m with its 2 m divergence rule). Load with
  ``target=FA_TARGET`` (:func:`failure_aware_rows`) and call :func:`analyse` with ``surface=
  "failure_aware"`` (the default for that target). Survivor-only RMSE improves when the hardest
  episodes crash out; this one worsens.
* **survivor (sensitivity description)**: the fit on the rows that did not crash (:func:`survivors`),
  the L-52 surface; with the Wilson-bounded crash rate (:func:`crash_table`) beside it.

:func:`crash_table` also reports a second crash rate at a 2 m position threshold
(:mod:`latmpc.analysis.crash_table`, from the per-tick logs; every L-37 crash is a 2 m crash). Rows
whose crash status cannot be read (no ``crashed=`` note, finite RMSEs, no per-tick log) are kept in
either fit and counted as ``unknown``. The CLI reports the failure-aware surface first as the primary,
then the survivor surface, then the crash table; its JSON keeps the survivor report at the top level
(as before L-53) and adds the failure-aware report under ``failure_aware`` with ``primary``.

Planner stack (L-10h): each row's planner is its ``planner=`` note (``python`` when absent: every row before
L-10h came from the Python planner). :func:`fit` refuses rows of more than one planner (:class:`MixedPlannerError`)
unless the planner is a factor: the ``planner_cpp`` indicator feature (1 for ``cpp`` rows), in a feature tuple or
the ``base+planner`` / ``interaction+planner`` sets (CLI ``--features``), or the ``--planner`` filter. Config
cells (:func:`_cell`) and the crash table split by planner too; Python rows' cells are unchanged. Single-planner
fits are unchanged.

Coordinates (DESIGN §3.5): B = mean S_used*U_used over ticks (column ``B``), Lambda = p95 latency /
0.01 s (column ``lambda``), m = miss rate (column ``miss_rate``).

Modelling choices marked ``[assume]`` are this module's, not the plan's; change them by argument,
not by editing results. Pure numpy (no scipy, no torch), so the paper generators can import it.
The CLI only reads the manifest; it never opens it for writing.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from latmpc import crash as _crash
from latmpc.analysis import crash_table as _ct

# [assume] Zero-latency rows (synthetic injector, Lambda = 0) are kept, so log Lambda is taken of
# max(Lambda, LAMBDA_FLOOR). 0.01 = p95 of 0.1 ms at 100 Hz, below any device we time. Fits
# report how many rows were floored.
LAMBDA_FLOOR = 0.01

# [assume] A "config cell" (the unit whose seeds give the seed spread) is every manifest field
# that describes the condition except seed, ref_id (gp<seed> by default) and config_hash (which
# includes the seed). Override with ``cell_keys``.
CELL_KEYS = ("device", "device_mode", "model", "policy", "clock", "contention", "S", "U")
# A ref_id that is not the default per-seed form gp<seed> names a trajectory, so it is part of
# the cell (named references are not pooled into one cell); gp<seed> ids are not.
DEFAULT_REF_RE = re.compile(r"^gp\d+$")
POOL_KEYS = ("model", "policy", "clock")

# L-53: the failure-aware target. A crashed episode's position error is set to the L-37 position
# threshold; every other episode's rmse_pos is capped at it (arXiv 2607.18482 §6.1).
FAILURE_PENALTY_M = _crash.POS_ERR_M
FA_TARGET = "rmse_fa"           # pseudo-column: failure_aware_value(rmse_pos, crashed)
FA_BASE = "rmse_pos"
SURFACES = ("failure_aware", "survivor")
PRIMARY_SURFACE = "failure_aware"

FEATURE_SETS = {
    "base": ("log_B", "log_lambda", "m"),
    "interaction": ("log_B", "log_lambda", "m", "log_lambda_x_m"),
    "base+planner": ("log_B", "log_lambda", "m", "planner_cpp"),                       # L-10h
    "interaction+planner": ("log_B", "log_lambda", "m", "log_lambda_x_m", "planner_cpp"),
}
PLANNER_FEATURE = "planner_cpp"     # L-10h: indicator, 1 for planner=cpp rows
DEFAULT_PLANNER = "python"          # a row without a planner= note (all rows before L-10h)
PLANNERS = ("python", "cpp")


class EnvelopeError(ValueError):
    """The requested fit is not identifiable (too few rows, rank-deficient design)."""


class MixedPlannerError(EnvelopeError):
    """L-10h: rows of more than one planner stack in a fit that does not carry the planner as a factor."""


def planner_of(r: Mapping) -> str:
    """A manifest row's planner stack: its ``planner=`` note, ``python`` when absent."""
    for seg in (r.get("notes") or "").split(";"):
        k, sep, v = seg.partition("=")
        if sep and k.strip() == "planner" and v.strip():
            return v.strip()
    return DEFAULT_PLANNER


@dataclass(frozen=True)
class EpisodeRow:
    run_id: str
    device: str
    seed: str
    cell: tuple
    B: float
    lam: float
    m: float
    y: float          # the target column (rmse_pos by default), > 0
    model: str = ""
    policy: str = ""
    clock: str = ""
    crashed: bool | None = None     # latmpc.crash.row_status; None = unknown
    planner: str = DEFAULT_PLANNER  # L-10h: the planner= note (python when absent)


@dataclass
class Fit:
    names: tuple            # "intercept" first, then the features
    coef: np.ndarray
    se: np.ndarray          # OLS standard errors (NaN if no residual degrees of freedom)
    r2: float
    resid_std: float        # residual std of log(target), ddof = n - p
    n: int
    rank: int
    target: str
    features: tuple
    run_ids: tuple
    notes: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {"names": list(self.names), "coef": _jl(self.coef), "se": _jl(self.se),
                "r2": _jf(self.r2), "resid_std": _jf(self.resid_std), "n": self.n,
                "rank": self.rank, "target": self.target, "features": list(self.features),
                "run_ids": list(self.run_ids), "notes": list(self.notes)}


# --------------------------------------------------------------------------- loading

def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def load_episode_rows(source, *, target: str = "rmse_pos", model: str | None = None,
                      policy: str | None = None, clock: str | None = None,
                      cell_keys: Sequence[str] = CELL_KEYS, trace_base=None, planner: str | None = None):
    """Manifest path or iterable of row dicts -> ``(rows, skipped)``.

    Keeps ``kind == "episode"`` rows (optionally only one ``model`` / ``policy`` / ``clock``) whose B, lambda,
    miss_rate and target parse as finite numbers, with B > 0, target > 0, lambda >= 0 and
    0 <= m <= 1. Every other row goes into ``skipped`` as ``{"run_id", "reason"}``; empty strings
    are missing values (DESIGN §3.6), never zero.

    Each row's ``crashed`` comes from :func:`latmpc.crash.row_status`; relative trace paths are
    resolved against ``trace_base`` (default: the manifest's directory when ``source`` is a path).
    Crashed rows are returned, not skipped: callers choose (:func:`survivors`).

    ``target=FA_TARGET`` (L-53) builds the failure-aware target from ``rmse_pos`` with
    :func:`failure_aware_value`: a crashed row is kept even when its ``rmse_pos`` is missing or
    non-finite (its y is :data:`FAILURE_PENALTY_M`); B, lambda and miss_rate must still parse.

    ``planner`` (L-10h) keeps one planner stack only (:func:`planner_of`: ``python`` when the note is absent).
    """
    if target == FA_TARGET:
        return _load_failure_aware(source, model=model, policy=policy, clock=clock,
                                   cell_keys=cell_keys, trace_base=trace_base, planner=planner)
    raw = _read(source)
    if trace_base is None and isinstance(source, (str, Path)):
        trace_base = Path(source).resolve().parent
    rows, skipped = [], []
    for r in raw:
        rid = r.get("run_id", "")
        kind = r.get("kind", "")
        if kind != "episode":
            skipped.append({"run_id": rid, "reason": f"kind={kind or '?'}"})
            continue
        if model is not None and r.get("model") != model:
            skipped.append({"run_id": rid, "reason": f"model={r.get('model', '')} filtered"})
            continue
        if policy is not None and r.get("policy") != policy:
            skipped.append({"run_id": rid, "reason": f"policy={r.get('policy', '')} filtered"})
            continue
        if clock is not None and r.get("clock") != clock:
            skipped.append({"run_id": rid, "reason": f"clock={r.get('clock', '')} filtered"})
            continue
        if planner is not None and planner_of(r) != planner:
            skipped.append({"run_id": rid, "reason": f"planner={planner_of(r)} filtered"})
            continue
        vals = {k: _f(r.get(k)) for k in ("B", "lambda", "miss_rate", target)}
        missing = [k for k, v in vals.items() if v is None]
        if missing:
            skipped.append({"run_id": rid, "reason": "missing " + ",".join(missing)})
            continue
        B, lam, m, y = vals["B"], vals["lambda"], vals["miss_rate"], vals[target]
        bad = [s for s, ok in (("B<=0", B > 0), (f"{target}<=0", y > 0), ("lambda<0", lam >= 0),
                               ("miss_rate outside [0,1]", 0 <= m <= 1)) if not ok]
        if bad:
            skipped.append({"run_id": rid, "reason": "; ".join(bad)})
            continue
        rows.append(EpisodeRow(run_id=rid, device=r.get("device", ""), seed=r.get("seed", ""),
                               cell=_cell(r, cell_keys), B=B, lam=lam, m=m, y=y,
                               model=r.get("model", ""), policy=r.get("policy", ""),
                               clock=r.get("clock", ""),
                               crashed=_crash.row_status(r, trace_base)[0], planner=planner_of(r)))
    return rows, skipped


def failure_aware_value(rmse_pos, crashed: bool | None, penalty: float = FAILURE_PENALTY_M):
    """The failure-aware position error of one episode (L-53): ``penalty`` if it crashed, else
    ``min(rmse_pos, penalty)``; None when it did not crash and ``rmse_pos`` is missing or non-finite.
    [assume] An unknown status (None) is treated as a survivor and capped too: an RMSE above the
    threshold means some tick crossed it, so the cap can only move such a row towards the penalty."""
    if crashed is True:
        return float(penalty)
    v = _f(rmse_pos)
    return None if v is None else min(v, float(penalty))


def _load_failure_aware(source, *, model, policy, clock, cell_keys, trace_base, planner=None):
    raw = _read(source)
    if trace_base is None and isinstance(source, (str, Path)):
        trace_base = Path(source).resolve().parent
    rows, skipped = [], []
    for r in raw:
        rid = r.get("run_id", "")
        kind = r.get("kind", "")
        if kind != "episode":
            skipped.append({"run_id": rid, "reason": f"kind={kind or '?'}"})
            continue
        filt = [(k, v) for k, v in (("model", model), ("policy", policy), ("clock", clock))
                if v is not None and r.get(k) != v]
        if filt:
            k = filt[0][0]
            skipped.append({"run_id": rid, "reason": f"{k}={r.get(k, '')} filtered"})
            continue
        if planner is not None and planner_of(r) != planner:
            skipped.append({"run_id": rid, "reason": f"planner={planner_of(r)} filtered"})
            continue
        crashed = _crash.row_status(r, trace_base)[0]
        vals = {k: _f(r.get(k)) for k in ("B", "lambda", "miss_rate")}
        vals[FA_TARGET] = failure_aware_value(r.get(FA_BASE), crashed)
        missing = [(FA_BASE if k == FA_TARGET else k) for k, v in vals.items() if v is None]
        if missing:
            skipped.append({"run_id": rid, "reason": "missing " + ",".join(missing)})
            continue
        B, lam, m, y = vals["B"], vals["lambda"], vals["miss_rate"], vals[FA_TARGET]
        bad = [s for s, ok in (("B<=0", B > 0), (f"{FA_BASE}<=0", y > 0), ("lambda<0", lam >= 0),
                               ("miss_rate outside [0,1]", 0 <= m <= 1)) if not ok]
        if bad:
            skipped.append({"run_id": rid, "reason": "; ".join(bad)})
            continue
        rows.append(EpisodeRow(run_id=rid, device=r.get("device", ""), seed=r.get("seed", ""),
                               cell=_cell(r, cell_keys), B=B, lam=lam, m=m, y=y,
                               model=r.get("model", ""), policy=r.get("policy", ""),
                               clock=r.get("clock", ""), crashed=crashed, planner=planner_of(r)))
    return rows, skipped


def failure_aware_rows(source, **kw):
    """``load_episode_rows(source, target=FA_TARGET, **kw)``: the rows of the primary (L-53) surface."""
    return load_episode_rows(source, target=FA_TARGET, **kw)


def _read(source) -> list[dict]:
    if isinstance(source, (str, Path)):
        with open(source, newline="", encoding="utf-8") as fh:
            return [dict(r) for r in csv.DictReader(fh)]
    return [dict(r) for r in source]


def survivors(rows: Sequence[EpisodeRow]) -> list[EpisodeRow]:
    """The rows the RMSE surface is fitted on: every row not known to have crashed."""
    return [r for r in rows if r.crashed is not True]


def _cell(r: Mapping, cell_keys: Sequence[str]) -> tuple:
    """The config cell: the ``cell_keys`` values and the named ref; a non-Python planner (L-10h) adds one more
    element, ``planner=<name>``, so Python rows' cells are as before and the stacks never share a cell."""
    ref = r.get("ref_id", "") or ""
    pl = planner_of(r)
    return (tuple(r.get(k, "") for k in cell_keys) + (("" if DEFAULT_REF_RE.match(ref) else ref),)
            + (() if pl == DEFAULT_PLANNER else (f"planner={pl}",)))


def _cell_dict(names: Sequence[str], k: tuple) -> dict:
    """A cell tuple as a dict (``planner`` only when the cell has the L-10h planner element)."""
    d = dict(zip(names, k))
    if len(k) > len(names):
        d["planner"] = str(k[len(names)]).removeprefix("planner=")
    return d


# --------------------------------------------------------------------------- design + OLS

def _features(features) -> tuple:
    if isinstance(features, str):
        if features not in FEATURE_SETS:
            raise ValueError(f"unknown feature set {features!r}; one of {sorted(FEATURE_SETS)}")
        return FEATURE_SETS[features]
    feats = tuple(features)
    known = {f for fs in FEATURE_SETS.values() for f in fs}
    unknown = [f for f in feats if f not in known]
    if unknown:
        raise ValueError(f"unknown features {unknown}; known: {sorted(known)}")
    return feats


def _column(rows: Sequence[EpisodeRow], name: str) -> np.ndarray:
    if name == "log_B":
        return np.log([r.B for r in rows])
    if name == "log_lambda":
        return np.log([max(r.lam, LAMBDA_FLOOR) for r in rows])
    if name == "m":
        return np.array([r.m for r in rows], dtype=float)
    if name == "log_lambda_x_m":
        return _column(rows, "log_lambda") * _column(rows, "m")
    if name == PLANNER_FEATURE:
        return np.array([1.0 if r.planner == "cpp" else 0.0 for r in rows])
    raise ValueError(name)


def check_planners(rows: Sequence[EpisodeRow], features="base") -> None:
    """L-10h: raise :class:`MixedPlannerError` when ``rows`` hold more than one planner stack and the features do
    not carry the planner (``planner_cpp``), or hold a planner the indicator cannot code."""
    present = sorted({r.planner for r in rows})
    if len(present) < 2:
        return
    feats = _features(features)
    if PLANNER_FEATURE not in feats:
        raise MixedPlannerError(
            f"rows of more than one planner ({', '.join(present)}): the Python and C++ stacks are compared, "
            f"not mixed. Add the {PLANNER_FEATURE!r} feature (features 'base+planner' / 'interaction+planner') "
            "or keep one planner (planner= filter, CLI --planner)")
    unknown = [p for p in present if p not in PLANNERS]
    if unknown:
        raise MixedPlannerError(f"planner(s) {unknown} are not coded by {PLANNER_FEATURE!r} (python/cpp only)")


def design_matrix(rows: Sequence[EpisodeRow], features="base"):
    """Rows -> ``(X, y, names)``: X has an intercept column first; y = log(target)."""
    feats = _features(features)
    n = len(rows)
    cols = [np.ones(n)] + [_column(rows, f) for f in feats]
    X = np.column_stack(cols) if n else np.zeros((0, 1 + len(feats)))
    y = np.log([r.y for r in rows]) if n else np.zeros(0)
    return X, y, ("intercept",) + feats


def _ols(X: np.ndarray, y: np.ndarray):
    """-> (coef, se, r2, resid_std, rank, sse). Raises EnvelopeError when not identifiable."""
    n, p = X.shape
    if n <= p:
        raise EnvelopeError(f"{n} rows for {p} parameters: need n > p")
    coef, _, rank, _ = np.linalg.lstsq(X, y, rcond=None)
    if rank < p:
        raise EnvelopeError(f"rank-deficient design: rank {rank} < {p} parameters "
                            "(a constant or duplicated regressor?)")
    resid = y - X @ coef
    sse = float(resid @ resid)
    sst = float(((y - y.mean()) ** 2).sum())
    r2 = 1.0 - sse / sst if sst > 0 else float("nan")
    dof = n - p
    s2 = sse / dof
    se = np.sqrt(np.clip(np.diag(np.linalg.pinv(X.T @ X)) * s2, 0, None))
    return coef, se, r2, math.sqrt(s2), int(rank), sse


def fit(rows: Sequence[EpisodeRow], features="base", target: str = "rmse_pos") -> Fit:
    """OLS fit of log(target) on the envelope features.

    [assume] log-linear form: error is multiplicative in B and Lambda, the miss rate enters
    linearly. This is a first-order surface for L1, not a mechanistic model.
    L-10h: rows of both planner stacks need the ``planner_cpp`` feature, else :class:`MixedPlannerError`.
    """
    check_planners(rows, features)
    X, y, names = design_matrix(rows, features)
    coef, se, r2, s, rank, _ = _ols(X, y)
    notes = []
    nf = sum(r.lam < LAMBDA_FLOOR for r in rows)
    if nf and any("lambda" in nm for nm in names):
        notes.append(f"{nf} rows with lambda < {LAMBDA_FLOOR} floored for log")
    return Fit(names=names, coef=coef, se=se, r2=r2, resid_std=s, n=len(rows), rank=rank,
               target=target, features=names[1:], run_ids=tuple(r.run_id for r in rows),
               notes=notes)


def predict(f: Fit, rows: Sequence[EpisodeRow]) -> np.ndarray:
    """Predicted log(target) for ``rows``."""
    X, _, names = design_matrix(rows, f.features)
    assert names == f.names
    return X @ f.coef


# --------------------------------------------------------------------------- collinearity

def vif(rows: Sequence[EpisodeRow], features="base") -> dict:
    """Variance inflation factor per feature: 1 / (1 - R^2 of it on the other features).

    ``inf`` when a feature is an exact linear function of the others, NaN for a constant feature.
    """
    X, _, names = design_matrix(rows, features)
    out = {}
    for j in range(1, X.shape[1]):
        xj = X[:, j]
        if len(xj) == 0 or np.ptp(xj) == 0:
            out[names[j]] = float("nan")
            continue
        others = np.delete(X, j, axis=1)
        c, *_ = np.linalg.lstsq(others, xj, rcond=None)
        r = xj - others @ c
        sst = float(((xj - xj.mean()) ** 2).sum())
        r2 = 1.0 - float(r @ r) / sst
        out[names[j]] = float("inf") if r2 >= 1.0 - 1e-12 else 1.0 / (1.0 - r2)
    return out


def leave_one_regressor_out(rows: Sequence[EpisodeRow], features="base") -> dict:
    """Per feature: R^2 of the fit without it and the drop ``delta_r2 = r2_full - r2_without``.

    With collinear Lambda and m each one's delta_r2 is small even when together they matter.
    """
    feats = _features(features)
    full = fit(rows, feats).r2
    out = {}
    for f_ in feats:
        rest = tuple(x for x in feats if x != f_)
        try:
            r2 = fit(rows, rest).r2   # rest == (): intercept only, R^2 = 0
        except EnvelopeError as e:
            out[f_] = {"r2_without": float("nan"), "delta_r2": float("nan"), "note": str(e)}
            continue
        out[f_] = {"r2_without": r2, "delta_r2": full - r2}
    return out


# --------------------------------------------------------------------------- device checks

def seed_spread(rows: Sequence[EpisodeRow]) -> tuple[float, int]:
    """Pooled within-cell std of log(target) across seeds -> ``(std, n_cells_used)``.

    Cells with fewer than two rows carry no seed information and are left out; NaN if none.
    See :func:`_mean_seeds_per_cell` for the mean number of seeds per such cell.
    """
    groups: dict[tuple, list[float]] = {}
    for r in rows:
        groups.setdefault(r.cell, []).append(math.log(r.y))
    ss, dof, used = 0.0, 0, 0
    for v in groups.values():
        if len(v) >= 2:
            a = np.asarray(v)
            ss += float(((a - a.mean()) ** 2).sum())
            dof += len(a) - 1
            used += 1
    return (math.sqrt(ss / dof) if dof else float("nan")), used


def _mean_seeds_per_cell(rows: Sequence[EpisodeRow]) -> float:
    sizes: dict[tuple, int] = {}
    for r in rows:
        sizes[r.cell] = sizes.get(r.cell, 0) + 1
    used = [v for v in sizes.values() if v >= 2]
    return float(np.mean(used)) if used else float("nan")


def leave_one_device_out(rows: Sequence[EpisodeRow], features="base") -> dict:
    """Per held-out device: fit on the others, predict it.

    Returns ``{device: {n, rmse_log_err, bias_log, seed_spread, n_cells, ratio, note}}`` where
    ``rmse_log_err`` is the RMS of (observed - predicted) log(target), ``bias_log`` its mean,
    ``seed_spread`` the device's pooled within-cell seed std (:func:`seed_spread`) and
    ``ratio = rmse_log_err / seed_spread`` (L1: "within seed noise" means a ratio near 1 or
    below; this module reports, it does not set the pass threshold). ``bias_se = seed_spread /
    sqrt(mean seeds per cell)`` and ``bias_z = bias_log / bias_se`` [assume: a rough scale for the
    bias, treating one cell's seed mean as the unit; not a calibrated test].
    """
    devices = sorted({r.device for r in rows})
    out = {}
    for d in devices:
        test = [r for r in rows if r.device == d]
        train = [r for r in rows if r.device != d]
        spread, cells = seed_spread(test)
        res = {"n": len(test), "n_train": len(train), "rmse_log_err": float("nan"),
               "bias_log": float("nan"), "seed_spread": spread, "n_cells": cells,
               "ratio": float("nan"), "bias_se": float("nan"), "bias_z": float("nan"),
               "note": ""}
        k = _mean_seeds_per_cell(test)
        if spread == spread and k == k:
            res["bias_se"] = spread / math.sqrt(k)
        notes = []
        if len(devices) < 2:
            notes.append("only one device: nothing to train on")
        else:
            try:
                f = fit(train, features)
                err = np.log([r.y for r in test]) - predict(f, test)
                res["rmse_log_err"] = float(np.sqrt(np.mean(err ** 2)))
                res["bias_log"] = float(err.mean())
                if spread > 0:
                    res["ratio"] = res["rmse_log_err"] / spread
                if res["bias_se"] > 0:
                    res["bias_z"] = res["bias_log"] / res["bias_se"]
            except EnvelopeError as e:
                notes.append(f"training fit failed: {e}")
        if len(test) < 2:
            notes.append("fewer than 2 rows on this device")
        if cells == 0:
            notes.append("no cell with >= 2 seeds: seed spread undefined")
        res["note"] = "; ".join(notes)
        out[d] = res
    return out


def _device_onehot(rows: Sequence[EpisodeRow]) -> np.ndarray:
    devices = sorted({r.device for r in rows})
    return np.array([[1.0 if r.device == d else 0.0 for d in devices[1:]] for r in rows]
                    ).reshape(len(rows), max(len(devices) - 1, 0))


def device_variance(rows: Sequence[EpisodeRow], features="base") -> dict:
    """Variance of log(target) explained by the envelope vs by device identity.

    ``r2_envelope`` (features only), ``r2_device_only`` (device one-hot), ``r2_envelope_plus_device``
    and ``partial_r2_device = (SSE_env - SSE_full) / SSE_env``: the share of the envelope's
    residual variance that device identity explains (L1 kill criterion). ``f_device`` is the
    nested-model F statistic with ``df = (k, n - p_full)``; no p-value (no scipy) [assume: a
    permutation test can be added in L-16b if a p-value is needed].
    """
    X, y, _ = design_matrix(rows, features)
    D = _device_onehot(rows)
    out = {"n": len(rows), "n_devices": D.shape[1] + 1 if len(rows) else 0, "note": ""}
    _, _, r2_env, _, _, sse_env = _ols(X, y)
    out["r2_envelope"] = r2_env
    if D.shape[1] == 0:
        out.update(r2_device_only=0.0, r2_envelope_plus_device=r2_env, partial_r2_device=0.0,
                   f_device=float("nan"), df=[0, len(rows) - X.shape[1]],
                   note="one device: device identity explains nothing by construction")
        return out
    _, _, r2_dev, _, _, _ = _ols(np.column_stack([np.ones(len(rows)), D]), y)
    try:
        XF = np.column_stack([X, D])
        _, _, r2_full, _, _, sse_full = _ols(XF, y)
    except EnvelopeError as e:
        out.update(r2_device_only=r2_dev, r2_envelope_plus_device=float("nan"),
                   partial_r2_device=float("nan"), f_device=float("nan"), df=[D.shape[1], 0],
                   note=f"envelope + device not identifiable: {e}")
        return out
    k, dof = D.shape[1], len(rows) - XF.shape[1]
    out.update(r2_device_only=r2_dev, r2_envelope_plus_device=r2_full,
               partial_r2_device=(sse_env - sse_full) / sse_env if sse_env > 0 else float("nan"),
               f_device=((sse_env - sse_full) / k) / (sse_full / dof) if sse_full > 0 else float("inf"),
               df=[k, dof])
    return out


# --------------------------------------------------------------------------- crashes

WILSON_Z = 1.96     # 95 % two-sided


def wilson_upper(k: int, n: int, z: float = WILSON_Z) -> float:
    """Upper end of the Wilson score interval for k crashes in n episodes (NaN for n = 0).
    0 of 3 gives 0.56 and 0 of 10 gives 0.28: a cell needs many seeds to bound its crash rate."""
    if n <= 0:
        return float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = p + z * z / (2 * n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return min(1.0, (centre + half) / den)


def _tally(sts) -> dict:
    n = len(sts)
    k = sum(1 for c in sts if c is True)
    unk = sum(1 for c in sts if c is None)
    known = n - unk
    # rate_lo / rate_hi (L-53): unknowns counted as survivors / as crashes, over all n rows
    return {"n": n, "n_crashed": k, "n_unknown": unk,
            "rate": k / known if known else float("nan"), "wilson_hi": wilson_upper(k, known),
            "rate_lo": k / n if n else float("nan"), "rate_hi": (k + unk) / n if n else float("nan")}


def _tally_bounds(sts) -> dict:
    """Tally for the 2 m sensitivity column (L-53 critic). Its unknowns are not missing at random:
    a row without a per-tick log is known only when it crashed (rmse_pos > 2 m), so a rate over known
    rows is biased upward. Rates are bounds over all n rows: ``rate_lo = k/n`` (unknowns survived),
    ``rate_hi = (k+u)/n`` (unknowns crashed); ``rate`` and the Wilson bound over known rows only when
    u = 0, else ``rate`` is NaN and ``wilson_hi`` is the Wilson upper bound of k+u of n."""
    t = _tally(sts)
    n, k, u = t["n"], t["n_crashed"], t["n_unknown"]
    if u:
        t["rate"] = float("nan")
        t["wilson_hi"] = wilson_upper(k + u, n)
    t["rate_basis"] = "known" if not u else "bounds over all rows"
    return t


def crash_table(source, *, model: str | None = None, policy: str | None = None,
                clock: str | None = None, cell_keys: Sequence[str] = CELL_KEYS, trace_base=None,
                sensitivity_pos_err_m: float | None = _ct.SENSITIVITY_POS_ERR_M, planner: str | None = None) -> dict:
    """Crashes over the ``kind == "episode"`` rows (same filters as :func:`load_episode_rows`, but
    rows with a missing or non-finite target are counted too: a non-finite state is a crash).

    ``{rule, n, n_crashed, n_unknown, rate, wilson_hi, by_source, by_device, cells}``; ``cells``
    lists every config cell (``cell`` = the :data:`CELL_KEYS` values plus ``ref``) with its tally.
    Rates are over rows whose status is known. ``by_source`` says how each row was judged
    (:func:`latmpc.crash.row_status`); ``log_no_tilt`` rows were checked for position only.

    L-53: unless ``sensitivity_pos_err_m`` is None, ``sensitivity`` holds the same tallies (``pos_err_m``,
    ``rule``, n, n_crashed, n_unknown, rate, wilson_hi, by_source, by_device) under the rule with that
    position threshold (:func:`latmpc.analysis.crash_table.row_status_at`; 2 m by default), and each
    entry of ``by_device`` and ``cells`` gets a ``sensitivity`` tally. A row without a per-tick log
    that survived L-37 is unknown at 2 m unless its rmse_pos exceeds 2 m; the sensitivity tallies
    therefore report bounds over all rows (:func:`_tally_bounds`), not a rate over known rows.
    """
    raw = _read(source)
    if trace_base is None and isinstance(source, (str, Path)):
        trace_base = Path(source).resolve().parent
    names = tuple(cell_keys) + ("ref",)
    sens = sensitivity_pos_err_m is not None
    sts, by_src, by_dev, by_cell = [], {}, {}, {}
    s_sts, s_src, s_dev, s_cell = [], {}, {}, {}
    for r in raw:
        if r.get("kind") != "episode":
            continue
        if any(v is not None and r.get(k) != v for k, v in (("model", model), ("policy", policy),
                                                              ("clock", clock))):
            continue
        if planner is not None and planner_of(r) != planner:
            continue
        c, _, src = _crash.row_status(r, trace_base)
        sts.append(c)
        by_src[src] = by_src.get(src, 0) + 1
        by_dev.setdefault(r.get("device", ""), []).append(c)
        by_cell.setdefault(_cell(r, cell_keys), []).append(c)
        if sens:
            c2, _, src2 = _ct.row_status_at(r, trace_base, sensitivity_pos_err_m)
            s_sts.append(c2)
            s_src[src2] = s_src.get(src2, 0) + 1
            s_dev.setdefault(r.get("device", ""), []).append(c2)
            s_cell.setdefault(_cell(r, cell_keys), []).append(c2)

    def _with_sens(t: dict, sv) -> dict:
        return {**t, "sensitivity": _tally_bounds(sv)} if sens else t

    out = {"rule": (f"{_crash.RULE}: non-finite state, position error > {_crash.POS_ERR_M:g} m or tilt > "
                    f"{_crash.TILT_DEG:g} deg at a logged tick (latmpc.crash)"),
           **_tally(sts), "by_source": by_src,
           "by_device": {d: _with_sens(_tally(v), s_dev.get(d, [])) for d, v in sorted(by_dev.items())},
           "cells": [{"cell": _cell_dict(names, k), **_with_sens(_tally(v), s_cell.get(k, []))}
                     for k, v in sorted(by_cell.items(), key=lambda kv: tuple(map(str, kv[0])))]}
    if sens:
        out["sensitivity"] = {
            "pos_err_m": float(sensitivity_pos_err_m),
            "rule": (f"{_crash.RULE} with position error > {sensitivity_pos_err_m:g} m (sensitivity, "
                     "arXiv 2607.18482; latmpc.analysis.crash_table)"),
            **_tally_bounds(s_sts), "by_source": s_src,
            "by_device": {d: _tally_bounds(v) for d, v in sorted(s_dev.items())}}
    return out


# --------------------------------------------------------------------------- report

def _jf(v):
    if v is None:
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def _jl(a):
    return [_jf(v) for v in np.asarray(a, dtype=float).ravel()]


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if isinstance(o, (float, np.floating)):
        return _jf(o)
    if isinstance(o, np.integer):
        return int(o)
    return o


def _surface(surface, target) -> str:
    if surface is None:
        return "failure_aware" if target == FA_TARGET else "survivor"
    if surface not in SURFACES:
        raise ValueError(f"unknown surface {surface!r}; one of {SURFACES}")
    if surface == "failure_aware" and target != FA_TARGET:
        raise ValueError(f"the failure_aware surface needs rows loaded with target={FA_TARGET!r} "
                         f"(failure_aware_rows), got target={target!r}")
    return surface


def surface_rows(rows: Sequence[EpisodeRow], surface: str = PRIMARY_SURFACE) -> list[EpisodeRow]:
    """The rows a surface is fitted on: all of them (``failure_aware``; load with ``target=FA_TARGET``)
    or :func:`survivors` (``survivor``)."""
    if surface not in SURFACES:
        raise ValueError(f"unknown surface {surface!r}; one of {SURFACES}")
    return list(rows) if surface == "failure_aware" else survivors(rows)


def cell_means(rows: Sequence[EpisodeRow], surface: str = PRIMARY_SURFACE) -> dict:
    """Per config cell: ``{n, n_crashed, mean, geo_mean}`` of y over :func:`surface_rows`. With rows
    from :func:`failure_aware_rows`, ``failure_aware`` gives the cell's failure-aware RMSE and
    ``survivor`` its survivor-only RMSE (capped at the penalty, which a survivor never reaches with a
    per-tick check)."""
    groups: dict[tuple, list] = {}
    for r in surface_rows(rows, surface):
        groups.setdefault(r.cell, []).append(r)
    out = {}
    for k, rs in groups.items():
        y = np.array([r.y for r in rs], dtype=float)
        out[k] = {"n": len(rs), "n_crashed": sum(1 for r in rs if r.crashed is True),
                  "mean": float(y.mean()), "geo_mean": float(np.exp(np.log(y).mean()))}
    return out


def analyse(rows: Sequence[EpisodeRow], skipped: Sequence[Mapping] = (), features="base",
            target: str = "rmse_pos", crash: Mapping | None = None, surface: str | None = None) -> dict:
    """All L-16a checks in one dict (non-finite numbers as None, with notes); ``crash`` (a
    :func:`crash_table`) is reported beside them.

    ``surface`` (L-53): ``"survivor"`` fits :func:`survivors` only (the default for a plain target,
    unchanged since L-52); ``"failure_aware"`` fits every row and needs rows from
    :func:`failure_aware_rows` (``target=FA_TARGET``, for which it is the default)."""
    surface = _surface(surface, target)
    surv = surface_rows(rows, surface)
    n_unknown = sum(1 for r in surv if r.crashed is None)
    n_crashed = sum(1 for r in rows if r.crashed is True)
    rep: dict = {"target": target, "surface": surface, "features": list(_features(features)),
                 "n_rows": len(surv), "n_crashed_excluded": len(rows) - len(surv),
                 "n_crash_unknown": n_unknown, "skipped": list(skipped), "notes": []}
    if surface == "failure_aware":
        rep["n_crashed_included"] = n_crashed
        rep["failure_penalty_m"] = FAILURE_PENALTY_M
        if n_crashed:
            rep["notes"].append(f"{n_crashed} crashed row(s) kept with position error "
                                f"{FAILURE_PENALTY_M:g} m (failure-aware)")
    if rows and len(surv) < len(rows):
        rep["notes"].append(f"{len(rows) - len(surv)} crashed row(s) left out of the fit (crash table below)")
    if n_unknown:
        rep["notes"].append(f"{n_unknown} row(s) without a crash status (no crashed= note, finite RMSE, "
                            "no per-tick log) kept in the fit")
    rows = surv
    present = {k: sorted({getattr(r, k) for r in rows}) for k in POOL_KEYS}
    rep["present"] = present
    pooled = [f"{k} ({', '.join(v)})" for k, v in present.items() if len(v) > 1]
    if pooled:
        rep["notes"].append("WARNING pooled across " + "; ".join(pooled)
                            + ": filter with --model/--policy/--clock for one surface")
    try:
        rep["fit"] = fit(rows, features, target).as_dict()
    except EnvelopeError as e:
        rep["notes"].append(f"envelope fit failed: {e}")
        rep["fit"] = None
    if rep["fit"]:
        for key, fn in (("vif", vif), ("leave_one_regressor_out", leave_one_regressor_out),
                        ("device_variance", device_variance)):
            try:
                rep[key] = fn(rows, features)
            except (EnvelopeError, ValueError, np.linalg.LinAlgError) as e:
                rep["notes"].append(f"{key} failed: {e}")
    rep["leave_one_device_out"] = leave_one_device_out(rows, features) if rows else {}
    if crash is not None:
        rep["crash"] = dict(crash)
    return _jsonable(rep)


def _n(v, nd=3):
    return "n/a" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


_SURFACE_TITLE = {"failure_aware": "failure-aware RMSE", "survivor": "survivor-only RMSE"}


def to_markdown(rep: dict) -> str:
    """Markdown report. A CLI report (``failure_aware`` key, L-53) prints the failure-aware surface
    first as the primary, then the survivor surface as a sensitivity description, then the crashes."""
    L: list[str] = []
    fa = rep.get("failure_aware")
    if fa:
        L += _surface_md(fa, "primary") + [""] + _surface_md(rep, "sensitivity")
    else:
        L += _surface_md(rep, "primary" if rep.get("surface", "survivor") == PRIMARY_SURFACE else "")
    L += _crash_md(rep.get("crash"))
    return "\n".join(L) + "\n"


def _surface_md(rep: dict, role: str = "") -> list[str]:
    surface = rep.get("surface", "survivor")
    tag = _SURFACE_TITLE.get(surface, surface) + (f", {role}" if role else "")
    if surface == "failure_aware":
        used = (f"Rows used: {rep['n_rows']} (every episode; crashed, kept at "
                f"{_n(rep.get('failure_penalty_m'), 1)} m: {rep.get('n_crashed_included', 0)}); "
                f"skipped: {len(rep['skipped'])}.")
    else:
        used = (f"Rows used: {rep['n_rows']} (episodes that did not crash); crashed, left out: "
                f"{rep.get('n_crashed_excluded', 0)}; skipped: {len(rep['skipped'])}.")
    L = [f"# Envelope fit ({tag}): log({rep['target']}) ~ {' + '.join(rep['features'])}", "", used]
    L += [f"- note: {n}" for n in rep["notes"]]
    f = rep.get("fit")
    if f:
        L += ["", f"R^2 = {_n(f['r2'])}, residual std (log) = {_n(f['resid_std'])}, n = {f['n']}", "",
              "| term | coef | se | VIF | delta R^2 (leave out) |", "|---|---|---|---|---|"]
        for nm, c, s in zip(f["names"], f["coef"], f["se"]):
            lo = rep.get("leave_one_regressor_out", {}).get(nm, {})
            vf = rep.get("vif", {})
            L.append(f"| {nm} | {_n(c)} | {_n(s)} | {_n(vf.get(nm), 2) if nm in vf else ''}"
                     f" | {_n(lo.get('delta_r2'), 4) if lo else ''} |")
        L += [f"- note: {n}" for n in f["notes"]]
    dv = rep.get("device_variance")
    if f and dv:
        L += ["", "| R^2 envelope | R^2 device only | R^2 envelope + device | partial R^2 device | F (df) |",
              "|---|---|---|---|---|",
              f"| {_n(dv['r2_envelope'])} | {_n(dv['r2_device_only'])} | {_n(dv['r2_envelope_plus_device'])}"
              f" | {_n(dv['partial_r2_device'])} | {_n(dv['f_device'], 2)} ({dv['df'][0]}, {dv['df'][1]}) |"]
        if dv.get("note"):
            L.append(f"- note: {dv['note']}")
    lodo = rep.get("leave_one_device_out") or {}
    if lodo:
        L += ["", "Leave-one-device-out (log error vs seed spread):", "",
              "| held-out device | n | n train | RMS log err | bias | bias z | seed spread | ratio | note |",
              "|---|---|---|---|---|---|---|---|---|"]
        for d, r in lodo.items():
            L.append(f"| {d} | {r['n']} | {r['n_train']} | {_n(r['rmse_log_err'])} | {_n(r['bias_log'])} | "
                     f"{_n(r['bias_z'], 2)} | "
                     f"{_n(r['seed_spread'])} | {_n(r['ratio'], 2)} | {r['note']} |")
    return L


def _rate(t: Mapping) -> str:
    """The rate over known rows, or ``[lo, hi]`` (unknowns as survivors / as crashes) when some are unknown."""
    if not t.get("n_unknown"):
        return _n(t.get("rate"))
    return f"[{_n(t.get('rate_lo'))}, {_n(t.get('rate_hi'))}]"


def _crash_md(cr) -> list[str]:
    L: list[str] = []
    if not cr:
        return L
    sv = cr.get("sensitivity")
    L += ["", f"Crashes ({cr['rule']}): {cr['n_crashed']} of {cr['n']} episodes"
          f" (status unknown: {cr['n_unknown']}; read from: "
          + ", ".join(f"{k} {v}" for k, v in sorted(cr["by_source"].items())) + ")."]
    if sv:
        L += [f"Sensitivity ({sv['rule']}): {sv['n_crashed']} of {sv['n']} episodes"
              f" (status unknown: {sv['n_unknown']}; read from: "
              + ", ".join(f"{k} {v}" for k, v in sorted(sv["by_source"].items())) + ")."]
    m = f"{sv['pos_err_m']:g} m" if sv else ""
    head = "| device | n | crashed | unknown | rate | 95 % upper |"
    if sv:
        head += f" crashed {m} | unknown {m} | rate {m} | 95 % upper {m} |"
    L += ["", head, "|" + "---|" * head.count(" |")]
    for d, t in cr["by_device"].items():
        line = (f"| {d} | {t['n']} | {t['n_crashed']} | {t['n_unknown']} | {_n(t['rate'])} | "
                f"{_n(t['wilson_hi'])} |")
        st = t.get("sensitivity")
        if sv and st:
            line += f" {st['n_crashed']} | {st['n_unknown']} | {_rate(st)} | {_n(st['wilson_hi'])} |"
        L.append(line)
    hit = [c for c in cr["cells"] if c["n_crashed"] or (c.get("sensitivity") or {}).get("n_crashed")]
    L += ["", f"Cells with a crash: {sum(1 for c in cr['cells'] if c['n_crashed'])} of {len(cr['cells'])}"
          + (f" ({len(hit)} at {m})." if sv else ".")]
    if hit:
        keys = [k for k in hit[0]["cell"] if any(c["cell"][k] for c in hit)]
        extra = f" crashed {m} | 95 % upper {m} |" if sv else ""
        L += ["", "| " + " | ".join(keys) + " | n | crashed | 95 % upper |" + extra,
              "|" + "---|" * (len(keys) + 3 + (2 if sv else 0))]
        for c in hit:
            line = ("| " + " | ".join(str(c["cell"][k]) for k in keys)
                    + f" | {c['n']} | {c['n_crashed']} | {_n(c['wilson_hi'])} |")
            st = c.get("sensitivity")
            if sv and st:
                line += f" {st['n_crashed']} | {_n(st['wilson_hi'])} |"
            L.append(line)
    return L


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--target", default="rmse_pos")
    ap.add_argument("--features", default="base", choices=sorted(FEATURE_SETS))
    ap.add_argument("--model", default=None)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--clock", default=None)
    ap.add_argument("--planner", default=None, choices=PLANNERS,
                    help="L-10h: one planner stack only (planner= note; python when absent). Rows of both stacks "
                         "need --features base+planner or interaction+planner, else the fit is refused")
    ap.add_argument("--out", default=None, help="directory for envelope.json and envelope.md")
    ap.add_argument("--sensitivity-pos-err", type=float, default=_ct.SENSITIVITY_POS_ERR_M,
                    help="position threshold (m) of the second crash-rate column (default 2)")
    a = ap.parse_args(argv)
    filt = dict(model=a.model, policy=a.policy, clock=a.clock, planner=a.planner)
    rows, skipped = load_episode_rows(a.manifest, target=a.target, **filt)
    crash = crash_table(a.manifest, sensitivity_pos_err_m=a.sensitivity_pos_err, **filt)
    rep = analyse(rows, skipped, a.features, a.target, crash=crash)
    primary = rep
    if a.target == FA_BASE:
        # L-53: the failure-aware surface is the primary; the survivor report stays at the top level
        # of the JSON (its layout before L-53) as the sensitivity description.
        fa_rows, fa_skipped = failure_aware_rows(a.manifest, **filt)
        primary = rep["failure_aware"] = analyse(fa_rows, fa_skipped, a.features, FA_TARGET)
    rep["primary"] = primary["surface"]
    rep["manifest"] = str(a.manifest)
    md = to_markdown(rep)
    print(md)
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        man = Path(a.manifest).resolve()
        paths = {"json": out / "envelope.json", "md": out / "envelope.md"}
        if any(p.resolve() == man for p in paths.values()):
            raise SystemExit("refusing to overwrite the manifest")
        paths["json"].write_text(json.dumps(rep, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        paths["md"].write_text(md, encoding="utf-8")
        print("wrote " + ", ".join(str(p) for p in paths.values()))
    return 0 if primary.get("fit") else 1


if __name__ == "__main__":
    raise SystemExit(main())
