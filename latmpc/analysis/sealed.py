"""Sealed held-out prediction (PREREG amendment A3): predict a compute unit before it flies.

    python3 -m latmpc.analysis.sealed seal  --held-out pi5 --out results/prereg/a3_pi5_sealed.json
    python3 -m latmpc.analysis.sealed trace --sealed results/prereg/a3_pi5_sealed.json TRACE.csv [...]
    python3 -m latmpc.analysis.sealed score --sealed results/prereg/a3_pi5_sealed.json --out results/prereg

L1's leave-one-out test (PREREG §6) runs after every unit has flown. A3 adds a prospective version for the one
unit with no confirmatory row yet: the envelope is fitted on the other units' confirmatory LIVE rows of the
primary model and **sealed** (training run IDs, coefficients, hashes) in a committed file *before* the held-out
unit's first confirmatory row exists. Scoring refits on exactly the sealed run IDs, checks that the refit
reproduces the sealed coefficients, and applies the §6 rule (:func:`latmpc.analysis.prereg.heldout_paired`) to
the held-out unit's rows. Nothing is refitted on, or tuned to, the held-out rows.

:func:`predict_from_trace` is the deployment claim of README §1 ("a new computer needs a timing trace, not a
flight test"): (B, Lambda, m) from a planner timing trace alone (``what=plan``, fixed S and U), then the sealed
envelope's predicted failure-aware RMSE. It is a description beside the primary score, which uses each flown
row's own measured (B, Lambda, m).

Pure numpy at import time. The CLI writes only its ``--out`` files.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import json
import math
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from latmpc.analysis import envelope as env
from latmpc.analysis import prereg as P

DEADLINE_S = 0.01          # PREREG §2: m is measured against the 10 ms tick deadline
Z95 = 1.96


def _ids_sha(ids: Sequence[str]) -> str:
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def _prereg_rows_of(raw: Sequence[Mapping], device: str) -> list[str]:
    """Run IDs of every ``kind=episode`` row of ``device`` tagged ``prereg=v1`` (any grid, model, clock, arm or
    tree state): any of them means the unit has flown under the pre-registration."""
    return [r.get("run_id", "") for r in raw if r.get("kind") == "episode" and r.get("device") == device
            and "prereg=v1" in (r.get("notes") or "")]


def _range(ers) -> dict:
    """Training min-max of log B, log Lambda and m (the extrapolation test of A3)."""
    return {"log_B": [float(min(math.log(r.B) for r in ers)), float(max(math.log(r.B) for r in ers))],
            "log_lambda": [float(min(math.log(r.lam) for r in ers)), float(max(math.log(r.lam) for r in ers))],
            "m": [float(min(r.m for r in ers)), float(max(r.m for r in ers))]}


def _outside(r, rng: Mapping) -> bool:
    v = {"log_B": math.log(r.B), "log_lambda": math.log(r.lam), "m": r.m}
    return any(not (rng[k][0] <= v[k] <= rng[k][1]) for k in v)


def _stamp(run_id: str):
    try:
        return _dt.datetime.strptime(run_id[:15], "%Y%m%d-%H%M%S")
    except ValueError:
        return None


def seal(raw: Sequence[Mapping], held_out: str, *, model: str = P.PRIMARY_MODEL, features: str = "base",
         git_commit: str = "", dirty: str = "", manifest_sha256: str = "", trace_base=None) -> dict:
    """Fit the envelope on every confirmatory LIVE row of ``model`` on the L1 units other than ``held_out``
    (L1 grids, sweep stage, A1 rows excluded) and return the sealed record. Refuses when ``held_out`` already
    has a confirmatory row: a prediction sealed after the data exist is not prospective."""
    if held_out not in P.LIVE_UNITS:
        raise ValueError(f"held_out must be one of {P.LIVE_UNITS}")
    rows = P._l1_rows(raw, "sweep", model)
    already = _prereg_rows_of(raw, held_out)
    if already:
        raise ValueError(f"{held_out} already has {len(already)} confirmatory row(s) (first {already[0]}): "
                         "too late to seal")
    ers, skipped, _ = P._fa(rows, trace_base)
    f = env.fit(ers, features, target=env.FA_TARGET)
    ids = sorted(r.run_id for r in ers)
    return {"amendment": "A3", "held_out": held_out, "model": model, "features": features,
            "target": env.FA_TARGET, "sealed_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
            "git_commit": git_commit, "dirty": dirty, "manifest_sha256": manifest_sha256, "units": sorted({r.device for r in ers}),
            "train_run_ids": ids, "train_run_ids_sha256": _ids_sha(ids), "n_train": len(ids),
            "n_skipped": len(skipped), "fit": f.as_dict(), "train_range": _range(ers),
            "rule": "PREREG §6 steps 2-4 on the held-out unit (bias CI within +-log 1.25, RMS <= 1.5 sigma_pair)"}


def _coef(sealed: Mapping) -> np.ndarray:
    return np.array(sealed["fit"]["coef"], dtype=float)


def predict_log(sealed: Mapping, B: float, lam: float, m: float) -> float:
    """Predicted log failure-aware RMSE at (B, Lambda, m) from the sealed coefficients."""
    row = env.EpisodeRow(run_id="", device="", seed="", cell=(), B=B, lam=lam, m=m, y=1.0)
    X, _, names = env.design_matrix([row], sealed["features"])
    assert list(names) == list(sealed["fit"]["names"])
    return float(X[0] @ _coef(sealed))


def interval(sealed: Mapping, logy: float) -> tuple[float, float, float]:
    """``(prediction, lo, hi)`` in metres, capped at the 5 m failure penalty. [assume] The band is +-1.96 times
    the sealed fit's residual std in log space (one episode's spread, not a cell mean's)."""
    s = float(sealed["fit"]["resid_std"])
    cap = env.FAILURE_PENALTY_M
    return (min(math.exp(logy), cap), min(math.exp(logy - Z95 * s), cap), min(math.exp(logy + Z95 * s), cap))


def trace_coordinates(path) -> dict:
    """(B, Lambda, m) of a ``what=plan`` timing trace with fixed S and U: B = S x U, Lambda = p95 / 10 ms,
    m = share of calls over the 10 ms deadline (PREREG §2)."""
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if len({(r.get("S"), r.get("U")) for r in rows}) != 1:
        raise ValueError(f"{path}: the trace mixes S/U values")
    if any((r.get("what") or "plan") != "plan" for r in rows):
        raise ValueError(f"{path}: not a what=plan trace")
    lat = np.array([float(r["latency_s"]) for r in rows if env._f(r.get("latency_s")) is not None])
    if not len(lat):
        raise ValueError(f"{path}: no latencies")
    S, U = float(rows[0]["S"]), float(rows[0]["U"])
    p95 = float(np.quantile(lat, 0.95))
    return {"trace": str(path), "S": S, "U": U, "n_calls": int(len(lat)), "B": S * U,
            "lambda": p95 / DEADLINE_S, "m": float(np.mean(lat > DEADLINE_S)), "p95_s": p95}


def predict_from_trace(sealed: Mapping, path) -> dict:
    c = trace_coordinates(path)
    pred, lo, hi = interval(sealed, predict_log(sealed, c["B"], c["lambda"], c["m"]))
    return {**c, "predicted_rmse_m": pred, "band_m": [lo, hi]}


def score(raw: Sequence[Mapping], sealed: Mapping, n_boot: int = P.N_BOOT, seed: int = P.BOOT_SEED,
          trace_base=None) -> dict:
    """Refit on the sealed run IDs (must reproduce the sealed coefficients), then the §6 rule on the held-out
    unit's confirmatory rows, plus a per-cell table of predicted vs observed failure-aware RMSE."""
    by_id = {r.get("run_id", ""): r for r in raw}
    missing = [i for i in sealed["train_run_ids"] if i not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} sealed training rows are not in the manifest (first {missing[0]})")
    train_raw = [by_id[i] for i in sealed["train_run_ids"]]
    tr, _, _ = P._fa(train_raw, trace_base)
    f = env.fit(tr, sealed["features"], target=env.FA_TARGET)
    if not np.allclose(f.coef, _coef(sealed), rtol=0, atol=1e-9):
        raise ValueError("refit on the sealed rows does not reproduce the sealed coefficients")
    test_raw = [r for r in P._l1_rows(raw, "sweep", sealed["model"]) if r["device"] == sealed["held_out"]]
    te, te_skipped, te_by = P._fa(test_raw, trace_base)
    ref_of = {**{r["run_id"]: r.get("ref_id", "") for r in train_raw}, **{k: v.get("ref_id", "") for k, v in te_by.items()}}
    key_of = lambda r: (ref_of.get(r.run_id, ""), str(r.seed))  # noqa: E731
    out = {"held_out": sealed["held_out"], "n_test": len(te), "coefficients_reproduced": True,
           "test": P.heldout_paired(tr, te, key_of, sealed["features"], n_boot, seed),
           "run_ids": sorted(r.run_id for r in te), "n_test_skipped": len(te_skipped)}
    # Prospectiveness. run_ids carry the recording host's *local* time, so only rows stamped more than 14 h
    # before the seal (UTC) are certainly older than it; rows within 14 h of it are reported as uncertain.
    sealed_at = _dt.datetime.fromisoformat(sealed["sealed_utc"]).replace(tzinfo=None)
    before, unsure = [], []
    for r in te:
        st = _stamp(r.run_id)
        if st is None or abs((st - sealed_at).total_seconds()) <= 14 * 3600:
            unsure.append(r.run_id)
        elif st < sealed_at:
            before.append(r.run_id)
    out["rows_before_seal"] = sorted(before)
    out["rows_near_seal_uncertain"] = len(unsure)
    rng = sealed.get("train_range")
    out["n_outside_train_range"] = (sum(1 for r in te if _outside(r, rng)) if rng else None)
    cells: dict = {}
    for r in te:
        raw_r = te_by[r.run_id]
        cells.setdefault((r.policy, int(round(float(raw_r.get("S") or 0)))), []).append(r)
    table = []
    for (pol, S), rs in sorted(cells.items()):
        logp = [predict_log(sealed, r.B, r.lam, r.m) for r in rs]
        pred, lo, hi = interval(sealed, float(np.mean(logp)))
        table.append({"policy": pol, "S": S, "n": len(rs), "predicted_m": pred, "band_m": [lo, hi],
                      "observed_geo_mean_m": float(np.exp(np.mean(np.log([r.y for r in rs])))),
                      "n_crashed": sum(1 for r in rs if r.crashed is True)})
    out["cells"] = table
    t = out["test"]
    out["verdict"] = ("not run (" + t["note"] + ")" if t["passes"] is None
                      else ("prediction holds" if t["passes"] else "prediction fails"))
    if before:
        out["verdict"] = "not prospective (" + str(len(before)) + " held-out rows recorded before the seal)"
    return env._jsonable(out)


def main(argv=None) -> int:
    here = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seal")
    s.add_argument("--manifest", default=str(here / "manifest.csv"))
    s.add_argument("--held-out", default="pi5")
    s.add_argument("--out", required=True)
    t = sub.add_parser("trace")
    t.add_argument("--sealed", required=True)
    t.add_argument("traces", nargs="+")
    c = sub.add_parser("score")
    c.add_argument("--manifest", default=str(here / "manifest.csv"))
    c.add_argument("--sealed", required=True)
    c.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "seal":
        from latmpc.manifest import git_state
        if Path(a.out).exists():
            raise SystemExit(f"{a.out} exists: the first committed seal counts; write any other seal elsewhere "
                             "and report it")
        commit, dirty = git_state()
        rec = seal(P.read_manifest(a.manifest), a.held_out, git_commit=commit, dirty=dirty,
                   manifest_sha256=hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest(),
                   trace_base=Path(a.manifest).resolve().parent)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(env._jsonable(rec), indent=1) + "\n", encoding="utf-8")
        print(f"sealed {rec['n_train']} rows of {', '.join(rec['units'])}; sha256 of the file:",
              hashlib.sha256(Path(a.out).read_bytes()).hexdigest())
        return 0
    sealed = json.loads(Path(a.sealed).read_text(encoding="utf-8"))
    if a.cmd == "trace":
        for p in a.traces:
            r = predict_from_trace(sealed, p)
            print(f"{Path(p).name}: B {r['B']:.0f}, Lambda {r['lambda']:.2f}, m {r['m']:.2f} -> "
                  f"{r['predicted_rmse_m']:.2f} m [{r['band_m'][0]:.2f}, {r['band_m'][1]:.2f}]")
        return 0
    rep = score(P.read_manifest(a.manifest), sealed, trace_base=Path(a.manifest).resolve().parent)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    name = f"a3_{sealed['held_out']}_score"
    (out / f"{name}.json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(rep["verdict"], f"(outside the training range: {rep['n_outside_train_range']} of {rep['n_test']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
