"""Model-compute crossover B* (L-16b, bet L3).

    python3 -m latmpc.analysis.crossover --manifest manifest.csv [--jepa jepa_p2] [--reference M]
                                         [--device D] [--policy P] [--clock C] [--n-boot 2000]

Bet L3 (README §2): below some budget B* a cheaper model with more samples beats the JEPA model.

* :func:`curves`: per model, the target (rmse_pos) against B, one point per B level with the mean
  and the per-seed values;
* :func:`bstar`: the smallest B above which the JEPA model beats the reference model at every
  shared B level, log-interpolated between the last level it loses and the next;
* :func:`bootstrap_bstar`: a percentile CI for B*, resampling seeds within each (model, B) cell.

Outcomes of :func:`bstar` (``status``): ``"crossover"`` (B* finite), ``"no_crossover"`` (JEPA
wins at every shared B: L3's kill), ``"jepa_never_wins"`` (the reference still wins or ties at the
largest shared B) and ``"no_shared_B"``.

Modelling choices marked ``[assume]`` are this module's, not the plan's. Pure numpy. The CLI only
reads the manifest.

Crashed episodes are not removed here: their RMSE (often tens of metres) enters the means as is. The envelope fit leaves them out and reports a crash table (:func:`latmpc.analysis.envelope.crash_table`); read this module's results next to it.
"""

from __future__ import annotations

import argparse
import math
from typing import Mapping, Sequence

import numpy as np

from latmpc.analysis.envelope import _jsonable, _n, load_episode_rows
from latmpc.analysis.ranking import DEFAULT_RESULTS, rows_banner, write_report

# [assume] Models never used as the "cheaper reference" by default: ``exact`` is the
# true-parameter oracle, not a deployable cheaper model.
EXCLUDE_REFERENCE = ("exact",)
JEPA_PREFIX = "jepa"
JEPA_PREFERENCE = ("jepa_p2", "jepa")     # D-036: JEPA + P2 is the learned model
# [assume] Episodes are put on a B level by rounding the B column to 3 significant figures, so
# a fixed (S, U) sweep gives one level per S*U while measured anytime B values that agree to
# 3 digits pool.
B_SIG_FIGS = 3
POOL_KEYS = ("device", "policy", "clock")
BLOCK_POOL_KEYS = ("device", "clock")     # pooling these withholds B* unless allow_pool


def b_level(B: float, sig: int = B_SIG_FIGS) -> float:
    if B <= 0:
        raise ValueError("B must be > 0")
    return float(f"{B:.{sig - 1}e}")


def curves(rows, sig: int = B_SIG_FIGS) -> dict:
    """``{model: {B_level: [(seed, target) per episode]}}`` (B levels sorted ascending)."""
    out: dict = {}
    for r in rows:
        out.setdefault(r.model, {}).setdefault(b_level(r.B, sig), []).append((r.seed, r.y))
    return {m: dict(sorted(v.items())) for m, v in sorted(out.items())}


def _ys(cell) -> list:
    return [y for _, y in cell]


def _means(curve: Mapping) -> dict:
    return {b: float(np.mean(_ys(v))) for b, v in curve.items()}


def pick_jepa(models: Sequence[str], jepa: str | None = None) -> str:
    if jepa is not None:
        if jepa not in models:
            raise ValueError(f"JEPA model {jepa!r} not in {sorted(models)}")
        return jepa
    for m in JEPA_PREFERENCE:
        if m in models:
            return m
    cands = [m for m in models if m.startswith(JEPA_PREFIX)]
    if len(cands) != 1:
        raise ValueError(f"cannot pick the JEPA model from {sorted(models)}; pass jepa=")
    return cands[0]


def pick_reference(cv: Mapping, jepa: str, reference: str | None = None,
                   exclude: Sequence[str] = EXCLUDE_REFERENCE) -> str:
    """The reference model: ``reference`` if given, else the best non-JEPA model.

    [assume] "Best" = the lowest mean of log(seed-mean target) over the B levels it shares with
    the JEPA model; models sharing no B level with JEPA are not candidates. The choice is made
    once on the full data and held fixed in the bootstrap.
    """
    if reference is not None:
        if reference not in cv:
            raise ValueError(f"reference model {reference!r} not in {sorted(cv)}")
        return reference
    jb = set(cv[jepa])
    scores = {}
    for m, c in cv.items():
        if m.startswith(JEPA_PREFIX) or m in exclude:
            continue
        shared = sorted(jb & set(c))
        if shared:
            scores[m] = float(np.mean([math.log(np.mean(_ys(c[b]))) for b in shared]))
    if not scores:
        raise ValueError(f"no non-JEPA reference model shares a B level with {jepa!r} "
                         f"(models: {sorted(cv)}, excluded: {list(exclude)})")
    return min(sorted(scores), key=scores.get)


def bstar(jepa_means: Mapping, ref_means: Mapping) -> dict:
    """B* from two ``{B: mean target}`` curves on their shared B levels.

    ``d(B) = log(jepa / ref)``; JEPA wins where d < 0. With ``i`` the largest shared level where
    d >= 0, B* interpolates the zero of d linearly in log B between levels i and i + 1.
    [assume] A tie counts as a JEPA loss; interpolation is linear in (log B, log ratio); with a
    non-monotone d the crossover after the last loss is reported (earlier wins are ignored).
    """
    Bs = sorted(set(jepa_means) & set(ref_means))
    if not Bs:
        return {"status": "no_shared_B", "bstar": None, "B": [], "log_ratio": []}
    d = [math.log(jepa_means[b] / ref_means[b]) for b in Bs]
    lose = [i for i, v in enumerate(d) if v >= 0]
    out = {"B": Bs, "log_ratio": d}
    if not lose:
        return {"status": "no_crossover", "bstar": None, **out}
    i = lose[-1]
    if i == len(Bs) - 1:
        return {"status": "jepa_never_wins", "bstar": None, **out}
    t = d[i] / (d[i] - d[i + 1])               # d[i] >= 0 > d[i+1]
    lb = math.log(Bs[i]) + t * (math.log(Bs[i + 1]) - math.log(Bs[i]))
    return {"status": "crossover", "bstar": math.exp(lb), **out}


def _status_value(res: dict) -> float:
    """B* on an extended line: -inf for no crossover (JEPA wins below every level), +inf for
    jepa_never_wins, NaN for no_shared_B."""
    return {"crossover": res["bstar"], "no_crossover": -math.inf,
            "jepa_never_wins": math.inf}.get(res["status"], math.nan)


def _shared_cells(cv: Mapping, jepa: str, reference: str) -> tuple[dict, dict]:
    Bs = sorted(set(cv[jepa]) & set(cv[reference]))
    return {b: cv[jepa][b] for b in Bs}, {b: cv[reference][b] for b in Bs}


def _common_seeds(cells: Sequence) -> list | None:
    """The common seed list if every cell has exactly the same seeds, each once; else None."""
    sets = []
    for c in cells:
        seeds = [sd for sd, _ in c]
        if len(set(seeds)) != len(seeds):
            return None
        sets.append(frozenset(seeds))
    return sorted(sets[0]) if sets and all(x == sets[0] for x in sets) else None


def bootstrap_bstar(cv: Mapping, jepa: str, reference: str, n_boot: int = 2000,
                    seed: int = 0, alpha: float = 0.05, paired: bool = True) -> dict:
    """Percentile CI for B* over the B levels both models share.

    Paired (default): seeds share the initial state / reference (gp<seed>) across models and B,
    so each replicate draws one resample of seed IDs and applies it to every (model, B) cell.
    If the cells do not all hold the same seeds (each once), or ``paired=False``, it falls back
    to resampling episodes within each cell independently (``"paired": False`` plus a note).

    No CI (``unavailable`` set, lo/hi None) when any used cell has fewer than two episodes: a
    one-episode cell has no resampling spread and would give a falsely narrow interval.
    Replicates without a finite B* sit at -inf (no crossover) or +inf (JEPA never wins), so a CI
    bound can be open (reported as None with ``lo_open`` / ``hi_open``). Quantiles are order
    statistics (``inverted_cdf``), fixed RNG ``seed`` -> identical results.
    """
    jc, rc = _shared_cells(cv, jepa, reference)
    cells = list(jc.values()) + list(rc.values())
    out = {"n_boot": n_boot, "seed": seed, "alpha": alpha, "paired": False,
           "frac_no_crossover": None, "frac_jepa_never_wins": None,
           "lo": None, "hi": None, "lo_open": False, "hi_open": False, "unavailable": None,
           "notes": []}
    singles = sum(len(c) < 2 for c in cells)
    if not cells or singles:
        out["unavailable"] = (f"{singles} used (model, B) cell(s) with fewer than 2 episodes: "
                              "no CI" if cells else "no shared B level: no CI")
        return out
    common = _common_seeds(cells) if paired else None
    if paired and common is None:
        out["notes"].append("seed sets differ across (model, B) cells: unpaired per-cell "
                            "resampling")
    rng = np.random.default_rng(seed)
    if common is not None:
        out["paired"] = True
        pos = {sd: i for i, sd in enumerate(common)}
        Y = {key: np.array([y for _, y in sorted(c, key=lambda t: pos[t[0]])])
             for key, c in [(("j", b), v) for b, v in jc.items()]
             + [(("r", b), v) for b, v in rc.items()]}
    vals = np.empty(n_boot)
    for k in range(n_boot):
        if common is not None:
            idx = rng.integers(0, len(common), size=len(common))
            jm = {b: float(Y[("j", b)][idx].mean()) for b in jc}
            rm = {b: float(Y[("r", b)][idx].mean()) for b in rc}
        else:
            jm = {b: float(np.mean(rng.choice(_ys(v), size=len(v)))) for b, v in jc.items()}
            rm = {b: float(np.mean(rng.choice(_ys(v), size=len(v)))) for b, v in rc.items()}
        vals[k] = _status_value(bstar(jm, rm))
    ok = vals[~np.isnan(vals)]
    out.update(frac_no_crossover=float(np.mean(ok == -math.inf)) if len(ok) else None,
               frac_jepa_never_wins=float(np.mean(ok == math.inf)) if len(ok) else None)
    if len(ok):
        lo, hi = np.quantile(ok, [alpha / 2, 1 - alpha / 2], method="inverted_cdf")
        out.update(lo=float(lo) if math.isfinite(lo) else None,
                   hi=float(hi) if math.isfinite(hi) else None,
                   lo_open=bool(lo == -math.inf), hi_open=bool(hi == math.inf))
    return out


def analyse(source, *, target: str = "rmse_pos", jepa: str | None = None,
            reference: str | None = None, device: str | None = None, policy: str | None = None,
            clock: str | None = None, n_boot: int = 2000, seed: int = 0,
            exclude: Sequence[str] = EXCLUDE_REFERENCE, allow_pool: bool = False,
            paired: bool = True) -> dict:
    """Curves, B* and its bootstrap CI from a manifest path or row dicts.

    Rows spanning several devices or clocks are one pooled sweep: B* and its CI are still
    computed and reported, but :func:`bstar_value` / :func:`bstar_ci` return None unless
    ``allow_pool=True``; pin one sweep with ``device=`` / ``clock=`` instead.
    """
    rows, skipped = load_episode_rows(source, target=target, policy=policy, clock=clock)
    if device is not None:
        skipped += [{"run_id": r.run_id, "reason": f"device={r.device} filtered"}
                    for r in rows if r.device != device]
        rows = [r for r in rows if r.device == device]
    cv = curves(rows)
    rep = {"target": target, "n_rows": len(rows), "skipped_rows": skipped, "notes": [],
           "filters": {"device": device, "policy": policy, "clock": clock},
           "curves": {m: {"B": list(c), "mean": list(_means(c).values()),
                          "std": [float(np.std(_ys(v), ddof=1)) if len(v) > 1 else None
                                  for v in c.values()],
                          "n": [len(v) for v in c.values()]} for m, c in cv.items()},
           "jepa": None, "reference": None, "result": None, "ci": None,
           "run_ids": [r.run_id for r in rows], "allow_pool": allow_pool,
           "pooled": [k for k in BLOCK_POOL_KEYS if len({getattr(r, k) for r in rows}) > 1]}
    pooled = [f"{k} ({', '.join(sorted({getattr(r, k) for r in rows}))})" for k in POOL_KEYS
              if len({getattr(r, k) for r in rows}) > 1]
    if pooled:
        rep["notes"].append("WARNING pooled across " + "; ".join(pooled)
                            + ": filter with --device/--policy/--clock for one sweep")
    if rep["pooled"] and not allow_pool:
        rep["notes"].append("B* and CI withheld (bstar_value/bstar_ci -> None): rows span "
                            + ", ".join(rep["pooled"]) + "; pass allow_pool=True (--pool) to use")
    try:
        j = pick_jepa(list(cv), jepa)
        ref = pick_reference(cv, j, reference, exclude)
    except ValueError as e:
        rep["notes"].append(str(e))
        return _jsonable(rep)
    rep.update(jepa=j, reference=ref, result=bstar(_means(cv[j]), _means(cv[ref])))
    rep["ci"] = bootstrap_bstar(cv, j, ref, n_boot=n_boot, seed=seed, paired=paired)
    return _jsonable(rep)


def _withheld(rep: dict) -> bool:
    return bool(rep.get("pooled")) and not rep.get("allow_pool")


def bstar_value(rep: dict):
    """B* from an :func:`analyse` report: None unless status is ``crossover``, and None for a
    device/clock-pooled report analysed without ``allow_pool``."""
    if _withheld(rep):
        return None
    return (rep.get("result") or {}).get("bstar")


def bstar_ci(rep: dict):
    """``(lo, hi)`` from an :func:`analyse` report, a bound None when open; None as a whole when
    no CI is available (a used cell with < 2 seeds: ``rep["ci"]["unavailable"]``), there is no
    result, or the report pools devices/clocks without ``allow_pool``."""
    ci = rep.get("ci")
    if _withheld(rep) or not ci or ci.get("unavailable"):
        return None
    return ci.get("lo"), ci.get("hi")


def to_markdown(rep: dict) -> str:
    L = [f"# Model-compute crossover B* ({rep['target']} vs B)", "", rows_banner(rep["run_ids"]), "",
         f"Rows used: {rep['n_rows']}; skipped rows: {len(rep['skipped_rows'])}; filters: "
         + ", ".join(f"{k}={v}" for k, v in rep["filters"].items() if v is not None) + "."]
    L += [f"- note: {n}" for n in rep["notes"]]
    L += ["", "| model | B | mean | std | n |", "|---|---|---|---|---|"]
    for m, c in rep["curves"].items():
        for b, mu, s, n in zip(c["B"], c["mean"], c["std"], c["n"]):
            L.append(f"| {m} | {_n(b, 1)} | {_n(mu, 4)} | {_n(s, 4)} | {n} |")
    res = rep.get("result")
    if res:
        ci = rep["ci"]
        if ci["unavailable"]:
            ci_txt = f"CI unavailable ({ci['unavailable']})"
        else:
            lo = "open" if ci["lo_open"] else _n(ci["lo"], 1)
            hi = "open" if ci["hi_open"] else _n(ci["hi"], 1)
            ci_txt = (f"{100 * (1 - ci['alpha']):.0f}% CI [{lo}, {hi}] ({ci['n_boot']} "
                      f"{'paired' if ci['paired'] else 'unpaired'} resamples, seed {ci['seed']}; "
                      f"no-crossover share {_n(ci['frac_no_crossover'])}, JEPA-never-wins share "
                      f"{_n(ci['frac_jepa_never_wins'])})")
        L += ["", f"JEPA model {rep['jepa']} vs reference {rep['reference']}: status "
              f"**{res['status']}**, B* = {_n(res['bstar'], 1)}, {ci_txt}."]
        L += [f"- note: {n}" for n in ci["notes"]]
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--target", default="rmse_pos")
    ap.add_argument("--jepa", default=None)
    ap.add_argument("--reference", default=None)
    ap.add_argument("--device", default=None)
    ap.add_argument("--policy", default=None)
    ap.add_argument("--clock", default=None)
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool", action="store_true",
                    help="accept B* from rows spanning several devices or clocks")
    ap.add_argument("--out", default=str(DEFAULT_RESULTS / "crossover"))
    a = ap.parse_args(argv)
    rep = analyse(a.manifest, target=a.target, jepa=a.jepa, reference=a.reference,
                  device=a.device, policy=a.policy, clock=a.clock, n_boot=a.n_boot, seed=a.seed,
                  allow_pool=a.pool)
    rep["manifest"] = str(a.manifest)
    md = to_markdown(rep)
    print(md)
    paths = write_report(a.out, "crossover", rep, md, a.manifest)
    print("wrote " + ", ".join(str(p) for p in paths.values()))
    return 0 if rep.get("result") else 1


if __name__ == "__main__":
    raise SystemExit(main())
