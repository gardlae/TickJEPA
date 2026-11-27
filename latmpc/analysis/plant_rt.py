"""The LIVE plant's realised real-time factor per row, and the A5-draft sensitivities (2026-11-22).

What went wrong
---------------
A LIVE episode runs the plant in its own process on a wall-clock schedule (tick ``k`` at ``start + k x 10 ms``,
:mod:`latmpc.runtime.loop`). The controller measures its plan latency in wall time, but a plan reaches the plant at
the next *plant* tick. When the plant's own step takes longer than 10 ms, the plant falls behind the wall clock
and a plan of wall latency ``L`` lands after about ``L x plant_rt / 10 ms`` plant ticks instead of ``L / 10 ms``:
the episode is flown in slow motion, with every delay charged at a fraction ``plant_rt`` of its real value, while
the row's coordinates (Lambda = p95 / 10 ms, m) still say the wall value. On the Orin Nano the torch simulator at
batch size 1 took about 20 ms per tick: every confirmatory Orin row of 2026-11-19..22 ran at ``plant_rt``
0.43-0.50 (both units, both power modes); the Pi 5 and the cloud VM ran at 1.00.

What this module does
---------------------
* :func:`plant_rt_of`: a LIVE row's realised rate, from its ``plant_rt=`` note (rows since A5, measured by the plant
  process itself) or, for older rows, ``simulated span / (loop_unix1 - loop_unix0)``. The stamps bound the
  controller's loop, which runs from the plant's tick 0 to its last planner call (the plant then runs out the
  episode alone), so the window is short by up to one replan period plus that call: the healthy units read 1.002-1.004
  rather than 1.000, and a slow unit's rate is high by the same about 0.5 %. The simulated span is ``sweep_T_s``,
  or ``planner_nonfinite_tick`` x 10 ms when the controller stopped early at a blow-up (A2): otherwise those rows read
  0.54-0.69 instead of about 0.5 (critic, 2026-11-22). None for non-LIVE rows and rows without the stamps.
* :func:`plant_time_corrected`: copies of the rows with ``lambda``, ``p50/p95/p99`` scaled by ``plant_rt`` and
  ``miss_rate`` re-counted from the per-tick log against the deadline ``10 ms / plant_rt`` (the plant-time
  coordinates the episode was actually flown at). Rows at or above :data:`PLANT_RT_MIN` are unchanged.
* :func:`report`: the rate per unit and mode, and the two sensitivities of the A5 draft on the pilot/sweep rows:
  (i) the Pi 5 held-out test refitted on plant-time coordinates and with the Orin left out, beside the recorded
  A3 result; (ii) which rows the A5 rule would exclude. Written by ``python3 -m latmpc.analysis.plant_rt``.

[assume] ``PLANT_RT_MIN`` = 0.95: a plant more than 5 % slow is not real time (the healthy units read 0.97-1.004,
the slow ones 0.37-0.55). The rule itself would be a PREREG amendment (A5, D-064); it is a sensitivity, not applied by
default anywhere, and the user kept v1's Orin rows as recorded.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np

from latmpc.analysis import envelope as env

PLANT_RT_MIN = 0.95
DEADLINE_S = 0.01
_NOTE = {k: re.compile(r"(?:^|;)\s*" + k + r"=([^;]*)") for k in
         ("plant_rt", "loop_unix0", "loop_unix1", "sweep_T_s", "sim_overruns", "plant_impl", "planner_nonfinite_tick")}


def note(r: Mapping, key: str) -> str | None:
    m = _NOTE[key].search(r.get("notes") or "")
    return m.group(1).strip() if m else None


def plant_rt_of(r: Mapping) -> float | None:
    """Realised plant rate of a LIVE row (module docstring); None when unknown or not LIVE."""
    if r.get("clock") != "LIVE" or r.get("kind", "episode") != "episode":
        return None
    v = env._f(note(r, "plant_rt"))
    if v is not None:
        return v
    u0, u1, T = env._f(note(r, "loop_unix0")), env._f(note(r, "loop_unix1")), env._f(note(r, "sweep_T_s"))
    nf = env._f(note(r, "planner_nonfinite_tick"))
    if nf is not None and nf > 0:
        T = nf * DEADLINE_S                 # A2: the controller's window ended at the blow-up tick
    if u0 is None or u1 is None or T is None or u1 <= u0 or T <= 0:
        return None
    return T / (u1 - u0)


def plant_rt_source(r: Mapping) -> str:
    return "note" if note(r, "plant_rt") is not None else ("loop_unix" if plant_rt_of(r) is not None else "none")


def _log_miss_rate(path: Path, deadline_s: float) -> float | None:
    """Share of calls in a per-tick log with ``latency_s`` above ``deadline_s`` (None without a readable log)."""
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            lat = [float(r["latency_s"]) for r in csv.DictReader(fh) if r.get("call") == "1" and r.get("latency_s")]
    except (OSError, KeyError, ValueError):
        return None
    if not lat:
        return None
    return float(np.mean(np.asarray(lat) > deadline_s + 1e-12))


def plant_time_corrected(raw: Sequence[Mapping], trace_base=None, rt_min: float = PLANT_RT_MIN) -> list[dict]:
    """Copies of ``raw`` with slow-plant LIVE rows moved to plant-time coordinates (module docstring).

    Notes get ``plant_time_corrected=1; plant_rt_used=<rt>; plant_time_m=<log|kept>`` (``kept``: no per-tick
    log, so ``miss_rate`` is left as recorded, an upper bound of the plant-time value)."""
    out = []
    for r in raw:
        rt = plant_rt_of(r)
        if rt is None or not (rt < rt_min):
            out.append(dict(r))
            continue
        c = dict(r)
        for k in ("lambda", "p50", "p95", "p99"):
            v = env._f(c.get(k))
            if v is not None:
                c[k] = repr(v * rt)
        m_src = "kept"
        tp = c.get("trace_path") or ""
        if tp:
            p = Path(tp)
            cands = [p] if p.is_absolute() else ([Path(trace_base) / p] if trace_base is not None else []) + [p]
            for cand in cands:
                m = _log_miss_rate(cand, DEADLINE_S / rt)
                if m is not None:
                    c["miss_rate"] = repr(m)
                    m_src = "log"
                    break
        c["notes"] = (c.get("notes") or "") + f"; plant_time_corrected=1; plant_rt_used={rt:.3f}; plant_time_m={m_src}"
        out.append(c)
    return out


# --------------------------------------------------------------------------- report


def rate_table(raw: Sequence[Mapping]) -> list[dict]:
    """Per (unit, mode, confirmatory?): n LIVE rows, rows with a known rate, median / min / max, rows below the bound."""
    g: dict = {}
    for r in raw:
        if r.get("kind") != "episode" or r.get("clock") != "LIVE":
            continue
        key = (r.get("device", ""), r.get("device_mode", ""), "prereg=v1" in (r.get("notes") or ""))
        d = g.setdefault(key, {"n": 0, "rates": [], "sources": {}})
        d["n"] += 1
        rt = plant_rt_of(r)
        if rt is not None:
            d["rates"].append(rt)
        src = plant_rt_source(r)
        d["sources"][src] = d["sources"].get(src, 0) + 1
    rows = []
    for (u, mode, conf), d in sorted(g.items()):
        rt = np.asarray(d["rates"])
        rows.append({"unit": u, "mode": mode, "confirmatory": conf, "n": d["n"], "n_known": int(rt.size),
                     "median": float(np.median(rt)) if rt.size else None,
                     "min": float(rt.min()) if rt.size else None, "max": float(rt.max()) if rt.size else None,
                     "n_below": int((rt < PLANT_RT_MIN).sum()), "sources": d["sources"]})
    return rows


def pi_heldout(raw: Sequence[Mapping], trace_base=None, n_boot: int | None = None) -> dict:
    """The A3 question (predict the Pi 5 from the other units) under three treatments of the Orin rows: as
    recorded, plant-time corrected, and left out. PREREG §6's paired rule (bias within +-log 1.25, RMS <= 1.5
    sigma_pair) on the L1 rows (jepa_p2, sweep stage), fitted on every unit but pi5."""
    from latmpc.analysis import prereg as P
    n_boot = P.N_BOOT if n_boot is None else n_boot
    out = {}
    variants = {"as_recorded": list(raw), "plant_time": plant_time_corrected(raw, trace_base),
                "orin_excluded": [r for r in raw if not str(r.get("device", "")).startswith("orin")]}
    for name, rows in variants.items():
        l1 = P._l1_rows(rows, "sweep", P.PRIMARY_MODEL)
        ers, skipped, by_id = P._fa(l1, trace_base)
        ref_of = {k: v.get("ref_id", "") for k, v in by_id.items()}
        key_of = lambda r: (ref_of.get(r.run_id, ""), str(r.seed))  # noqa: E731
        train = [r for r in ers if r.device != "pi5"]
        test = [r for r in ers if r.device == "pi5"]
        rec = {"n_train": len(train), "train_units": sorted({r.device for r in train}), "n_test": len(test)}
        if len(train) < 8 or not test:
            rec["note"] = "too few rows"
        else:
            try:
                f = env.fit(train, "base", target=env.FA_TARGET)
                rec["fit"] = {"names": list(f.names), "coef": [float(c) for c in f.coef], "r2": float(f.r2),
                              "resid_std": float(f.resid_std)}
                rec["test"] = P.heldout_paired(train, test, key_of, "base", n_boot, P.BOOT_SEED)
                try:
                    rec["partial_r2_device"] = env.device_variance(ers, "base").get("partial_r2_device")
                except env.EnvelopeError as e:
                    rec["partial_r2_device"] = str(e)
            except env.EnvelopeError as e:
                rec["note"] = str(e)
        out[name] = rec
    return env._jsonable(out)


def a5_exclusions(raw: Sequence[Mapping]) -> dict:
    """What the A5 rule (LIVE rows need plant_rt >= PLANT_RT_MIN) excludes among the frozen grids, per grid."""
    from latmpc.analysis import prereg as P
    per: dict = {}
    for r in raw:
        if r.get("kind") != "episode" or "prereg=v1" not in (r.get("notes") or ""):
            continue
        g = P.grid_of(r)            # the frozen grid's name (v1 or A4), None for any other hash
        if g is None:
            continue
        d = per.setdefault(g, {"rows": 0, "live": 0, "excluded": 0, "unknown": 0})
        d["rows"] += 1
        if r.get("clock") != "LIVE":
            continue
        d["live"] += 1
        rt = plant_rt_of(r)
        if rt is None:
            d["unknown"] += 1
        elif rt < PLANT_RT_MIN:
            d["excluded"] += 1
    return per


def report(raw: Sequence[Mapping], trace_base=None, n_boot: int | None = None) -> dict:
    return env._jsonable({"plant_rt_min": PLANT_RT_MIN, "rates": rate_table(raw),
                          "a5_exclusions": a5_exclusions(raw), "pi_heldout": pi_heldout(raw, trace_base, n_boot)})


def _f3(v):
    return "n/a" if v is None else (f"{v:.3f}" if isinstance(v, (int, float)) else str(v))


def to_markdown(rep: Mapping) -> str:
    L = ["# The LIVE plant's realised real-time factor (A5 draft, 2026-11-22)", "",
         "`plant_rt` = simulated seconds / wall seconds of the plant process's tick loop (1.00 = real time). Rows "
         "since A5 carry it in their notes; older rows: `sweep_T_s / (loop_unix1 - loop_unix0)`. A plan of wall "
         "latency L lands after about L x plant_rt / 10 ms plant ticks, so a row below 1 charged only that fraction "
         f"of its real delays. Bound [assume]: {rep['plant_rt_min']}.", "",
         "| Unit | Mode | Confirmatory | LIVE rows | rate known | median | min | max | below bound | source |",
         "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for t in rep["rates"]:
        L.append(f"| {t['unit']} | {t['mode']} | {t['confirmatory']} | {t['n']} | {t['n_known']} | {_f3(t['median'])} | "
                 f"{_f3(t['min'])} | {_f3(t['max'])} | {t['n_below']} | {t['sources']} |")
    L += ["", "## What the A5 rule would exclude (frozen grids, prereg=v1 rows)", "",
          "| Grid | rows | LIVE | excluded (slow plant) | rate unknown |", "| --- | --- | --- | --- | --- |"]
    for g, d in sorted(rep["a5_exclusions"].items()):
        L.append(f"| {g} | {d['rows']} | {d['live']} | {d['excluded']} | {d['unknown']} |")
    L += ["", "## Predicting the Pi 5 from the other units (the A3 question), three treatments of the Orin rows", "",
          "Fit on every L1 unit but pi5 (jepa_p2, sweep stage, failure-aware RMSE, features base); PREREG §6's "
          "paired rule on the Pi's rows (the rule tests the bias CI, not its point). The sealed A3 score (as recorded) was "
          "bias -0.286 (limit +-0.223): the Pi flew better than the Orin-and-cloud surface predicted. The Orin-excluded "
          "variant trains on the cloud's 30 rows only (a weak fit). The partial R^2 here is the sweep stage's, not G3's.", "",
          "| Orin rows | train n (units) | test n | bias [95 % CI] | RMS | 1.5 sigma_pair | passes | partial R^2 device | fit R^2 |",
          "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for name, rec in rep["pi_heldout"].items():
        t = rec.get("test") or {}
        ci = t.get("ci")
        ci_s = f"{_f3(t.get('bias'))} [{_f3(ci[0])}, {_f3(ci[1])}]" if ci else _f3(t.get("bias"))
        sig = t.get("sigma_pair")
        L.append(f"| {name} | {rec['n_train']} ({', '.join(rec.get('train_units', []))}) | {rec['n_test']} | {ci_s} | "
                 f"{_f3(t.get('rms'))} | {_f3(None if sig is None else 1.5 * sig)} | {t.get('passes', rec.get('note', ''))} | "
                 f"{_f3(rec.get('partial_r2_device'))} | {_f3((rec.get('fit') or {}).get('r2'))} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    here = Path(__file__).resolve().parents[2]
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", default=str(here / "manifest.csv"))
    ap.add_argument("--out", default=str(here / "results" / "prereg" / "plant_rt"))
    ap.add_argument("--n-boot", type=int, default=None)
    a = ap.parse_args(argv)
    with open(a.manifest, newline="", encoding="utf-8") as fh:
        raw = [dict(r) for r in csv.DictReader(fh)]
    rep = report(raw, trace_base=Path(a.manifest).resolve().parent, n_boot=a.n_boot)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(rep, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    out.with_suffix(".md").write_text(to_markdown(rep), encoding="utf-8")
    for t in rep["rates"]:
        if t["confirmatory"]:
            print(f"{t['unit']:14s} {t['mode']:14s} n={t['n']:4d} plant_rt median {_f3(t['median'])} "
                  f"[{_f3(t['min'])}, {_f3(t['max'])}] below {rep['plant_rt_min']}: {t['n_below']}")
    for name, rec in rep["pi_heldout"].items():
        t = rec.get("test") or {}
        print(f"pi5 held out, Orin {name}: bias {_f3(t.get('bias'))} ci {t.get('ci')} passes {t.get('passes')}")
    print("wrote", out.with_suffix(".md"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
