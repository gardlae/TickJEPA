"""EXPLORATORY (2026-11-25 night): is the lateness cliff the replan period or the 50 ms model step?

    python3 scripts/cliff/replan_period.py [--manifest manifest.csv] [--out-dir DIR]

Reads the clean jepa_p2 rows of three constant-latency grids on the in-between track (device_name sim-cpu, notes
``exploratory=sim-cliff``), all at fixed S 128-512 (above the sample cliff):

* replan_ticks 5 (the default): grid cliff_lambda_const_esc2 (``cause=deadline``, device_mode ``cliff``);
* replan_ticks 10 and 15: grids cliff_replan_rt{10,15}_esc2 (``cause=replan``, device_mode ``cliff-rt<n>``).

Tabulates crashed / n by replan period and Lambda (pooled over S, and per S), the largest Lambda at which no row
crashed and the smallest at which every row did, and survivor geometric-mean RMSE. A plan lands at tick
k + ceil(L / 10 ms) and is on time when it lands at or before the next boundary, so a replan-period cliff sits
between Lambda = replan_ticks and replan_ticks + 1. Output: replan_period.md and .json beside this script.
Pure stdlib; helpers shared with sim_cliff.py.
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sim_cliff import LM, cell, notes_of  # noqa: E402

S_KEEP = (128, 256, 512)


def replan_ticks_of(r: dict) -> int | None:
    n = notes_of(r)
    if n.get("cause") == "deadline" and r.get("device_mode") == "cliff":
        return 5
    if n.get("cause") == "sample" and r.get("device_mode") == "cliff":
        return 5  # cliff_samples_const0_esc2: zero latency at the default; the deadline grid's Lambda 0 cells share its keys
    if n.get("cause") == "replan":
        return int(n["replan_ticks"])
    return None


def schedule(rt: int, lam: float) -> tuple[int, int]:
    """(call interval, landing delay) in ticks under a constant latency."""
    lt = math.ceil(lam - 1e-9)
    return rt * max(1, math.ceil(lt / rt)), lt


def plan_age_ms(rt: int, lam: float) -> int:
    """Age of the oldest action executed, in ms: a call lands ``lt = ceil(Lambda)`` ticks after it was issued, the next
    call goes out at the first boundary at or after landing (interval ``I`` ticks) and lands ``lt`` later, so the plan
    is in use until tick I + lt after the state it was computed from (constant latency)."""
    return 10 * sum(schedule(rt, lam))


def fmt(x, nd=2):
    return "—" if x is None else f"{x:.{nd}f}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", default=str(LM / "manifest.csv"))
    ap.add_argument("--out-dir", default=str(HERE))
    a = ap.parse_args(argv)
    rows = [r for r in csv.DictReader(open(a.manifest, newline=""))
            if r.get("kind") == "episode" and r.get("device") == "sim-cpu" and r.get("model") == "jepa_p2"
            and notes_of(r).get("exploratory") == "sim-cliff" and notes_of(r).get("track") == "esc2"
            and (r.get("dirty") or "").lower() != "true" and replan_ticks_of(r) is not None
            and int(float(r["S"])) in S_KEEP and r.get("ref_id") in ("lem0", "lem1")
            and r.get("seed") in ("0", "1", "2")]  # the zero-latency grid also has seeds 3-5
    # One row per sweep key (a re-run of a key would otherwise count twice).
    seen, n_dup, uniq = set(), 0, []
    for r in rows:
        k = notes_of(r).get("sweep_key") or r["run_id"]
        if k in seen:
            n_dup += 1
            continue
        seen.add(k)
        uniq.append(r)
    rows = uniq
    # The manifest's lambda column (p95 / deadline) equals the CONSTANT trace's Lambda (0 for L = 0).
    cells = collections.defaultdict(list)
    for r in rows:
        cells[(replan_ticks_of(r), round(float(r["lambda"]), 3), int(float(r["S"])))].append(r)
    out = {"exploratory": True, "n_rows": len(rows), "n_duplicates_dropped": n_dup, "S": list(S_KEEP), "replan": {}}
    md = ["# Lateness cliff vs replan period (exploratory, simulation only)", "",
          "jepa_p2, in-between track, CONSTANT clock charged Lambda x 10 ms, fixed S 128-512, refs lem0-lem1 x seeds 0-2"
          " (6 rows per S). crashed / n; surv = survivor geometric-mean position RMSE (m). A plan is on time when it"
          " lands at or before the next replan boundary, so a replan-period cliff sits between Lambda = replan_ticks"
          " and replan_ticks + 1.", ""]
    for rt in sorted({k[0] for k in cells}):
        lams = sorted({k[1] for k in cells if k[0] == rt})
        rec = {}
        md += [f"## replan_ticks {rt} ({rt * 10} ms)", "",
               "| Λ | oldest plan (ms) | " + " | ".join(f"S {s}" for s in S_KEEP) + " | pooled | surv (m) |",
               "| ---: | ---: | " + " | ".join("---:" for _ in S_KEEP) + " | ---: | ---: |"]
        for lam in lams:
            per_s = {s: cell(cells[(rt, lam, s)]) for s in S_KEEP if cells.get((rt, lam, s))}
            pooled = cell([r for s in S_KEEP for r in cells.get((rt, lam, s), [])])
            rec[str(lam)] = {"pooled": pooled, "plan_age_ms": plan_age_ms(rt, lam),
                            "per_S": {str(s): c for s, c in per_s.items()}}
            md.append(f"| {lam:g} | {plan_age_ms(rt, lam)} | " + " | ".join(
                f"{per_s[s]['crashed']}/{per_s[s]['n']}" if s in per_s else "—" for s in S_KEEP)
                + f" | {pooled['crashed']}/{pooled['n']} | {fmt(pooled['surv_geo_m'])} |")
        allc = [l for l in lams if rec[str(l)]["pooled"]["crashed"] == rec[str(l)]["pooled"]["n"]]
        first_all = min(allc) if allc else None
        none = [l for l in lams if rec[str(l)]["pooled"]["crashed"] == 0 and (first_all is None or l < first_all)]
        summ = {"max_lambda_no_crash": max(none) if none else None, "min_lambda_all_crash": first_all}
        rec["summary"] = summ
        out["replan"][str(rt)] = rec
        md += ["", f"No crash up to Λ = {summ['max_lambda_no_crash']}; every row crashes from Λ = "
                   f"{summ['min_lambda_all_crash']}.", ""]
    # Same schedule, same rows: with constant latency the loop only sees the call interval and the landing delay, so
    # two replan periods that give the same (interval, ceil(Lambda)) must give identical episodes (e.g. 5 and 10 at
    # Lambda 6-10, where a late plan at the default pushes the next call to tick 10).
    keyed = collections.defaultdict(dict)
    for r in rows:
        rt, lam = replan_ticks_of(r), round(float(r["lambda"]), 3)
        keyed[(schedule(rt, lam), int(float(r["S"])), r["ref_id"], r["seed"])][rt] = r
    pairs = [(v[a], v[b]) for v in keyed.values() for a in v for b in v if a < b]
    same = sum(p["rmse_pos"] == q["rmse_pos"] and notes_of(p).get("crashed") == notes_of(q).get("crashed")
               for p, q in pairs)
    out["same_schedule_check"] = {"pairs": len(pairs), "identical": same}
    md += ["## Same schedule, same episode", "",
           f"Rows whose replan periods give the same call interval and landing delay: {len(pairs)} pairs, "
           f"{same} identical in position RMSE and crash flag.", ""]
    rid = sorted(r["run_id"] for r in rows)
    out["run_ids_first_last"] = [rid[0], rid[-1]] if rid else []
    md += ["Run IDs: " + (f"{rid[0]} … {rid[-1]} ({len(rid)} rows)" if rid else "none") + ".", ""]
    od = Path(a.out_dir)
    (od / "replan_period.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    (od / "replan_period.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
