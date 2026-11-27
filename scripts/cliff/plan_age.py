"""EXPLORATORY (2026-11-25 night): does the age of the executed plan order the lateness cliff on every track, miss
policy and model?

    python3 scripts/cliff/plan_age.py [--manifest manifest.csv] [--out-dir DIR]

Reads every clean row of the constant-latency sim-cliff grids (CONSTANT clock, device_name sim-cpu, notes
``exploratory=sim-cliff``; seeds 0-2, the two references each track's grids share): cliff_samples_const0_{esc2,v1},
cliff_lambda_const_{esc2,esc,v1}, cliff_replan_rt{10,15}_esc2, cliff_hold_esc2 and cliff_plan_age_exact_esc2, for the
models jepa_p2 and exact. Groups by model, track, miss policy (the manifest's policy column, e.g. ``fixed/hold``) and
replan_ticks, and tabulates crashed / n by Lambda and S with the age of the oldest plan executed (:func:`plan_age_ms`).
Then, per model, track and miss policy, crashed / n pooled over S 128-512 by plan age (cells with the same call
schedule are the same episodes and count once), with the largest age with no crash and the smallest with every row
crashed. replan_ticks comes from the row's notes (``replan_ticks=<n>``, default 5) or, for grids whose notes do not
carry it, from ``<grid>.keys.json`` beside this script (sweep_key -> grid point, written from ``latmpc.sweep
--dry-run``). Output: plan_age.md and .json beside this script. Pure stdlib.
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
from replan_period import plan_age_ms  # noqa: E402
from sim_cliff import LM, cell, notes_of  # noqa: E402

MODELS = ("jepa_p2", "exact")
S_ALL = (64, 128, 256, 512)
S_POOL = (128, 256, 512)
REFS = {"esc2": ("lem0", "lem1"), "esc": ("lem0", "lem1"), "v1": ("gp0", "gp1")}
SPEED = {"v1": "calibrated 2 m/s references", "esc2": "3 m/s figure-eight", "esc": "7 m/s figure-eight"}
KEY_MAPS = ("cliff_plan_age_exact_esc2.keys.json",)
NEEDS_MAP = ("plan-age-exact",)  # causes whose rows vary replan_ticks without tagging it


def schedule(rt: int, lam: float) -> tuple[int, int]:
    """(call interval, landing delay) in ticks under a constant latency; plan_age_ms is 10 x their sum."""
    lt = math.ceil(lam - 1e-9)
    return rt * max(1, math.ceil(lt / rt)), lt


def load_key_maps() -> tuple[dict, set]:
    """-> (sweep_key -> grid point, the grid hashes the maps cover)."""
    keys, grids = {}, set()
    for name in KEY_MAPS:
        f = HERE / name
        if f.is_file():
            m = json.loads(f.read_text())
            keys.update(m["keys"])
            grids.add(m["grid_hash"])
    return keys, grids


def group_of(r: dict, keys: dict, grids: set = frozenset()):
    """(model, track, miss policy, replan_ticks). A row of a mapped grid whose key the map lacks is an error, not
    the default replan period: the map would no longer describe that grid."""
    n = notes_of(r)
    rt = n.get("replan_ticks")
    if rt is None and n.get("sweep_grid") in grids:
        if n.get("sweep_key") not in keys:
            raise ValueError(f"{r['run_id']}: sweep_key {n.get('sweep_key')} of grid {n.get('sweep_grid')} is not in "
                             f"{', '.join(KEY_MAPS)}; regenerate the map with latmpc.sweep --dry-run")
        rt = keys[n["sweep_key"]]["replan_ticks"]
    if rt is None and n.get("cause") in NEEDS_MAP:
        raise ValueError(f"{r['run_id']}: a {n.get('cause')} row of grid {n.get('sweep_grid')} carries no replan_ticks and "
                         f"no key map covers its grid; regenerate {', '.join(KEY_MAPS)} with latmpc.sweep --dry-run")
    return r["model"], n.get("track"), r["policy"].split("/")[-1], int(rt or 5)


def fmt_cell(c: dict) -> str:
    return f"{c['crashed']}/{c['n']}"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", default=str(LM / "manifest.csv"))
    ap.add_argument("--out-dir", default=str(HERE))
    a = ap.parse_args(argv)
    keys, grids = load_key_maps()
    seen, rows = set(), []
    for r in csv.DictReader(open(a.manifest, newline="")):
        n = notes_of(r)
        if not (r.get("kind") == "episode" and r.get("device") == "sim-cpu" and r.get("model") in MODELS
                and n.get("exploratory") == "sim-cliff" and r.get("clock") == "CONSTANT"
                and (r.get("dirty") or "").lower() != "true" and r.get("seed") in ("0", "1", "2")
                and r.get("ref_id") in REFS.get(n.get("track"), ()) and int(float(r["S"])) in S_ALL):
            continue
        k = n.get("sweep_key") or r["run_id"]
        if k in seen:
            continue
        seen.add(k)
        rows.append(r)
    cells, dup = collections.defaultdict(dict), 0
    for r in rows:
        k = group_of(r, keys, grids) + (round(float(r["lambda"]), 3), int(float(r["S"])))
        if (r["ref_id"], r["seed"]) in cells[k]:
            dup += 1  # the same configuration flown by two grids (e.g. zero latency in the sample and plan-age grids)
            continue
        cells[k][(r["ref_id"], r["seed"])] = r
    cells = {k: list(v.values()) for k, v in cells.items()}
    out = {"exploratory": True, "n_rows": len(rows), "n_same_config_dropped": dup, "groups": {}, "by_age": {}}
    md = ["# Plan age orders the lateness cliff? (exploratory, simulation only)", "",
          "CONSTANT clock charged Lambda x 10 ms, seeds 0-2 on two references per track (6 rows per cell)."
          " Oldest plan = replan interval + landing delay (a plan landing after a boundary pushes the next call to the"
          " following one). crashed / n; surv = survivor geometric-mean position RMSE (m), pooled over S 128-512. The"
          " independent unit is the (reference, seed) pair: six per cell, the same six at every S, so counts pooled over"
          " S or ages are not independent runs. 'every age at or above' is the smallest age from which every tested"
          " older age crashed every run; 'first full' is the first age at which every run crashed.", ""]
    groups = sorted({k[:4] for k in cells})
    for g in groups:
        model, track, pol, rt = g
        lams = sorted({k[4] for k in cells if k[:4] == g})
        md += [f"## {model}, {track} ({SPEED.get(track, '')}), miss policy {pol}, replan_ticks {rt}", "",
               "| Λ | oldest plan (ms) | " + " | ".join(f"S {s}" for s in S_ALL) + " | pooled S 128-512 | surv (m) |",
               "| ---: | ---: | " + " | ".join("---:" for _ in S_ALL) + " | ---: | ---: |"]
        rec = {}
        for lam in lams:
            per_s = {s: cell(cells[g + (lam, s)]) for s in S_ALL if cells.get(g + (lam, s))}
            pooled = cell([r for s in S_POOL for r in cells.get(g + (lam, s), [])])
            age = plan_age_ms(rt, lam)
            rec[str(lam)] = {"plan_age_ms": age, "pooled_128_512": pooled,
                             "per_S": {str(s): c for s, c in per_s.items()}}
            surv = "—" if pooled["surv_geo_m"] is None else f"{pooled['surv_geo_m']:.2f}"
            md.append(f"| {lam:g} | {age} | " + " | ".join(fmt_cell(per_s[s]) if s in per_s else "—" for s in S_ALL)
                      + (f" | {fmt_cell(pooled)} | {surv} |" if pooled["n"] else " | — | — |"))
        out["groups"][f"{model}/{track}/{pol}/rt{rt}"] = rec
        md.append("")
    md += ["## Pooled by oldest plan (S 128-512)", "",
           "Cells with the same call schedule (e.g. replan_ticks 5 and 10 at Λ 6) are identical episodes and count once.",
           ""]
    for mtp in sorted({g[:3] for g in groups}):
        by = collections.defaultdict(dict)  # age -> (schedule, S, ref, seed) -> row
        for k, rs in cells.items():
            if k[:3] != mtp or k[5] not in S_POOL:
                continue
            sched = schedule(k[3], k[4])
            for r in rs:
                by[sum(sched) * 10][(sched, k[5], r["ref_id"], r["seed"])] = r
        ages = sorted(by)
        tab = {age: cell(list(by[age].values())) for age in ages}
        full = [age for age in ages if tab[age]["crashed"] == tab[age]["n"]]
        first_full = min(full) if full else None
        tail = [age for age in ages if all(tab[b]["crashed"] == tab[b]["n"] for b in ages if b >= age)]
        all_from = min(tail) if tail else None
        none = [age for age in ages if tab[age]["crashed"] == 0 and (first_full is None or age < first_full)]
        late = [tab[age] for age in ages if first_full is not None and age >= first_full]
        summ = {"max_age_no_crash_ms": max(none) if none else None, "first_full_crash_ms": first_full,
                "min_age_all_crash_ms": all_from, "max_age_tested_ms": max(ages) if ages else None,
                "from_first_full": {"crashed": sum(c["crashed"] for c in late), "n": sum(c["n"] for c in late),
                                    "run_ids": sorted(i for c in late for i in c["run_ids"])},
                "by_age": {str(age): {"crashed": tab[age]["crashed"], "n": tab[age]["n"],
                                      "run_ids": tab[age]["run_ids"]} for age in ages}}
        out["by_age"]["/".join(mtp)] = summ
        md += [f"**{' / '.join(mtp)}:** " + ", ".join(f"{age} ms {fmt_cell(tab[age])}" for age in ages)
               + f". No crash up to {summ['max_age_no_crash_ms']} ms; first full crash at {summ['first_full_crash_ms']} ms"
               f" ({fmt_cell(summ['from_first_full'])} from there on); every tested age at or above"
               f" {summ['min_age_all_crash_ms']} ms crashed every run (oldest tested {summ['max_age_tested_ms']} ms).", ""]
    rid = sorted(r["run_id"] for r in rows)
    md += ["Run IDs: " + (f"{rid[0]} … {rid[-1]} ({len(rid)} rows)" if rid else "none") + ".", ""]
    out["run_ids_first_last"] = [rid[0], rid[-1]] if rid else []
    od = Path(a.out_dir)
    (od / "plan_age.json").write_text(json.dumps(out, indent=1, sort_keys=True) + "\n")
    (od / "plan_age.md").write_text("\n".join(md))
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
