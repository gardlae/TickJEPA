"""EXPLORATORY (2026-11-25): the crash cliff measured in simulation, with no hardware (CRASH-PREDICTOR-V2.md,
improvements 1b and 3).

    python3 results/exploratory/sim-cliff/sim_cliff.py [--manifest manifest.csv] [--out-dir DIR]

Reads the rows of the exploratory grids configs/exploratory/cliff_*.yaml (device_name sim-cpu, notes
``exploratory=sim-cliff``) and tabulates, per track:

* the sample cause: crashed / n and survivor geometric-mean RMSE by model and fixed S under a CONSTANT clock charged
  zero latency (every plan on time), grids cliff_samples_const0_<track>;
* the deadline cause: crashed / n by S and Lambda under a CONSTANT clock charged Lambda x 10 ms (m = 0 below the
  deadline, 1 above), grid cliff_lambda_const_esc2; the smallest Lambda at which every row of an S crashed and the
  largest at which none did;
* the miss-rate axis: crashed / n by (Lambda, m) and S under REPLAY of bursty synthetic traces, grid cliff_bursty_esc2.

Also a two-cause check that needs no fit: p_either = 1 - (1 - p_sample(S)) (1 - p_deadline(S, Lambda)) is not
computed here; this file reports the measured fractions only. Output: sim_cliff.md and .json beside this script.
Pure stdlib (csv, json, statistics).
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import math
import statistics as st
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
LM = HERE.parents[2]


def notes_of(r: dict) -> dict:
    return dict(t.strip().split("=", 1) for t in (r.get("notes") or "").split(";") if "=" in t)


def geo_mean(xs):
    xs = [x for x in xs if x and x > 0]
    return math.exp(st.mean(map(math.log, xs))) if xs else None


def fnum(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def cell(rows) -> dict:
    cr = sum(notes_of(r).get("crashed") == "1" for r in rows)
    return {"n": len(rows), "crashed": cr, "frac": cr / len(rows) if rows else None,
            "surv_geo_m": geo_mean([fnum(r["rmse_pos"]) for r in rows if notes_of(r).get("crashed") == "0"]),
            "lambda_med": st.median(fnum(r["lambda"]) for r in rows) if rows else None,
            "m_med": st.median(fnum(r["miss_rate"]) for r in rows) if rows else None,
            "run_ids": sorted(r["run_id"] for r in rows)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--manifest", default=str(LM / "manifest.csv"))
    ap.add_argument("--out-dir", default=str(HERE))
    a = ap.parse_args(argv)
    rows = [r for r in csv.DictReader(open(a.manifest, newline=""))
            if r.get("kind") == "episode" and r.get("device") == "sim-cpu"
            and notes_of(r).get("exploratory") == "sim-cliff" and (r.get("dirty") or "").lower() != "true"]
    n_dirty = sum(1 for r in csv.DictReader(open(a.manifest, newline=""))
                  if r.get("device") == "sim-cpu" and (r.get("dirty") or "").lower() == "true")
    out = {"exploratory": True, "n_rows": len(rows), "n_dirty_excluded": n_dirty, "tracks": {}}
    for track in sorted({notes_of(r)["track"] for r in rows}):
        tr = [r for r in rows if notes_of(r)["track"] == track]
        t: dict = {"sample": {}, "deadline": {}, "bursty": {}}
        # sample cause
        g = collections.defaultdict(list)
        for r in tr:
            if notes_of(r).get("cause") == "sample":
                g[(r["model"], int(float(r["S"])))].append(r)
        t["sample"] = {f"{m}.S{S}": cell(v) for (m, S), v in sorted(g.items())}
        # deadline cause (constant Lambda)
        g = collections.defaultdict(list)
        for r in tr:
            if notes_of(r).get("cause") == "deadline":
                g[(int(float(r["S"])), round(fnum(r["lambda"]) or 0.0, 2))].append(r)
        dl = {}
        for (S, lam), v in sorted(g.items()):
            dl.setdefault(str(S), {})[f"{lam:g}"] = cell(v)
        for S, by_lam in dl.items():
            lams = sorted(by_lam, key=float)
            all_crash = [float(l) for l in lams if by_lam[l]["crashed"] == by_lam[l]["n"]]
            none_crash = [float(l) for l in lams if by_lam[l]["crashed"] == 0]
            by_lam["_summary"] = {"largest_lambda_with_no_crash": max(none_crash) if none_crash else None,
                                  "smallest_lambda_with_all_crashed": min(all_crash) if all_crash else None}
        t["deadline"] = dl
        # bursty
        # bursty rows are grouped by the grid's target (Lambda, m) point: the nearest clock entry of
        # configs/exploratory/cliff_bursty_<track>.yaml in (log Lambda, m); the recorded medians are reported beside it
        targets = []
        gy = LM / "configs" / "exploratory" / f"cliff_bursty_{track}.yaml"
        if gy.is_file():
            import yaml
            for e in (yaml.safe_load(gy.read_text()).get("axes") or {}).get("clock") or []:
                targets.append((float(e["set"]["clock.synth.lam"]), float(e["set"]["clock.synth.m"])))
        g = collections.defaultdict(list)
        for r in tr:
            if notes_of(r).get("cause") == "deadline-bursty":
                lam, m = max(fnum(r["lambda"]) or 0.0, 0.05), fnum(r["miss_rate"]) or 0.0
                if targets:
                    tl, tm = min(targets, key=lambda t: (math.log(lam / t[0])) ** 2 + (m - t[1]) ** 2)
                else:
                    tl, tm = round(lam, 1), round(m, 1)
                g[(int(float(r["S"])), tl, tm)].append(r)
        t["bursty"] = {f"S{S}.lam{lam:g}.m{m:g}": {"target_lambda": lam, "target_m": m, **cell(v)}
                       for (S, lam, m), v in sorted(g.items())}
        out["tracks"][track] = t
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=LM, capture_output=True, text=True).stdout.strip()
    out["git_commit"] = commit
    out["manifest_sha256"] = hashlib.sha256(Path(a.manifest).read_bytes()).hexdigest()
    od = Path(a.out_dir)
    od.mkdir(parents=True, exist_ok=True)
    (od / "sim_cliff.json").write_text(json.dumps(out, indent=1))
    L = ["# The crash cliff in simulation (exploratory, no hardware)", "",
         f"{len(rows)} clean-tree rows of configs/exploratory/cliff_*.yaml (device sim-cpu), manifest sha256 "
         f"{out['manifest_sha256'][:12]}, commit {commit[:8]}; {n_dirty} dirty rows excluded. crashed / n; surv = "
         "geometric-mean RMSE (m) of non-crashed rows.", ""]
    for track, t in out["tracks"].items():
        L += [f"## Track {track}", ""]
        if t["sample"]:
            L += ["### Sample cause: CONSTANT clock at zero latency (every plan on time)", "",
                  "| model | S | crashed/n | surv (m) |", "| --- | ---: | ---: | ---: |"]
            for k, c in t["sample"].items():
                m, S = k.split(".S")
                L.append(f"| {m} | {S} | {c['crashed']}/{c['n']} | {c['surv_geo_m']:.2f} |" if c["surv_geo_m"]
                         else f"| {m} | {S} | {c['crashed']}/{c['n']} | — |")
            L.append("")
        if t["deadline"]:
            lams = sorted({l for S in t["deadline"].values() for l in S if l != "_summary"}, key=float)
            L += ["### Deadline cause: CONSTANT clock at Λ × 10 ms, jepa_p2 (m = 0 below Λ = 1, 1 above)", "",
                  "| S | " + " | ".join(f"Λ {l}" for l in lams) + " | no crash up to | all crash from |",
                  "| ---: | " + " | ".join("---:" for _ in lams) + " | ---: | ---: |"]
            for S, by_lam in t["deadline"].items():
                s = by_lam["_summary"]
                L.append(f"| {S} | " + " | ".join(f"{by_lam[l]['crashed']}/{by_lam[l]['n']}" if l in by_lam else "—" for l in lams)
                         + f" | {s['largest_lambda_with_no_crash']} | {s['smallest_lambda_with_all_crashed']} |")
            L += ["", "Survivor RMSE (m) by S and Λ:", "",
                  "| S | " + " | ".join(f"Λ {l}" for l in lams) + " |", "| ---: | " + " | ".join("---:" for _ in lams) + " |"]
            for S, by_lam in t["deadline"].items():
                L.append(f"| {S} | " + " | ".join((f"{by_lam[l]['surv_geo_m']:.2f}" if l in by_lam and by_lam[l]["surv_geo_m"] else "—") for l in lams) + " |")
            L.append("")
        if t["bursty"]:
            L += ["### Miss-rate axis: REPLAY of bursty synthetic traces, jepa_p2 (rows grouped by the grid's target point; "
                  "recorded medians beside it)", "",
                  "| S | target Λ | target m | Λ, m recorded | crashed/n | surv (m) |", "| ---: | ---: | ---: | --- | ---: | ---: |"]
            for k, c in t["bursty"].items():
                S = k.split(".")[0][1:]
                L.append(f"| {S} | {c['target_lambda']:g} | {c['target_m']:g} | {c['lambda_med']:.2f}, {c['m_med']:.2f} | {c['crashed']}/{c['n']} | "
                         + (f"{c['surv_geo_m']:.2f}" if c["surv_geo_m"] else "—") + " |")
            L.append("")
    L += ["Exploratory: simulated clocks on any CPU; no device timing enters these rows. They measure the planner's own "
          "cliff (too few samples) and the lateness cliff (plans arriving Λ deadlines late) separately."]
    (od / "sim_cliff.md").write_text("\n".join(L) + "\n")
    print("\n".join(L))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
