"""Energy Pareto fronts (L-16b, arm L5).

    python3 -m latmpc.analysis.energy --manifest manifest.csv [--target rmse_pos] [--out dir]

Arm L5 (README §2, descriptive): on the Orin and the GPUs, the joules per second needed for a
target RMSE follow from B, not from the device.

* :func:`points`: one point per configuration cell (envelope CELL_KEYS) with mean ``j_per_s``,
  mean target and mean B over its seeds; rows without ``j_per_s`` are skipped (empty = missing);
* :func:`pareto_front`: indices of the non-dominated points, lower both coordinates better;
* :func:`analyse`: per device, the front in (J/s, target) and in the B-normalised view
  (J/s per unit B, target), plus the per-device median and spread of J/s per unit B (if J/s
  follows from B, these medians agree across devices).

Modelling choices marked ``[assume]`` are this module's, not the plan's. Pure numpy. The CLI only
reads the manifest.

Crashed episodes are not removed here: their RMSE (often tens of metres) enters the means as is. The envelope fit leaves them out and reports a crash table (:func:`latmpc.analysis.envelope.crash_table`); read this module's results next to it.
"""

from __future__ import annotations

import argparse
from typing import Sequence

import numpy as np

from latmpc.analysis.envelope import CELL_KEYS, _f, _jsonable, _n, load_episode_rows
from latmpc.analysis.ranking import DEFAULT_RESULTS, cell_label, read_raw, rows_banner, write_report


def pareto_front(x: Sequence[float], y: Sequence[float]) -> list[int]:
    """Indices of points not dominated by any other (lower x and lower y are better).

    A point is dominated if another has x' <= x and y' <= y with one strict. Exact duplicates
    both stay on the front. Returned sorted by x, then y.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    keep = []
    for i in range(len(x)):
        dom = (x <= x[i]) & (y <= y[i]) & ((x < x[i]) | (y < y[i]))
        if not dom.any():
            keep.append(i)
    return sorted(keep, key=lambda i: (x[i], y[i], i))


def points(raw: Sequence[dict], target: str = "rmse_pos") -> tuple[list, list]:
    """-> ``(points, skipped)``; each point is a dict with device, config, j_per_s, target, B,
    j_per_B, n_seeds and run_ids.

    [assume] A point is a configuration cell averaged over seeds (mean J/s, mean target, mean B),
    not a single episode; ``j_per_B`` = mean J/s / mean B ("J/s per unit B").
    """
    rows, skipped = load_episode_rows(raw, target=target)
    jps = {r.get("run_id", ""): _f(r.get("j_per_s")) for r in raw}
    groups: dict = {}
    for r in rows:
        j = jps.get(r.run_id)
        if j is None or j < 0:
            skipped.append({"run_id": r.run_id, "reason": "missing j_per_s" if j is None
                            else "j_per_s<0"})
            continue
        groups.setdefault((r.device, r.cell), []).append((r, j))
    pts = []
    for (dev, cell), rs in sorted(groups.items()):
        J = float(np.mean([j for _, j in rs]))
        B = float(np.mean([r.B for r, _ in rs]))
        pts.append({"device": dev, "config": cell_label(cell, CELL_KEYS), "j_per_s": J,
                    "target": float(np.mean([r.y for r, _ in rs])), "B": B, "j_per_B": J / B,
                    "n_seeds": len(rs), "run_ids": [r.run_id for r, _ in rs]})
    return pts, skipped


def analyse(source, target: str = "rmse_pos") -> dict:
    raw = read_raw(source)
    pts, skipped = points(raw, target)
    rep = {"target": target, "n_points": len(pts), "skipped_rows": skipped, "devices": {},
           "run_ids": [i for p in pts for i in p["run_ids"]], "notes": []}
    if not pts:
        rep["notes"].append("no episode rows with j_per_s: nothing to plot (J/s comes from "
                            "tegrastats on Jetsons, DESIGN §3.5)")
    for dev in sorted({p["device"] for p in pts}):
        P = [p for p in pts if p["device"] == dev]
        y = [p["target"] for p in P]
        front = pareto_front([p["j_per_s"] for p in P], y)
        nfront = pareto_front([p["j_per_B"] for p in P], y)
        jb = np.array([p["j_per_B"] for p in P])
        rep["devices"][dev] = {
            "points": P, "front": front, "front_B_normalised": nfront,
            "j_per_B_median": float(np.median(jb)),
            # [assume] spread as the coefficient of variation (std / mean, ddof=1)
            "j_per_B_cv": float(np.std(jb, ddof=1) / np.mean(jb)) if len(jb) > 1 and np.mean(jb) > 0
            else None}
    return _jsonable(rep)


def to_markdown(rep: dict) -> str:
    L = [f"# Energy: J/s vs {rep['target']} Pareto fronts per device", "",
         rows_banner(rep["run_ids"]), "",
         f"Configuration points: {rep['n_points']}; skipped rows: {len(rep['skipped_rows'])}."]
    L += [f"- note: {n}" for n in rep["notes"]]
    if rep["devices"]:
        L += ["", "| device | points | front size | median J/s per B | CV J/s per B |",
              "|---|---|---|---|---|"]
        for d, v in rep["devices"].items():
            L.append(f"| {d} | {len(v['points'])} | {len(v['front'])} | "
                     f"{_n(v['j_per_B_median'], 5)} | {_n(v['j_per_B_cv'])} |")
        for d, v in rep["devices"].items():
            L += ["", f"Front on {d} (J/s, {rep['target']}):", "",
                  "| config | J/s | target | B | J/s per B |", "|---|---|---|---|---|"]
            for i in v["front"]:
                p = v["points"][i]
                L.append(f"| {p['config']} | {_n(p['j_per_s'])} | {_n(p['target'], 4)} | "
                         f"{_n(p['B'], 1)} | {_n(p['j_per_B'], 5)} |")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--target", default="rmse_pos")
    ap.add_argument("--out", default=str(DEFAULT_RESULTS / "energy"))
    a = ap.parse_args(argv)
    rep = analyse(a.manifest, a.target)
    rep["manifest"] = str(a.manifest)
    md = to_markdown(rep)
    print(md)
    paths = write_report(a.out, "energy", rep, md, a.manifest)
    print("wrote " + ", ".join(str(p) for p in paths.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
