"""G4 gate (L-28): every confirmatory row is in and the run-analyst checks are clean.

    python3 -m latmpc.analysis.g4 [--manifest manifest.csv] [--out results]     # -> results/g4.{md,json}

Reading of L-28 for the final week (``collaboration/FINAL-WEEK.md``; WORKPLAN pick-order line 2026-11-23 23:00):
G4 = every *confirmatory* row in and run-analyst clean, not the old v1 sweep grid. L-15 (the v1 sweep) was partly run
by hand under D-057 (the Orin sweep grids; sweep_pi5 on Nov 21); its cloud grids were not run after G3 = escalate
(D-059). The gated stages are the ones actually defined:

* ``v1 pilot``: ``prereg.stage_grids("pilot", GRID_JOBS)`` plus the three REPLAY grids of units with LIVE rows
  (the set ``prereg.coverage(.., "pilot")`` reports);
* ``A4``: ``prereg.ESC_GRID_JOBS``; ``A5``: ``prereg.ESC2_GRID_JOBS``;
* ``A6``: the laptop grids of ``sealed_any.A6_GRIDS`` and ``sealed_any.ESC2_A6_GRIDS`` (``pilot_laptop_*``,
  ``esc2_pilot_laptop_*``). ``esc2_pilot_rtx5080`` is registered in ``ESC2_A6_GRIDS`` but is an A7 grid (its 5080
  rows are exploratory because the clocks were scaling, PREREG.md section 10, A7's 5080 dated line), so it is
  listed with A7 ``[reading]``.

The v1 sweep stage (``prereg.GRIDS`` ``sweep_*``, ``replay_rtx5080``, ``replay_lenovo_cpu``) is reported per grid
(complete / partial / not run) with what PREREG section 8's cut order says about each missing grid, but it is not
part of the pass rule ``[reading]``. A7 / A7-R grids (PREREG section 10, ``### A7``, moved from its draft on
2026-11-27 after every flight was scored) are listed with their key completeness but not gated: A7 is scored per cell
against committed replay predictions (``replay_vs_live.py``), not by coverage, and its grids are not key-complete by
design (the straddle stopped at 24 of 36, the withdrawn R6 and the unflown R6' have no row, R3 shares two keys with
R3a). FINAL-WEEK.md:104 put the move before G4; this is the rerun after it.

Per grid: expected run keys from the frozen grid file (``sweep.load_grid``; its hash must equal the frozen hash,
else "hash mismatch"), present confirmatory keys (``sweep_key=`` in notes; a sweep grid also counts its pilot's
rows, as ``prereg.coverage`` does), missing, extra and duplicate keys, dirty rows excluded and rows set aside by
D-067 (``sealed_any.outside_protocol_ids``). Run-analyst checks on the confirmatory rows: missing (ref, seed) pairs
per cell, impossible metrics, and a variance flag (CV of ``rmse_pos`` over non-crashed rows per cell).

Mechanical verdict: PASS if every gated grid is key-complete, its file hash matches, no confirmatory row has an
impossible metric and no dirty confirmatory row is unexplained (a dirty row is explained when a clean confirmatory
row has its key ``[reading]``); otherwise FAIL with the reasons. Duplicates and the variance flag are reported,
never part of the rule. The CLI reads the manifest and never writes to it.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Mapping, Sequence

from latmpc import crash as _crash
from latmpc import manifest as _manifest
from latmpc.analysis import prereg as P

EXPERIMENT_DIR = _manifest.EXPERIMENT_DIR
PREREG_DIR = EXPERIMENT_DIR / "configs" / "prereg"

CV_FLAG = 0.5            # [assume] per-cell CV of rmse_pos (non-crashed rows) above this is flagged; flag only
CV_MIN_N = 3             # [assume] a cell needs at least this many non-crashed rows for a CV
SHOW = 5                 # first few keys / cells shown in the markdown
NOT_TRIGGERED = "L-15 partly run (D-057); cloud grids not run after G3 = escalate (D-059)"

# PREREG section 8 "Cut order" and "Never cut", per v1 sweep-stage grid (quoted, not computed).
CUT_RULE = {
    "sweep_orin_gpu_15w": "cut 1",
    "sweep_orin_precision": "cut 2 (L6 not run)",
    "sweep_synth": "cut 4",
    "sweep_orin_gpu": "never cut for seeds 0-2; seeds 3-4 are cut 6 (trailing chunks of its frozen plan)",
    "sweep_orin_cpu": "never cut",
    "sweep_cloud_live": "never cut",
    "sweep_pi5": "never cut",
    "sweep_l3_orin_gpu": "never cut (A1 sweep, the only L3 test)",
    "sweep_l3_cloud_live": "never cut (A1 sweep, the only L3 test)",
    "replay_rtx5080": ("no cut removes the grid: cut 5 reduces its CONSTANT and QUANTILE cells to a key-random "
                       "subset; its REPLAY cells are neither in the cut order nor on the never-cut list"),
    "replay_lenovo_cpu": ("no cut removes the grid: cut 5 reduces its CONSTANT and QUANTILE cells to a key-random "
                          "subset; its REPLAY cells are neither in the cut order nor on the never-cut list"),
}

READINGS = [
    "[reading] G4 gates the confirmatory stages actually defined (v1 pilot, A4, A5, A6), not the v1 sweep grid "
    "(FINAL-WEEK.md; WORKPLAN 2026-11-23 23:00). The v1 sweep-stage table is reported but not in the pass rule.",
    "[reading] A7 (PREREG section 10, '### A7', drafted 2026-11-25 and moved in on 2026-11-27 after every flight "
    "was scored) is reported, not gated: its rows are scored per cell against replay predictions committed before "
    "each flight (replay_vs_live.py), and its grids are not key-complete by design (the straddle stopped at 24 of 36 "
    "as designed, the withdrawn R6 and the unflown R6' have no row, R3 shares two keys with R3a). esc2_pilot_rtx5080 "
    "is in sealed_any.ESC2_A6_GRIDS but is an A7 grid; its rows are exploratory because the clocks were scaling "
    "(A7's 5080 dated line). FINAL-WEEK.md:104 put the move before G4; this is the rerun after it.",
    "[reading] A dirty confirmatory row is explained when a clean confirmatory row carries its key (the key was "
    "re-flown); otherwise it is unexplained and fails G4.",
    "[reading] Rows set aside by D-067 (results/prereg/a6_outside_protocol.json) are not counted as present and "
    "not counted as duplicates; they are reported.",
    "[reading] A missing rmse_pos or wall_s on a confirmatory episode row counts as an impossible metric.",
    "[assume] Variance flag: CV of rmse_pos over the non-crashed rows of a cell > CV_FLAG = 0.5 with n >= 3; "
    "flag only, never part of the rule.",
    "prereg.confirmatory() on this commit has no first-row-per-key rule (CURRENT.md: not on main); duplicate keys "
    "are reported and every confirmatory row is still scored as before.",
]


# --------------------------------------------------------------------------- grid specs

@dataclass
class GridSpec:
    name: str
    stage: str                       # "v1 pilot", "A4", "A5", "A6", "v1 sweep", "A7 (reported, not gated)"
    hash: str                        # frozen hash (sweep_grid=)
    jobs: int | None                 # registered job count
    expected: dict | None = None     # run key -> (cell, (ref, seed)); None = unavailable
    file_hash: str | None = None     # hash of the grid file as loaded now
    note: str = ""                   # why expected keys are unavailable, or a hash mismatch
    pilot: str | None = None         # a sweep grid's pilot (its keys count towards the sweep)
    pilot_hash: str | None = None


def _cell_pair(ids: Sequence) -> tuple:
    d = dict(ids)
    cell = tuple((a, i) for a, i in ids if a not in ("ref", "seed"))
    return cell, (d.get("ref", ""), d.get("seed", ""))


def load_spec(name: str, stage: str, frozen_hash: str, jobs: int | None, prereg_dir: Path = PREREG_DIR,
              loader: Callable | None = None) -> GridSpec:
    """A spec from the frozen grid file ``<prereg_dir>/<name>.yaml`` via :func:`latmpc.sweep.load_grid`. A missing
    file or trace leaves ``expected`` None with the reason; a hash other than the frozen one is noted."""
    spec = GridSpec(name, stage, frozen_hash, jobs)
    path = Path(prereg_dir) / f"{name}.yaml"
    if loader is None:
        from latmpc import sweep   # torch via the loop; only the CLI and the smoke test need it
        loader = sweep.load_grid
    try:
        g = loader(path)
    except FileNotFoundError as e:
        spec.note = ("expected keys unavailable (trace missing)" if "trace" in str(e)
                     else f"expected keys unavailable (file missing: {path.name})")
        return spec
    spec.file_hash = g.hash
    if g.hash != frozen_hash:
        spec.note = f"hash mismatch (file {g.hash}, frozen {frozen_hash})"
    spec.expected = {j.key: _cell_pair(j.ids) for j in g.jobs}
    return spec


def gated_names() -> list[tuple[str, str, str, int]]:
    """(name, stage, frozen hash, jobs) of every gated grid."""
    from latmpc.analysis import sealed_any as SA
    inv = {n: h for h, n in {**P.GRIDS, **P.ESC_GRIDS, **P.ESC2_GRIDS}.items()}
    v1 = list(P.stage_grids("pilot", tuple(P.GRID_JOBS)))
    v1 += [g for g in P.REPLAY_GRIDS if g not in ("replay_rtx5080", "replay_lenovo_cpu")]
    out = [(n, "v1 pilot", inv[n], P.GRID_JOBS[n]) for n in v1]
    out += [(n, "A4", inv[n], j) for n, j in P.ESC_GRID_JOBS.items()]
    out += [(n, "A5", inv[n], j) for n, j in P.ESC2_GRID_JOBS.items()]
    a6 = {**SA.A6_GRIDS, **SA.ESC2_A6_GRIDS}
    out += [(n, "A6", h, SA.A6_GRID_JOBS[n]) for h, n in a6.items() if "laptop" in n]
    return out


def sweep_names() -> list[tuple[str, str, int]]:
    inv = {n: h for h, n in P.GRIDS.items()}
    names = [n for n in P.GRID_JOBS if n.startswith("sweep_")] + ["replay_rtx5080", "replay_lenovo_cpu"]
    return [(n, inv[n], P.GRID_JOBS[n]) for n in names]


def exploratory_specs(prereg_dir: Path = PREREG_DIR, loader: Callable | None = None) -> list[GridSpec]:
    """Specs of :func:`exploratory_names`; the frozen hash is the file's own (its PREREG section 10 hash row equals it,
    checked by tests/test_prereg_configs.py)."""
    out = []
    for n, h in exploratory_names(prereg_dir):
        s = load_spec(n, "A7 (reported, not gated)", h, None, prereg_dir, loader)
        s.jobs = len(s.expected) if s.expected is not None else None
        out.append(s)
    return out


def exploratory_names(prereg_dir: Path = PREREG_DIR) -> list[tuple[str, str]]:
    """(name, hash) of the A7 / A7-R grid files (esc2_cliff_*, esc2_r*_*) and esc2_pilot_rtx5080."""
    import yaml
    from latmpc.config import config_hash
    from latmpc.analysis import sealed_any as SA
    out = [(n, h) for h, n in SA.ESC2_A6_GRIDS.items() if "laptop" not in n]
    files = sorted(Path(prereg_dir).glob("esc2_cliff_*.yaml")) + sorted(Path(prereg_dir).glob("esc2_r[0-9]*_*.yaml"))
    out += [(f.stem, config_hash(yaml.safe_load(f.read_text()))) for f in files]
    return out


# --------------------------------------------------------------------------- rows

def _is_dirty(r: Mapping) -> bool:
    return (r.get("dirty") or "").strip().lower() == "true"


def select(raw: Sequence[Mapping], name: str, h: str) -> tuple[list[dict], list[dict]]:
    """PREREG section 1 rows of one grid -> (clean rows, dirty rows). Grids that ``prereg.grid_of`` knows go through
    :func:`prereg.confirmatory`; others (A6, A7) use the same rule keyed by the hash (``grid_of`` does not know them)."""
    known = P.GRIDS.get(h) or P.ESC_GRIDS.get(h) or P.ESC2_GRIDS.get(h)
    if known:
        kept, excl = P.confirmatory(raw, [known])
        # The gate counts every clean row of the grid itself: a later row of a key that the scorer sets aside as a
        # re-fly (first row per key, D-068) is a duplicate or a D-067 set-aside row here, reported, never dirty.
        ids = {r["run_id"] for r in kept} | {e["run_id"] for e in excl if e["reason"].startswith("re-fly")}
        dirty_ids = {e["run_id"] for e in excl if e["reason"] == "dirty=true"}
        keep = [dict(r) for r in raw if r.get("run_id", "") in ids and P.notes_of(r).get("sweep_grid") == h]
        dirty = [dict(r) for r in raw if r.get("run_id", "") in dirty_ids and P.notes_of(r).get("sweep_grid") == h]
        return keep, dirty
    keep, dirty = [], []
    for r in raw:
        if r.get("kind") != "episode" or "prereg=v1" not in (r.get("notes") or ""):
            continue
        if P.notes_of(r).get("sweep_grid", "") != h:
            continue
        (dirty if _is_dirty(r) else keep).append(dict(r))
    return keep, dirty


def key_of(r: Mapping) -> str:
    return P.notes_of(r).get("sweep_key", "")


def _num(v):
    s = (v or "").strip() if isinstance(v, str) else v
    if s in ("", None):
        return None
    try:
        return float(s)
    except (TypeError, ValueError):
        return float("nan")


NONNEG = ("rmse_pos", "rmse_att", "wall_s", "lambda", "B", "p50", "p95", "p99", "j_per_s", "S", "U")
REQUIRED = ("rmse_pos", "wall_s")


def impossible(r: Mapping) -> list[str]:
    """Reasons a row's metrics are impossible: non-numeric / NaN / inf, negative where it cannot be, miss_rate
    outside [0, 1], a missing required metric."""
    out = []
    for k in NONNEG + ("miss_rate",):
        v = _num(r.get(k))
        if v is None:
            if k in REQUIRED:
                out.append(f"{k} missing")
            continue
        if not math.isfinite(v):
            out.append(f"{k}={r.get(k)}")
        elif k in NONNEG and v < 0:
            out.append(f"{k}<0")
        elif k == "miss_rate" and not 0.0 <= v <= 1.0:
            out.append("miss_rate outside [0,1]")
    return out


def _row_cell(r: Mapping) -> tuple:
    return tuple((k, r.get(k, "")) for k in ("device", "device_mode", "model", "policy", "clock", "contention",
                                               "S", "U"))


def _span(rows: Sequence[Mapping]) -> dict:
    ids = sorted(r.get("run_id", "") for r in rows)
    commits = sorted({(r.get("git_commit") or "")[:8] for r in rows})
    return {"n": len(ids), "first": ids[0] if ids else "", "last": ids[-1] if ids else "", "commits": commits}


# --------------------------------------------------------------------------- per-grid check

def check_grid(spec: GridSpec, raw: Sequence[Mapping], set_aside: set = frozenset()) -> dict:
    rows, dirty = select(raw, spec.name, spec.hash)
    prow, pdirty = (select(raw, spec.pilot, spec.pilot_hash) if spec.pilot else ([], []))
    aside = [r for r in rows + prow if r.get("run_id", "") in set_aside]
    rows = [r for r in rows if r.get("run_id", "") not in set_aside]
    prow = [r for r in prow if r.get("run_id", "") not in set_aside]
    no_key = [r.get("run_id", "") for r in rows if not key_of(r)]
    exp = spec.expected
    if exp is not None:
        counted = rows + [r for r in prow if key_of(r) in exp]
    else:
        counted = rows
    by_key: dict = {}
    for r in counted:
        if key_of(r):
            by_key.setdefault(key_of(r), []).append(r)
    present = set(by_key)
    dups = {k: [r["run_id"] for r in v] for k, v in by_key.items() if len(v) > 1}
    clean_keys = present
    dirty_all = dirty + ([r for r in pdirty if exp is not None and key_of(r) in exp])
    dirty_unexpl = [r.get("run_id", "") for r in dirty_all if key_of(r) not in clean_keys]
    bad = {r["run_id"]: impossible(r) for r in counted if impossible(r)}

    out = {"name": spec.name, "stage": spec.stage, "hash": spec.hash, "file_hash": spec.file_hash,
           "jobs": spec.jobs, "note": spec.note, "pilot": spec.pilot,
           "rows": _span(rows), "pilot_rows_counted": len(counted) - len(rows),
           "present_keys": len(present), "duplicates": dups, "dirty": [r.get("run_id", "") for r in dirty_all],
           "dirty_unexplained": dirty_unexpl, "set_aside": sorted(r.get("run_id", "") for r in aside),
           "no_key_rows": no_key, "impossible": bad}
    if exp is not None:
        missing = sorted(set(exp) - present)
        extra = sorted({key_of(r) for r in rows if key_of(r)} - set(exp))
        out.update(expected_keys=len(exp), missing=missing, extra=extra)
        cells: dict = {}
        for k, (cell, pair) in exp.items():
            cells.setdefault(cell, {"want": set(), "have": set()})["want"].add(pair)
            if k in present:
                cells[cell]["have"].add(pair)
        cell_of = {k: exp[k][0] for k in present if k in exp}
        out["present_keys"] = len(present & set(exp))      # extra keys are listed, not counted as present
        out["missing_pairs"] = [{"cell": dict(c), "missing": sorted(map(list, v["want"] - v["have"]))}
                                for c, v in sorted(cells.items(), key=lambda kv: str(kv[0]))
                                if v["want"] - v["have"]]
        out["complete"] = not missing and not spec.note.startswith("hash mismatch")
    else:
        out.update(expected_keys=None, missing=None, extra=None)
        cells = {}
        for r in counted:
            cells.setdefault(_row_cell(r), set()).add((r.get("ref_id", ""), str(r.get("seed", ""))))
        union = set().union(*cells.values()) if cells else set()
        out["missing_pairs"] = [{"cell": dict(c), "missing": sorted(map(list, union - v))}
                                for c, v in sorted(cells.items(), key=lambda kv: str(kv[0])) if union - v]
        cell_of = {key_of(r): _row_cell(r) for r in counted}
        out["complete"] = bool(spec.jobs) and len(present) >= spec.jobs and not out["missing_pairs"]
        out["note"] = (spec.note + "; " if spec.note else "") + f"fallback: {len(present)} keys vs {spec.jobs} jobs"
    out["variance"] = variance(counted, lambda r: cell_of.get(key_of(r), _row_cell(r)))
    out["slow_plant"] = slow_plant(counted)
    out["slow_plant_set_aside"] = slow_plant(aside)
    return out


def wall_sim(r: Mapping) -> tuple[float | None, str]:
    """Wall per simulated second of a LIVE row: ``sealed_any.wall_per_sim`` (loop_unix1 - loop_unix0) when the notes
    have it, else wall_s / sweep_T_s (includes process start-up, so it reads high). -> (value, source)."""
    from latmpc.analysis import sealed_any as SA
    if r.get("clock") != "LIVE":
        return None, ""
    w = SA.wall_per_sim(r)
    if w is not None:
        return w, "loop"
    ws, ts = _num(r.get("wall_s")), _num(P.notes_of(r).get("sweep_T_s"))
    if ws is None or not ts or not math.isfinite(ws):
        return None, ""
    return ws / ts, "wall_s"


def slow_plant(rows: Sequence[Mapping]) -> list[dict]:
    """LIVE rows above sealed_any.WALL_SIM_MAX wall per simulated second (D-064); report only."""
    from latmpc.analysis import sealed_any as SA
    out = []
    for r in rows:
        w, src = wall_sim(r)
        if w is not None and w > SA.WALL_SIM_MAX:
            out.append({"run_id": r.get("run_id", ""), "wall_per_sim": round(w, 3), "source": src})
    return out


def variance(rows: Sequence[Mapping], cell_fn: Callable) -> list[dict]:
    """Per-cell CV of rmse_pos over non-crashed rows (n >= CV_MIN_N), sorted by CV, flagged above CV_FLAG."""
    groups: dict = {}
    for r in rows:
        crashed, _, _ = _crash.row_status(r)
        v = _num(r.get("rmse_pos"))
        if crashed is False and v is not None and math.isfinite(v):
            groups.setdefault(cell_fn(r), []).append(v)
    out = []
    for c, vs in groups.items():
        if len(vs) < CV_MIN_N:
            continue
        m = statistics.fmean(vs)
        cv = statistics.stdev(vs) / m if m > 0 else float("inf")
        out.append({"cell": dict(c), "n": len(vs), "mean": m, "cv": cv, "flag": cv > CV_FLAG})
    return sorted(out, key=lambda d: -d["cv"])


def sweep_status(g: Mapping) -> str:
    if g["complete"]:
        return "complete"
    if g["present_keys"] and not g["rows"]["n"]:
        return "partial (pilot keys only)"
    return "partial" if g["present_keys"] else "not run"


# --------------------------------------------------------------------------- evaluation

def evaluate(raw: Sequence[Mapping], gated: Sequence[GridSpec], sweep: Sequence[GridSpec] = (),
             exploratory: Sequence[tuple[str, str]] = (), set_aside: set = frozenset()) -> dict:
    g = [check_grid(s, raw, set_aside) for s in gated]
    sw = []
    for s in sweep:
        c = check_grid(s, raw, set_aside)
        c["status"] = sweep_status(c)
        c["reason"] = "" if c["status"] == "complete" else NOT_TRIGGERED
        c["cut_rule"] = CUT_RULE.get(s.name, "not in section 8")
        sw.append(c)
    ex = [check_grid(s, raw, set_aside) for s in exploratory]
    known = {s.hash for s in list(gated) + list(sweep) + list(exploratory)}
    known |= {s.pilot_hash for s in sweep if s.pilot_hash}
    other = [r for r in raw if r.get("kind") == "episode" and P.notes_of(r).get("sweep_grid", "")
             and P.notes_of(r)["sweep_grid"] not in known]
    reasons = []
    for c in g:
        if c["note"].startswith("hash mismatch"):
            reasons.append(f"{c['name']}: {c['note']}")
        if c["missing"] is None:     # frozen file or trace missing: completeness cannot be checked, so G4 fails
            reasons.append(f"{c['name']}: {c['note']}")
        elif c["missing"]:
            reasons.append(f"{c['name']}: {len(c['missing'])} of {c['expected_keys']} keys missing")
        if c["impossible"]:
            reasons.append(f"{c['name']}: {len(c['impossible'])} rows with impossible metrics")
        if c["dirty_unexplained"]:
            reasons.append(f"{c['name']}: {len(c['dirty_unexplained'])} unexplained dirty rows")
        if c["no_key_rows"]:
            reasons.append(f"{c['name']}: {len(c['no_key_rows'])} confirmatory rows without sweep_key")
    return {"verdict": "PASS" if not reasons else "FAIL", "reasons": reasons, "gated": g, "sweep": sw,
            "exploratory": ex, "other_rows": {"n": len(other), "dirty": sum(_is_dirty(r) for r in other)},
            "readings": READINGS, "cv_flag": CV_FLAG, "cv_min_n": CV_MIN_N}


def default_specs(prereg_dir: Path = PREREG_DIR, loader: Callable | None = None) -> tuple[list, list]:
    gated = [load_spec(n, st, h, j, prereg_dir, loader) for n, st, h, j in gated_names()]
    inv = {n: h for h, n in P.GRIDS.items()}
    sweep = []
    for n, h, j in sweep_names():
        s = load_spec(n, "v1 sweep", h, j, prereg_dir, loader)
        pilot = n.replace("sweep_", "pilot_", 1)
        if n.startswith("sweep_") and pilot in P.GRID_JOBS:
            s.pilot, s.pilot_hash = pilot, inv[pilot]
        sweep.append(s)
    return gated, sweep


# --------------------------------------------------------------------------- report

def _keys(ks, n=SHOW) -> str:
    ks = list(ks or [])
    return ", ".join(ks[:n]) + (f", ... (+{len(ks) - n})" if len(ks) > n else "")


def _grid_line(c: Mapping) -> str:
    sp = c["rows"]
    rng = f"{sp['first']} .. {sp['last']}" if sp["n"] else "none"
    exp = "n/a" if c["expected_keys"] is None else c["expected_keys"]
    miss = "n/a" if c["missing"] is None else len(c["missing"])
    extra = "n/a" if c["extra"] is None else len(c["extra"])
    pil = f" (+{c['pilot_rows_counted']} pilot)" if c.get("pilot_rows_counted") else ""
    return (f"| {c['name']} | `{c['hash']}` | {c['jobs']} | {exp} | {c['present_keys']}{pil} | {miss} | {extra} | "
            f"{len(c['duplicates'])} | {len(c['dirty'])} | {len(c['set_aside'])} | {len(c['impossible'])} | "
            f"{sp['n']}: {rng} | {', '.join(sp['commits'][:3])}{' ...' if len(sp['commits']) > 3 else ''} |")


HEAD = ("| Grid | Frozen hash | Jobs | Expected keys | Present keys | Missing | Extra | Dup keys | Dirty | Set aside | "
        "Impossible | Rows: run IDs | Commits |")
SEP = "|" + " --- |" * 13


def to_markdown(res: Mapping, meta: Mapping) -> str:
    L = ["# G4 (L-28): every confirmatory row in, run-analyst clean", "",
         f"Generated by `python3 -m latmpc.analysis.g4` at {meta['generated']} on commit `{meta['git_commit']}` "
         f"(tree dirty: {meta['git_dirty']}). Manifest `{meta['manifest']}`: {meta['manifest_rows']} rows, sha256 "
         f"`{meta['manifest_sha256']}`, last committed {meta['manifest_commit']}. Mechanical (D-033): applies at "
         "once with a 48 h overrule window.", "",
         f"## Verdict: **G4 = {res['verdict']}**", ""]
    if res["reasons"]:
        L += [f"- {x}" for x in res["reasons"]] + [""]
    nc = [c for c in res["sweep"] if c["status"] != "complete" and c["cut_rule"].startswith("never cut")]
    if nc:
        L += [", ".join(f"{c['name']} ({c['present_keys']}/{c['jobs']})" for c in nc)
              + (" is" if len(nc) == 1 else " are") + " incomplete and on PREREG section 8's never-cut list, so no "
              "cut rule resolves them; they are outside this G4 by the reading below, which the user can overrule "
              "within 48 h.", ""]
    else:
        L += ["Every gated grid (v1 pilot, A4, A5, A6) is key-complete against its frozen grid file, the file hashes "
              "match, no confirmatory row has an impossible metric and there is no unexplained dirty row.", ""]
    L += ["Rule: PASS if every gated grid is key-complete (expected run keys of `sweep.load_grid` on the frozen "
          "file, hash equal to the frozen hash), with no impossible metric and no unexplained dirty confirmatory "
          "row; otherwise FAIL. Duplicates and the variance flag are reported only. The v1 sweep-stage table "
          "below is not part of the rule.", "", "## Readings", ""]
    L += [f"- {x}" for x in res["readings"]] + [""]
    for stage in ("v1 pilot", "A4", "A5", "A6"):
        gs = [c for c in res["gated"] if c["stage"] == stage]
        L += [f"## Gated: {stage}", "", HEAD, SEP] + [_grid_line(c) for c in gs] + [""]
        for c in gs:
            if c["note"]:
                L.append(f"- {c['name']}: {c['note']}.")
            if c["missing"]:
                L.append(f"- {c['name']} missing keys: {_keys(c['missing'])}.")
            if c["extra"]:
                L.append(f"- {c['name']} extra keys (not in the grid file): {_keys(c['extra'])}.")
            if c["duplicates"]:
                ex = next(iter(c["duplicates"].items()))
                L.append(f"- {c['name']}: {len(c['duplicates'])} keys with more than one confirmatory row "
                         f"(e.g. `{ex[0]}`: {', '.join(ex[1])}); reported, scoring unchanged.")
            if c["set_aside"]:
                L.append(f"- {c['name']}: {len(c['set_aside'])} rows set aside by D-067 "
                         f"({c['set_aside'][0]} .. {c['set_aside'][-1]}), not counted.")
            if c["dirty"]:
                L.append(f"- {c['name']}: {len(c['dirty'])} dirty rows excluded, "
                         f"{len(c['dirty_unexplained'])} unexplained: {_keys(c['dirty_unexplained'])}.")
            for rid, why in list(c["impossible"].items())[:SHOW]:
                L.append(f"- {c['name']} impossible: {rid}: {', '.join(why)}.")
        L.append("")
    L += ["## Run-analyst checks (gated grids)", ""]
    mp = [(c["name"], m) for c in res["gated"] for m in c["missing_pairs"]]
    L.append(f"- Missing (ref, seed) pairs per cell: {len(mp)} cells short." if mp else
             "- Missing seeds: every cell of every gated grid has its full (ref, seed) set.")
    for n, m in mp[:SHOW]:
        L.append(f"  - {n} {m['cell']}: missing {m['missing'][:SHOW]}")
    nd = sum(len(c["dirty"]) for c in res["gated"])
    L.append(f"- Dirty-tree confirmatory rows: {nd} "
             f"({sum(len(c['dirty_unexplained']) for c in res['gated'])} unexplained).")
    ni = sum(len(c["impossible"]) for c in res["gated"])
    L.append(f"- Impossible metrics (NaN/inf, negative rmse/wall_s/lambda/B/latency, miss_rate outside [0,1], "
             f"missing rmse_pos or wall_s): {ni} rows.")
    from latmpc.analysis import sealed_any as SA
    sl = [(c["name"], c["stage"], x) for c in res["gated"] for x in c["slow_plant"]]
    by: dict = {}
    for n, st, x in sl:
        b = by.setdefault((st, n), [])
        b.append(x["wall_per_sim"])
    L.append(f"- Slow plant (report only, D-064): counted LIVE rows above WALL_SIM_MAX = {SA.WALL_SIM_MAX} wall s per "
             f"simulated s: {len(sl)}" + (": " + "; ".join(f"{n} ({st}) {len(v)} rows, {min(v):.2f}-{max(v):.2f}"
                                                         for (st, n), v in sorted(by.items())) if sl else "") + ".")
    later = [n for (st, n) in by if st != "v1 pilot"]
    L.append("  - v1 Orin rows ran the torch plant at about 2 wall s per simulated s and are kept as recorded per "
             "D-064. Counted A4/A5/A6 rows above the limit: " + (", ".join(later) if later else "none") + ".")
    asl = [(c["name"], x) for c in res["gated"] for x in c["slow_plant_set_aside"]]
    if asl:
        L.append(f"  - Set-aside (D-067) rows above the limit: {len(asl)} ("
                 + ", ".join(f"{x['run_id']} {x['wall_per_sim']}" for _, x in asl[:SHOW]) + ").")
    L.append("  - Source: notes loop_unix1 - loop_unix0 where present (sealed_any.wall_per_sim), else wall_s / "
             "sweep_T_s, which includes process start-up and reads high.")
    var = sorted(((c["name"], v) for c in res["gated"] for v in c["variance"]), key=lambda x: -x[1]["cv"])
    nf = sum(v["flag"] for _, v in var)
    L.append(f"- Variance [assume] CV_FLAG = {res['cv_flag']} (n >= {res['cv_min_n']} non-crashed rows): {nf} of "
             f"{len(var)} cells flagged (flag only). Top cells:")
    for n, v in var[:SHOW]:
        L.append(f"  - {n} {v['cell']}: CV {v['cv']:.2f}, n {v['n']}, mean rmse_pos {v['mean']:.3f} m"
                 f"{' (flag)' if v['flag'] else ''}")
    L += ["", "## v1 sweep stage (reported, not gated)", "",
          "A sweep grid counts its pilot's keys (pilot keys are not run twice). Status is mechanical; the reason "
          "for a missing grid: L-15 was partly run by hand (D-057) and its cloud grids were not run after G3 = escalate "
          "(D-059); the cut column quotes PREREG section 8 so the "
          "user can overrule the reading that these grids are outside G4.", "",
          "| Grid | Frozen hash | Jobs | Present keys | Missing | Status | Reason | PREREG section 8 | Rows: run IDs |",
          "|" + " --- |" * 9]
    for c in res["sweep"]:
        sp = c["rows"]
        rng = f"{sp['n']}: {sp['first']} .. {sp['last']}" if sp["n"] else "0"
        miss = "n/a" if c["missing"] is None else len(c["missing"])
        pil = f" (+{c['pilot_rows_counted']} pilot)" if c.get("pilot_rows_counted") else ""
        L.append(f"| {c['name']} | `{c['hash']}` | {c['jobs']} | {c['present_keys']}{pil} | {miss} | {c['status']} | "
                 f"{c['reason'] or '-'} | {c['cut_rule']} | {rng} |")
    sw_notes = [c for c in res["sweep"] if c["note"] or c["impossible"] or c["dirty"] or c["duplicates"]]
    for c in sw_notes:
        L.append(f"- {c['name']}: note '{c['note']}'; dirty {len(c['dirty'])}; impossible {len(c['impossible'])}; "
                 f"dup keys {len(c['duplicates'])}.")
    L += ["", "## Reported, not gated: A7 / A7-R (PREREG section 10, `### A7`, in since 2026-11-27)", "",
          "A7 was a draft amendment (configs/PREREG-A7-draft.md, frozen on commit 2026-11-25) until every flight was "
          "scored; it moved into PREREG section 10 on 2026-11-27 and this G4 is the rerun FINAL-WEEK.md:104 asks for. "
          "Its grids are reported with their key completeness but stay outside the pass rule: A7 is scored per cell "
          "against committed replay predictions (replay_vs_live.py), not by coverage, and its grids are not "
          "key-complete by design (the straddle stopped at 24 of 36 as designed; the withdrawn R6 grids and the "
          "unflown R6' grids have no row; R3 shares two keys with R3a). The 5080 rows (esc2_pilot_rtx5080) are "
          "exploratory because its clocks were scaling (A7's 5080 dated line). Hash = the file's own config hash "
          "(equal to its PREREG hash row, checked by tests/test_prereg_configs.py); jobs = load_grid's expected keys.", "",
          "| Grid | Hash | Jobs | Present keys | Missing | Dirty | Rows: run IDs |", "|" + " --- |" * 7]
    for e in res["exploratory"]:
        sp = e["rows"]
        miss = "n/a" if e["missing"] is None else len(e["missing"])
        L.append(f"| {e['name']} | `{e['hash']}` | {e['jobs']} | {e['present_keys']} | {miss} | {len(e['dirty'])} | "
                 f"{sp['n']}: {(sp['first'] + ' .. ' + sp['last']) if sp['n'] else '-'} |")
    o = res["other_rows"]
    L += ["", f"Other episode rows with a `sweep_grid` outside every grid above (exploratory grids in "
          f"`configs/exploratory/`, smokes): {o['n']}, of which dirty {o['dirty']}.", ""]
    return "\n".join(L)


def _sha256(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="G4 gate (L-28)")
    ap.add_argument("--manifest", default=str(_manifest.DEFAULT_MANIFEST))
    ap.add_argument("--out", default=str(EXPERIMENT_DIR / "results"))
    a = ap.parse_args(argv)
    from latmpc.analysis import g2
    from latmpc.analysis import sealed_any as SA
    man = Path(a.manifest)
    raw = P.read_manifest(man)
    gated, sweep = default_specs()
    res = evaluate(raw, gated, sweep, exploratory_specs(), SA.outside_protocol_ids())
    commit, dirty = _manifest.git_state()
    meta = {"generated": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"), "git_commit": commit,
            "git_dirty": dirty, "manifest": man.name, "manifest_rows": len(raw), "manifest_sha256": _sha256(man),
            "manifest_commit": g2.manifest_commit(man)}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "g4.md").resolve() == man.resolve() or (out / "g4.json").resolve() == man.resolve():
        raise SystemExit("refusing to overwrite the manifest")
    (out / "g4.md").write_text(to_markdown(res, meta), encoding="utf-8")
    (out / "g4.json").write_text(json.dumps({"meta": meta, **res}, indent=1, default=str) + "\n", encoding="utf-8")
    print(f"wrote {out / 'g4.md'} and {out / 'g4.json'}")
    print(f"G4 = {res['verdict']}" + (": " + "; ".join(res["reasons"]) if res["reasons"] else ""))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
