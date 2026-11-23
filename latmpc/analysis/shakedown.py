"""V2 device shakedown (L-44, D-046): the devpoint-v0 rows as two tables, one figure and a report.

    python3 -m latmpc.analysis.shakedown --manifest manifest.csv --out results/v2_shakedown.md [--fig x.pdf]

Rows (never pooled with the P-04 grid, the Orin timing card, run_live_check.sh or REPLAY rows):

* LIVE: ``kind=episode``, ``clock=LIVE`` and the parsed note ``protocol=devpoint-v0``. Parsed, so a
  REPLAY row's ``protocol_replayed=devpoint-v0`` never matches; run_live_check.sh rows of the same
  label carry no protocol note (and another substep).
* timing: ``kind=timing`` rows whose ``trace_path`` is ``<root>/<device>/<device_mode>/timing/...``
  with ``<root>`` ``traces`` or ``results/devpoint`` (:data:`TIMING_ROOTS`): run_device_point.sh's
  layout (``--traces-dir``; the cloud-x86 point, Q-027, used ``results/devpoint``). The timing CLI
  writes no protocol note, so the path is the rule. It is stricter than "under ``traces/<label>/``"
  on purpose: run_timing_card.sh and run_live_check.sh write ``traces/<device>/mode<id>/`` (no
  ``timing/`` level; ``mode<id>`` is not the row's device_mode, which is the nvpmodel name).
  :func:`run_info_check` reads each directory's ``run_info.txt`` for ``protocol=devpoint-v0``.

A cell recorded more than once keeps the latest run: LIVE per (device, mode, model, S, U, seed) [U
added to the brief's key; devpoint-v0 has U = 10 only], timing per the L-44 timing key
(``timing_card.build_table``). Superseded runs are listed in the report, never used.

Sessions (:func:`sessions`): a session is one device label's runs under one device_mode (its own trace
directory). It is complete when its LIVE rows hold the protocol's 24 episodes (:data:`LIVE_GRID`). Per
label only the latest complete session (latest = the largest LIVE run_id) enters the figure, the counts
and the leave-one-out check; the tables still show the earlier sessions, marked "superseded by <mode>",
and newer incomplete ones, marked "incomplete". A session whose rows carry ``arm=<x>`` (e.g. CUDA graphs)
is another configuration of its device: supersession runs only within one arm, the arm shows under its own
name and marker (``<label> +<arm>``) and counts with its device's unit. A timing-only mode is no session.

Labels map to compute units and boards (review fix D, :data:`UNIT_OF`, :data:`BOARD_OF`): ``lenovo-cpu``
and ``desktop-x86`` are one CPU; ``rtx5080`` shares a board with ``lenovo-cpu`` and ``orin-nano`` with
``orin-nano-cpu``. Counts and the leave-one-out check use these maps.

A LIVE cell is flagged unstable (review fix C) when its per-seed p50 latencies or its per-seed Lambda
(the figure's axis) differ by more than :data:`UNSTABLE_P50_RATIO` / :data:`UNSTABLE_LAMBDA_RATIO`
(max/min) [assume: builder thresholds; they catch the lenovo-cpu default cells exact S = 128, p50
18.4 / 8.2 / 18.3 ms, and exact S = 256, Lambda 0.95-3.91], or when its seeds ran different checkpoints
or substeps. Flagged cells are marked in the tables and left out of the figure and the leave-one-out check.
A timing cell is one run, so it has no seed spread; it is marked (never dropped) when its p95 exceeds
:data:`UNSTABLE_TAIL_RATIO` times its p50 [assume: builder threshold]. The cause of the marked cells is
unknown: on lenovo-cpu they persist on the idle re-run, so concurrent work explains at most part of them;
likely the CPU threading set-up (Correction 3 in
notes/outputs/discussions/2026-11-14-results-review-and-saturday-plan.md).

Exploratory: a shakedown before PREREG.md is frozen. Reads the manifest; never writes it.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import math
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

from latmpc.analysis import timing_card as tc
from latmpc.analysis.device_point import MODEL_ORDER, _style
from latmpc.analysis.timing_card import parse_notes

PROTOCOL = "devpoint-v0"
TIMING_ROOTS = ("traces", "results/devpoint")
UNIT_OF = {"desktop-x86": "lenovo-cpu"}          # one CPU, two labels (5080 note, addendum)
BOARD_OF = {"rtx5080": "rtx5080", "lenovo-cpu": "rtx5080", "desktop-x86": "rtx5080",
            "orin-nano": "orin-nano", "orin-nano-cpu": "orin-nano"}
UNSTABLE_P50_RATIO = 1.5
UNSTABLE_LAMBDA_RATIO = 1.5                      # LIVE cells: per-seed Lambda max / min
UNSTABLE_TAIL_RATIO = 3.0                        # timing cells: p95 / p50
# run_device_point.sh's LIVE grid (--models exact jepa_p2, --S 64 128 256 512, U = 10, --seeds 0 1 2):
# a session holding all 24 episodes is complete
LIVE_GRID = frozenset((m, S, 10, str(seed)) for m in ("exact", "jepa_p2") for S in (64, 128, 256, 512)
                      for seed in range(3))
CURRENT = "current"
MIN_LODO_UNITS = 3
LODO_FAMILY = "jepa_p2"                          # D-036: one surface per model family, JEPA + P2
REPLAN_TICKS_DEFAULT = 5                         # configs/orin/live_exact.yaml, which run_device_point.sh runs
GRAIN = 32768                                    # finding B: S * U * ACTION_DIM at or above this
ACTION_DIM = 4
CAPTION = "shakedown before pre-registration, exploratory"
UNIT_MARKER = {"orin-nano": "D", "orin-nano-cpu": "d", "pi5": "P", "rtx5080": "o", "lenovo-cpu": "s",
               "cloud-x86": "^"}
SPARE_MARKERS = ("v", "X", "h", "<", ">", "*", "p")
CONDITION_NOTES = ("ckpt", "model_dt_sim", "ref_kernels")   # a cell's seeds must agree on these; ref_kernels
# (L-47): rows without it flew the slow DEFAULT_KERNELS references, later rows the calibrated ones


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _int(x):
    v = _f(x)
    return None if v is None else int(round(v))


def notes_of(r: dict) -> dict:
    return parse_notes(r.get("notes", ""))


def unit_of(label: str) -> str:
    return UNIT_OF.get(label, label)


def board_of(label: str) -> str:
    return BOARD_OF.get(label, unit_of(label))


def family(model: str) -> str:
    """Model family as paper.model_family: the part of the label before the first ``-``."""
    return (model or "").split("-", 1)[0]


# --------------------------------------------------------------------------- selection

def is_live(r: dict) -> bool:
    return (r.get("kind") == "episode" and r.get("clock") == "LIVE"
            and notes_of(r).get("protocol") == PROTOCOL)


def timing_dir(r: dict) -> str | None:
    """``<root>/<device>/<device_mode>`` when the row's trace is a devpoint-v0 timing trace, else None."""
    dev, mode = r.get("device", ""), r.get("device_mode", "")
    tp = (r.get("trace_path") or "").replace("\\", "/").removeprefix("./")
    if r.get("kind") != "timing" or not dev or not mode:
        return None
    for root in TIMING_ROOTS:
        d = f"{root}/{dev}/{mode}"
        if tp.startswith(d + "/timing/"):
            return d
    return None


def is_timing(r: dict) -> bool:
    return timing_dir(r) is not None


def live_key(r: dict) -> tuple:
    return (r.get("device", ""), r.get("device_mode", ""), r.get("model", ""), _int(r.get("S")),
            _int(r.get("U")), r.get("seed", ""))


def latest(rows, key) -> tuple[list[dict], list[dict]]:
    """-> (latest row per key, superseded rows); run_ids start with a timestamp."""
    best: dict = {}
    old = []
    for r in sorted(rows, key=lambda r: r.get("run_id", "")):
        k = key(r)
        if k in best:
            old.append(best[k])
        best[k] = r
    return list(best.values()), old


def select(rows) -> dict:
    """Manifest rows -> the devpoint-v0 selection:
    ``live`` (latest per key), ``live_superseded``, ``live_unusable`` (S or U missing),
    ``timing_rows`` (every devpoint timing row), ``timing`` (timing_card.build_table of them),
    ``timing_unused`` (superseded, or no backend / quantiles), ``excluded`` (Counter of reasons for
    rows of the same labels that are not devpoint-v0)."""
    rows = list(rows)
    live, timing, unusable = [], [], []
    for r in rows:
        if is_live(r):
            (live if None not in (_int(r.get("S")), _int(r.get("U"))) else unusable).append(r)
        elif is_timing(r):
            timing.append(r)
    kept, old = latest(live, live_key)
    table = tc.build_table(timing)
    used = set(tc.used_run_ids(table))
    units = {unit_of(r.get("device", "")) for r in kept + timing}
    excluded: Counter = Counter()
    for r in rows:
        if is_live(r) or is_timing(r) or r.get("kind") not in ("episode", "timing"):
            continue
        dev = r.get("device", "")
        if unit_of(dev.removeprefix("replay-of-")) in units:     # any label of a selected unit, or its replay
            n = notes_of(r)
            if r.get("kind") == "timing":
                why = "timing outside the devpoint layout (P-04 grid, Orin card, ...)"
            elif r.get("clock") != "LIVE":
                why = f"{r.get('clock') or 'no'} clock" + (" (protocol_replayed note)"
                                                           if "protocol_replayed" in n else "")
            elif "protocol" in n:
                why = f"LIVE, protocol={n['protocol']}"
            else:
                why = "LIVE, no protocol note (P-04 grid, run_live_check.sh, ...)"
            excluded[(dev, why)] += 1
    return {"live": sorted(kept, key=lambda r: r["run_id"]), "live_superseded": old, "live_unusable": unusable,
            "timing_rows": timing, "timing": table,
            "timing_unused": [r for r in timing if r["run_id"] not in used], "excluded": excluded}


def sessions(live_rows) -> dict:
    """LIVE rows (latest per seed) -> {(label, mode): {"arm", "n", "expected", "complete", "last", "status"}}.

    ``arm``: the rows' ``arm=`` note ("" for the plain protocol). A session with an arm (e.g. ``cudagraphs``)
    is another configuration of its device: supersession runs only among sessions of one label and one arm,
    so an arm session never supersedes the plain one and is never superseded by it. ``expected``: the
    episodes a complete session holds, the protocol's 24 (:data:`LIVE_GRID`) for a plain session and, for an
    arm session, the grid of the models it ran (an arm may run JEPA-P2 only). ``n``: those present; ``last``:
    the largest run_id. Per (label, arm) the latest complete session is ``"current"``; an older one is
    ``"superseded by <mode of the current>"``; one newer than the current (or any, when none is complete)
    is ``"incomplete (n/expected)"``. Timing-only modes have no LIVE rows, so they are not sessions here."""
    by: dict = defaultdict(set)
    last: dict = {}
    arms: dict = defaultdict(set)
    for r in live_rows:
        k = (r.get("device", ""), r.get("device_mode", ""))
        by[k].add((r.get("model", ""), _int(r.get("S")), _int(r.get("U")), r.get("seed", "")))
        last[k] = max(last.get(k, ""), r.get("run_id", ""))
        arms[k].add(notes_of(r).get("arm", ""))
    out = {}
    for k, have in by.items():
        arm = ",".join(sorted(arms[k]))
        grid = LIVE_GRID if not arm else frozenset(g for g in LIVE_GRID if g[0] in {h[0] for h in have})
        out[k] = {"arm": arm, "n": len(have & grid), "expected": len(grid), "complete": bool(grid) and grid <= have,
                  "last": last[k]}
    for label, arm in {(k[0], v["arm"]) for k, v in out.items()}:
        mine = sorted((k for k in out if k[0] == label and out[k]["arm"] == arm), key=lambda k: out[k]["last"])
        done = [k for k in mine if out[k]["complete"]]
        cur = done[-1] if done else None
        for k in mine:
            if k == cur:
                out[k]["status"] = CURRENT
            elif cur is not None and out[k]["last"] < out[cur]["last"]:
                out[k]["status"] = f"superseded by {cur[1]}"
            else:
                out[k]["status"] = f"incomplete ({out[k]['n']}/{out[k]['expected']})"
    return out


def shown(device: str, arm: str = "") -> str:
    """A label as tables and the figure show it: an arm session gets its own name, e.g. ``rtx5080 +cudagraphs``."""
    return device + (f" +{arm}" if arm else "")


def counts(labels) -> dict:
    """{"labels": [...], "units": {unit: [labels]}, "boards": {board: [labels]}}."""
    labels = sorted(set(labels))
    units: dict = defaultdict(list)
    boards: dict = defaultdict(list)
    for d in labels:
        units[unit_of(d)].append(d)
        boards[board_of(d)].append(d)
    return {"labels": labels, "units": dict(sorted(units.items())), "boards": dict(sorted(boards.items()))}


def count_line(c: dict) -> str:
    return (f"{len(c['labels'])} device label{'s' * (len(c['labels']) != 1)}, {len(c['units'])} compute "
            f"unit{'s' * (len(c['units']) != 1)}, {len(c['boards'])} board{'s' * (len(c['boards']) != 1)}")


def _device_order(label: str) -> tuple:
    return (board_of(label) != "orin-nano", board_of(label), unit_of(label), label)


def _model_order(model: str) -> tuple:
    f = family(model)
    return (MODEL_ORDER.index(f) if f in MODEL_ORDER else len(MODEL_ORDER), model)


# --------------------------------------------------------------------------- LIVE cells

def _stat(vals):
    v = [x for x in vals if x is not None]
    return (st.fmean(v), min(v), max(v)) if v else (None, None, None)


def _ratio(vals):
    v = [x for x in vals if x is not None]
    return (max(v) / min(v)) if v and min(v) > 0 else None


def live_cells(live_rows) -> list[dict]:
    """LIVE rows (already the latest per seed) -> one cell per (device, mode, model, S, U): seed mean,
    min and max of miss rate, Lambda, stale fraction and position RMSE; per-seed p50 and p99 (ms), the
    p50 and Lambda max/min ratios; ``session`` (:func:`sessions` status of its device and mode); ``flags``
    (reasons the cell is unstable; empty when it is not)."""
    sess = sessions(live_rows)
    groups: dict = defaultdict(list)
    for r in live_rows:
        groups[(r.get("device", ""), r.get("device_mode", ""), r.get("model", ""), _int(r.get("S")),
                _int(r.get("U")))].append(r)
    out = []
    for key in sorted(groups, key=lambda k: (_device_order(k[0]), sess[k[:2]]["last"], k[1], _model_order(k[2]),
                                             k[4], k[3])):
        g = sorted(groups[key], key=lambda r: (_int(r.get("seed")) or 0, r.get("seed", "")))
        dev, mode, model, S, U = key
        c = {"device": dev, "mode": mode, "model": model, "S": S, "U": U, "unit": unit_of(dev),
             "board": board_of(dev), "n": len(g), "seeds": [r.get("seed", "") for r in g],
             "run_ids": [r["run_id"] for r in g], "rows": g, "session": sess[(dev, mode)]["status"],
             "arm": sess[(dev, mode)]["arm"]}
        c["miss"] = _stat([_f(r.get("miss_rate")) for r in g])
        c["lambda"] = _stat([_f(r.get("lambda")) for r in g])
        c["stale"] = _stat([_f(notes_of(r).get("stale_frac")) for r in g])
        c["rmse"] = _stat([_f(r.get("rmse_pos")) for r in g])
        c["p50_ms"] = [None if _f(r.get("p50")) is None else _f(r.get("p50")) * 1e3 for r in g]
        c["p99_ms"] = [None if _f(r.get("p99")) is None else _f(r.get("p99")) * 1e3 for r in g]
        lam = [_f(r.get("lambda")) for r in g]
        c["p50_ratio"], c["lambda_ratio"] = _ratio(c["p50_ms"]), _ratio(lam)
        flags = []
        if c["p50_ratio"] is not None and c["p50_ratio"] > UNSTABLE_P50_RATIO:
            flags.append(f"per-seed p50 {' / '.join(f'{v:.1f}' for v in c['p50_ms'] if v is not None)} ms: "
                         f"max/min {c['p50_ratio']:.2f} > {UNSTABLE_P50_RATIO:g}")
        if c["lambda_ratio"] is not None and c["lambda_ratio"] > UNSTABLE_LAMBDA_RATIO:
            flags.append(f"per-seed Λ {' / '.join(f'{v:.2f}' for v in lam if v is not None)}: "
                         f"max/min {c['lambda_ratio']:.2f} > {UNSTABLE_LAMBDA_RATIO:g}")
        for k in CONDITION_NOTES:
            vals = sorted({notes_of(r).get(k, "") for r in g})
            if len(vals) > 1:
                flags.append(f"seeds differ in {k}: {', '.join(v or '(none)' for v in vals)}")
        c["flags"] = flags
        out.append(c)
    return out


# --------------------------------------------------------------------------- timing table

def timing_flags(c: dict) -> list[str]:
    """Reasons a timing cell (one run) is marked: p95 / p50 above UNSTABLE_TAIL_RATIO."""
    if c["p50_ms"] > 0 and c["p95_ms"] / c["p50_ms"] > UNSTABLE_TAIL_RATIO:
        return [f"p95 {c['p95_ms']:.1f} ms is {c['p95_ms'] / c['p50_ms']:.1f} x p50 {c['p50_ms']:.1f} ms "
                f"(> {UNSTABLE_TAIL_RATIO:g})"]
    return []


def timing_series(table, what: str = "plan") -> list[dict]:
    """``timing_card.build_table`` cells of one ``what`` -> one series per timing key without S:
    {"key": (...), "device", "mode", "model", "backend", "precision", "graphs", "substep", "threads",
    "U", "by_S": {S: cell}}, in device, model, backend, precision, U order."""
    groups: dict = {}
    for c in table:
        if c["what"] != what:
            continue
        k = tuple(c[f] for f in tc.ID_FIELDS if f != "what") + (c["U"],)
        groups.setdefault(k, {f: c[f] for f in tc.ID_FIELDS if f != "what"} | {"U": c["U"], "by_S": {}})
        groups[k]["by_S"][c["S"]] = c
    return [dict(groups[k], key=k) for k in sorted(
        groups, key=lambda k: (_device_order(groups[k]["device"]), groups[k]["mode"],
                               _model_order(groups[k]["model"]), k[2:]))]


def _model_label(s: dict) -> str:
    return s["model"] + (f", substep {s['substep']} s" if s["substep"] else "")


def _backend_label(s: dict) -> str:
    return s["backend"] + (" + CUDA graphs" if s["graphs"] else "")


def grain_steps(series) -> list[dict]:
    """Finding B, as data: per series, the adjacent S pair that crosses S * U * ACTION_DIM = GRAIN, its p50
    ratio, and the median p50 ratio of the series' other adjacent S pairs (ratios, not ms: CPU latency grows
    with S, so its steps grow anyway)."""
    out = []
    for s in series:
        Ss = sorted(s["by_S"])
        pairs = list(zip(Ss, Ss[1:]))
        ratio = {(a, b): s["by_S"][b]["p50_ms"] / s["by_S"][a]["p50_ms"] for a, b in pairs
                 if s["by_S"][a]["p50_ms"] > 0}
        for a, b in pairs:
            if a * s["U"] * ACTION_DIM < GRAIN <= b * s["U"] * ACTION_DIM and (a, b) in ratio:
                other = [v for p, v in ratio.items() if p != (a, b)]
                out.append({"series": s, "S_a": a, "S_b": b, "p50_a": s["by_S"][a]["p50_ms"],
                            "p50_b": s["by_S"][b]["p50_ms"], "ratio": ratio[(a, b)],
                            "other_median": st.median(other) if other else None,
                            "unstable": any(timing_flags(c) for c in s["by_S"].values()),
                            "run_ids": (s["by_S"][a]["run_id"], s["by_S"][b]["run_id"])})
    return out


# --------------------------------------------------------------------------- formatting

def _g(v, nd: int = 3) -> str:
    if v is None:
        return "--"
    if v == 0:
        return "0"
    return f"{v:.{nd}g}" if abs(v) < 1e4 else f"{v:.0f}"


def _tex(s) -> str:
    return tc._tex(str(s))


def _range_tex(t) -> str:
    m, lo, hi = t
    if m is None:
        return "--"
    if lo == hi:
        return _g(m)
    return f"{_g(m)} {{\\tiny[{_g(lo)}, {_g(hi)}]}}"


def _range_md(t) -> str:
    m, lo, hi = t
    if m is None:
        return ""
    return _g(m) if lo == hi else f"{_g(m)} [{_g(lo)}, {_g(hi)}]"


def _p50_spread(c) -> tuple[str, str]:
    p = [v for v in c["p50_ms"] if v is not None]
    if not p:
        return "--", ""
    return f"{_g(min(p))}--{_g(max(p))}", f"{c['p50_ratio']:.2f}" if c["p50_ratio"] is not None else ""


TIMING_ONLY = "timing only"


def _group_line(w: int, device: str, mode: str, status: str | None, arm: str = "") -> str:
    """The table's line naming one device label (and arm) and session (mode), with its status when not current."""
    tail = f", {_tex(status)}" if status and status != CURRENT else ""
    name = f"\\texttt{{{_tex(device)}}}" + (f" +{_tex(arm)}" if arm else "")
    return f"\\multicolumn{{{w}}}{{l}}{{{name} ({_tex(mode)}){tail}}} \\\\"


def _device_points(status: dict) -> dict:
    """counts() of the labels that have a current (latest complete) session."""
    return counts(d for (d, _), s in status.items() if s.get("status") == CURRENT)


def timing_latex(table, status: dict | None = None) -> tuple[list[str], list[str]]:
    """``tab_timing_devices``: p50 / p95 plan latency (ms), one row per timing key without S, S as
    columns, one group line per device and mode (``status``: :func:`sessions` of the LIVE rows; marks a
    superseded or incomplete session). -> (tex lines, run_ids). ValueError when no plan cell exists."""
    status = status or {}
    series = timing_series(table, "plan")
    if not series:
        raise ValueError("no devpoint-v0 what=plan timing cells")
    Ss = sorted({S for s in series for S in s["by_S"]})
    n_id = 4
    w = n_id + len(Ss)
    lines = ["% GENERATED by latmpc.analysis.paper.timing_devices_table (latmpc.analysis.shakedown); do not edit.",
             "\\begin{tabular}{llrr" + "c" * len(Ss) + "}", "\\toprule",
             " & & & & \\multicolumn{%d}{c}{p50 / p95 plan latency (ms) at $S$ =} \\\\" % len(Ss),
             f"\\cmidrule(l){{{n_id + 1}-{w}}}",
             "Model & Backend & Thr. & $U$ & " + " & ".join(str(S) for S in Ss) + " \\\\"]
    ids = []
    nflag = 0
    prev = None
    for s in series:
        if (s["device"], s["mode"]) != prev:
            prev = (s["device"], s["mode"])
            ses = status.get(prev)
            lines += ["\\midrule", _group_line(w, s["device"], s["mode"], ses["status"] if ses else
                                               (TIMING_ONLY if status else None), ses["arm"] if ses else "")]
        cells = []
        for S in Ss:
            c = s["by_S"].get(S)
            if c is None:
                cells.append("--")
                continue
            flag = bool(timing_flags(c))
            nflag += flag
            cells.append(f"{_g(c['p50_ms'])}/{_g(c['p95_ms'])}" + ("$^\\dagger$" if flag else ""))
            ids.append(c["run_id"])
        model = s["model"] + (f" ({s['substep']} s)" if s["substep"] else "")
        lines.append(f"{_tex(model)} & {_tex(_backend_label(s))} {_tex(s['precision'])} & "
                     f"{_tex(s['threads']) or '--'} & {s['U']} & " + " & ".join(cells) + " \\\\")
    cn = counts(s["device"] for s in series)
    lines += ["\\midrule",
              f"\\multicolumn{{{w}}}{{l}}{{devpoint-v0 timing rows, latest run per cell; "
              f"{_tex(count_line(cn))}.}} \\\\",
              f"\\multicolumn{{{w}}}{{l}}{{Model (x s): the exact model at substep x; Thr.: torch intra-op "
              "threads.} \\\\",
              f"\\multicolumn{{{w}}}{{l}}{{$^\\dagger$ unstable: p95 $>$ {UNSTABLE_TAIL_RATIO:g} $\\times$ p50 "
              f"({nflag} cell{'s' * (nflag != 1)}), cause unknown; {CAPTION}.}} \\\\",
              "\\bottomrule", "\\end{tabular}"]
    return lines, sorted(set(ids))


def live_latex(cells) -> tuple[list[str], list[str]]:
    """``tab_live_devices``: per device, model and S, the seed mean [min, max] of miss rate, Lambda,
    stale fraction and position RMSE, and the per-seed p50 range; unstable cells marked with a dagger,
    superseded and incomplete sessions marked on their group line. -> (tex lines, run_ids). ValueError
    when there is no cell."""
    if not cells:
        raise ValueError("no devpoint-v0 LIVE cells")
    Us = sorted({c["U"] for c in cells})
    w = 8
    lines = ["% GENERATED by latmpc.analysis.paper.live_devices_table (latmpc.analysis.shakedown); do not edit.",
             "\\begin{tabular}{lrrccccc}", "\\toprule",
             "Model & $S$ & $n$ & Miss rate & $\\Lambda$ & Stale frac. & Pos.\\ RMSE (m) & p50 (ms), max/min \\\\"]
    ids = []
    prev = None
    for c in cells:            # one group line per device and mode keeps the table within \textwidth
        if (c["device"], c["mode"]) != prev:
            prev = (c["device"], c["mode"])
            lines += ["\\midrule", _group_line(w, c["device"], c["mode"], c["session"], c["arm"])]
        p50, ratio = _p50_spread(c)
        dag = "$^\\dagger$" if c["flags"] else ""
        lines.append(f"{_tex(c['model'])} & {c['S']}{dag} & {c['n']} & {_range_tex(c['miss'])} & "
                     f"{_range_tex(c['lambda'])} & {_range_tex(c['stale'])} & {_range_tex(c['rmse'])} & {p50}"
                     + (f" ({ratio})" if ratio else "") + " \\\\")
        ids += c["run_ids"]
    cn = counts(c["device"] for c in cells if c["session"] == CURRENT)
    nflag = sum(1 for c in cells if c["flags"])
    U = f"$U$ = {Us[0]}" if len(Us) == 1 else "$U$ = " + "/".join(map(str, Us))
    lines += ["\\midrule",
              f"\\multicolumn{{{w}}}{{l}}{{Seed mean {{\\tiny[min, max]}} over $n$ seeds; Fixed($S$), {U}, "
              "10 ms deadline; devpoint-v0 LIVE rows.} \\\\",
              f"\\multicolumn{{{w}}}{{l}}{{Device points (latest complete session per label): "
              f"{_tex(count_line(cn))}.}} \\\\",
              f"\\multicolumn{{{w}}}{{l}}{{$^\\dagger$ unstable: per-seed p50 max/min $>$ {UNSTABLE_P50_RATIO:g} or "
              f"$\\Lambda$ max/min $>$ {UNSTABLE_LAMBDA_RATIO:g}, or seeds that differ in checkpoint, model substep "
              f"or reference kernels ({nflag} cell{'s' * (nflag != 1)}).}} \\\\",
              f"\\multicolumn{{{w}}}{{l}}{{Unstable cells and superseded sessions are left out of the envelope "
              f"figure; {CAPTION}.}} \\\\",
              "\\bottomrule", "\\end{tabular}"]
    return lines, sorted(set(ids))


# --------------------------------------------------------------------------- replan interval, figure, LODO

def replan_ticks(rows) -> tuple[list[int], str]:
    """Replan interval in ticks: the rows' ``replan_ticks`` notes if any, else REPLAN_TICKS_DEFAULT
    (configs/orin/live_exact.yaml, the devpoint-v0 LIVE config; the rows do not record it)."""
    vals = sorted({v for v in (_int(notes_of(r).get("replan_ticks")) for r in rows) if v})
    if vals:
        return vals, "the rows' replan_ticks notes"
    return [REPLAN_TICKS_DEFAULT], "configs/orin/live_exact.yaml; not recorded in the rows"


def _log_ticks(ax, axis: str, candidates) -> None:
    """Plain-number major ticks on a log axis: the candidates inside its current limits."""
    lo, hi = ax.get_xlim() if axis == "x" else ax.get_ylim()
    ticks = [t for t in candidates if lo <= t <= hi]
    if len(ticks) >= 2:
        labels = [str(int(t)) if float(t).is_integer() else f"{t:g}" for t in ticks]
        (ax.set_xticks if axis == "x" else ax.set_yticks)(ticks, labels=labels)


def _markers(keys) -> dict:
    """(unit, arm) -> marker: a plain unit keeps its own (UNIT_MARKER); arm sessions and unknown units take
    the spare markers, in a fixed order, so an arm never looks like its plain unit."""
    spare = iter(m for m in SPARE_MARKERS if m not in UNIT_MARKER.values())
    out = {}
    for u, a in sorted(keys, key=lambda k: (k[1] != "", _device_order(k[0]), k[1])):
        out[(u, a)] = UNIT_MARKER[u] if (not a and u in UNIT_MARKER) else next(spare, "o")
    return out


def usable(cells) -> list[dict]:
    """The cells that enter the figure and the leave-one-out check: of a current session, not flagged."""
    return [c for c in cells if c["session"] == CURRENT and not c["flags"]]


def figure(cells, out_dir, name: str, formats=("pdf",)) -> tuple[list[Path], list[str]]:
    """Position RMSE against B, Lambda, m and stale fraction, one marker per LIVE episode of the
    :func:`usable` cells (current sessions, not flagged); marker = compute unit, colour = model. B, Lambda
    and m as the envelope reads them (envelope.load_episode_rows: columns B, lambda, miss_rate).
    -> (paths, run_ids plotted)."""
    import matplotlib
    from matplotlib.lines import Line2D
    from matplotlib.ticker import NullFormatter

    from latmpc.analysis import envelope as env
    from latmpc.analysis import figures as fg

    rows = [r for c in usable(cells) for r in c["rows"]]
    ers, _ = env.load_episode_rows(rows, clock="LIVE")
    if not ers:
        raise ValueError("no plottable devpoint-v0 LIVE episodes (no current session, or every cell flagged)")
    stale = {r["run_id"]: _f(notes_of(r).get("stale_frac")) for r in rows}
    arm = {r["run_id"]: c["arm"] for c in usable(cells) for r in c["rows"]}
    rt, _src = replan_ticks(rows)
    units = sorted({unit_of(e.device) for e in ers}, key=_device_order)
    groups = sorted({(unit_of(e.device), arm[e.run_id]) for e in ers}, key=lambda k: (_device_order(k[0]), k[1]))
    models = sorted({e.model for e in ers}, key=_model_order)
    mk = _markers(groups)
    nflag = sum(1 for c in cells if c["flags"] and c["session"] == CURRENT)
    nold = len({(c["device"], c["mode"]) for c in cells if c["session"] != CURRENT})
    panels = (("B", "B = S U (rollout steps per call)", True), ("lam", "Λ (p95 latency / 10 ms)", True),
              ("m", "m (deadline miss rate)", False), ("stale", "stale fraction of ticks", False))
    with matplotlib.rc_context(fg.RC):
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
        fig = Figure(figsize=(6.4, 5.0), layout="constrained")
        FigureCanvasAgg(fig)
        axes = fig.subplots(2, 2, sharey=True).ravel()
        for ax, (key, label, logx) in zip(axes, panels):
            for g in groups:
                for m in models:
                    pts = []
                    for e in ers:
                        if (unit_of(e.device), arm[e.run_id]) != g or e.model != m:
                            continue
                        x = {"B": e.B, "lam": max(e.lam, env.LAMBDA_FLOOR), "m": e.m,
                             "stale": stale.get(e.run_id)}[key]
                        if x is not None:
                            pts.append((x, e.y))
                    if pts:
                        ax.scatter(*zip(*sorted(pts)), s=16, marker=mk[g], color=_style(family(m))[0],
                                   alpha=0.75, linewidths=0.5)
            if logx:
                ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_xlabel(label)
            ax.grid(alpha=0.25, lw=0.5)
        for ax in axes[::2]:
            ax.set_ylabel("position RMSE (m)")
        lo, hi = axes[1].get_xlim()
        axes[1].set_xlim(lo, max(hi, 1.4 * max(rt)))
        for v in rt:
            axes[1].axvline(v, color="#5f5e5a", lw=1, ls=":")
            axes[1].text(v, 1.0, " replan interval", transform=axes[1].get_xaxis_transform(), rotation=90,
                         ha="right", va="top", fontsize=6, color="#5f5e5a")
        Bs = sorted({e.B for e in ers})
        _log_ticks(axes[0], "x", Bs if len(Bs) <= 6 else (100, 200, 500, 1e3, 2e3, 5e3, 1e4, 2e4, 5e4))
        _log_ticks(axes[1], "x", (0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50))
        _log_ticks(axes[0], "y", (0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100))
        for ax in axes:
            for a in (ax.xaxis, ax.yaxis):
                a.set_minor_formatter(NullFormatter())
        handles = ([Line2D([], [], lw=5, color=_style(family(m))[0], label=m) for m in models]
                   + [Line2D([], [], ls="", marker=mk[g], color="#5f5e5a", label=shown(*g)) for g in groups])
        fg.legend_below(fig, axes[1], handles=handles, ncol=min(len(handles), 6), frameon=False)
        left = [f"{nflag} unstable cell{'s' * (nflag != 1)}"] * bool(nflag) \
            + [f"{nold} superseded or incomplete session{'s' * (nold != 1)}"] * bool(nold)
        fig.suptitle(f"devpoint-v0 LIVE episodes: {CAPTION}\n{len(ers)} episodes, {len(units)} compute "
                     f"unit{'s' * (len(units) != 1)}" + (f"; left out: {' and '.join(left)}" if left else ""),
                     fontsize=8)
    paths = fg._save(fig, out_dir, name, formats)
    return paths, sorted(e.run_id for e in ers)


def lodo(cells, family_name: str = LODO_FAMILY, level: str = "unit") -> dict:
    """Leave one compute unit (or board) out, on the :func:`usable` LIVE episodes of one model family:
    envelope.leave_one_device_out with the device column mapped to its unit (board). Needs
    MIN_LODO_UNITS groups. -> {"groups", "result" (None if too few), "median_ratio", "run_ids", "note"}."""
    from latmpc.analysis import envelope as env

    to = unit_of if level == "unit" else board_of
    rows = [r for c in usable(cells) if family(c["model"]) == family_name for r in c["rows"]]
    ers, _ = env.load_episode_rows(rows, clock="LIVE")
    groups = sorted({to(e.device) for e in ers})
    out = {"level": level, "family": family_name, "groups": groups, "result": None, "median_ratio": None,
           "run_ids": sorted(e.run_id for e in ers), "note": ""}
    if len(groups) < MIN_LODO_UNITS:
        out["note"] = f"{len(groups)} {level}s with {family_name} rows: needs {MIN_LODO_UNITS}"
        return out
    res = env.leave_one_device_out([dataclasses.replace(e, device=to(e.device)) for e in ers])
    ratios = [v["ratio"] for v in res.values() if v["ratio"] == v["ratio"] and math.isfinite(v["ratio"])]
    out["result"] = res
    out["median_ratio"] = st.median(ratios) if ratios else None
    if not ratios:
        out["note"] = "no held-out group has a finite ratio"
    return out


def seed_pairing(cells, family_name: str = LODO_FAMILY) -> dict:
    """The spread of log position RMSE on the leave-one-out rows (:func:`usable` cells of one family), two
    ways: across seeds within a cell (pooled sd, the leave-one-out denominator) and across labels within
    (model, S, U, seed) (pooled sd). Every device runs the same seeds on one reference, and a seed fixes
    MPPI's noise draws (loop.py), so seeds are paired across devices. -> {"seeds", "devices", "n"}."""
    by_cell: dict = defaultdict(list)
    by_seed: dict = defaultdict(list)
    n = 0
    for c in usable(cells):
        if family(c["model"]) != family_name:
            continue
        for r in c["rows"]:
            y = _f(r.get("rmse_pos"))
            if y is None or y <= 0:
                continue
            n += 1
            by_cell[(c["device"], c["mode"], c["model"], c["S"], c["U"])].append(math.log(y))
            by_seed[(c["model"], c["S"], c["U"], r.get("seed", ""))].append(math.log(y))

    def pooled(groups):
        ss, dof = 0.0, 0
        for v in groups.values():
            if len(v) >= 2:
                m = st.fmean(v)
                ss += sum((x - m) ** 2 for x in v)
                dof += len(v) - 1
        return math.sqrt(ss / dof) if dof else None

    return {"seeds": pooled(by_cell), "devices": pooled(by_seed), "n": n}


# --------------------------------------------------------------------------- run_info and the report

def run_info_check(dirs, base: Path) -> list[dict]:
    """Per ``<root>/<device>/<mode>`` directory: the sessions its run_info.txt records."""
    out = []
    for d in sorted(set(dirs)):
        p = Path(base) / d / "run_info.txt"
        rec = {"dir": d, "exists": p.exists(), "sessions": []}
        if p.exists():
            cur = None
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.startswith("--- "):
                    cur = {"start": line[4:].strip()}
                    rec["sessions"].append(cur)
                elif "=" in line and cur is not None:
                    k, v = line.split("=", 1)
                    cur[k.strip()] = v.strip()
        out.append(rec)
    return out


def _live_dir(r: dict) -> str | None:
    tp = (r.get("trace_path") or "").replace("\\", "/")
    head, sep, _ = tp.partition("/live/")
    return head if sep else None


def report_md(rows, base: Path | None = None, manifest_name: str = "manifest.csv") -> str:
    sel = select(rows)
    cells = live_cells(sel["live"])
    sess = sessions(sel["live"])
    table = sel["timing"]
    series = timing_series(table, "plan")
    labels = {r.get("device", "") for r in sel["live"] + sel["timing_rows"]}
    cn = _device_points(sess)

    def dm(device, mode):
        """``device [+arm] (mode)``, with the session's status when it is not the current one."""
        ses = sess.get((device, mode))
        s = ses["status"] if ses else TIMING_ONLY
        return f"{shown(device, ses['arm'] if ses else '')} ({mode})" + (f", {s}" if s != CURRENT else "")
    L = ["# V2 shakedown: the devpoint-v0 device points (L-44)", "",
         f"Generated by `python3 -m latmpc.analysis.shakedown --manifest {manifest_name} --out "
         "results/v2_shakedown.md` from the manifest; every value names its run. **Exploratory: a shakedown "
         "before pre-registration** (D-046). Nothing here is a pilot or sweep result, and no number in it is "
         "quoted in the paper or on the site except through the paper's generated tables, which carry the same "
         "label.", "",
         "## Rows", "",
         f"- LIVE: `kind=episode`, `clock=LIVE` and the note `protocol={PROTOCOL}` (parsed: a REPLAY row's "
         "`protocol_replayed=` never matches). Latest run per (device, mode, model, S, U, seed).",
         "- timing: `kind=timing` rows whose trace is `<root>/<label>/<device_mode>/timing/…`, root `traces` or "
         "`results/devpoint` (run_device_point.sh's layout). Stricter than \"under `traces/<label>/`\": "
         "run_timing_card.sh and run_live_check.sh write `traces/<device>/mode<id>/`, which this rule leaves out. "
         "Latest run per timing key (device, mode, backend, precision, what, model, CUDA graphs, exact substep, "
         "torch threads, S, U).",
         f"- Selected: {len(sel['live'])} LIVE rows ({len(sel['live_superseded'])} superseded, "
         f"{len(sel['live_unusable'])} without S or U), {len(sel['timing_rows'])} timing rows "
         f"({len(sel['timing_unused'])} superseded or unusable).", ""]
    if sel["excluded"]:
        L += ["Rows of the same compute units that are **not** used (never pooled with these):", "",
              "| label | reason | rows |", "|---|---|---:|"]
        L += [f"| {d} | {why} | {n} |" for (d, why), n in sorted(sel["excluded"].items())]
        L.append("")
    if base is not None:
        dirs = {timing_dir(r) for r in sel["timing_rows"]} | {_live_dir(r) for r in sel["live"]}
        info = run_info_check([d for d in dirs if d], base)
        L += ["### run_info.txt (the rule checked against the files)", "",
              "Each directory that holds selected traces, with the sessions its `run_info.txt` records; `tests` "
              "as written per session (– = no line, e.g. `--skip-tests`).", "",
              "| directory | sessions | protocol | git commits | tests |", "|---|---:|---|---|---|"]
        for rec in info:
            ss = rec["sessions"]
            if not rec["exists"]:
                L.append(f"| `{rec['dir']}` | – | **no run_info.txt** | | |")
                continue
            prot = ", ".join(sorted({s.get("protocol", "(none)") for s in ss})) or "(none)"
            L.append(f"| `{rec['dir']}` | {len(ss)} | {prot} | "
                     f"{', '.join(dict.fromkeys(s.get('git_commit', '?')[:7] for s in ss))} | "
                     f"{', '.join(s.get('tests', '–') for s in ss)} |")
        L.append("")

    L += ["## Sessions", "",
          "A session is one label's runs under one device_mode (its own trace directory). It is complete when its "
          f"LIVE rows hold all {len(LIVE_GRID)} episodes of the protocol (exact and jepa_p2, S 64–512, U = 10, "
          "seeds 0–2). **Rule: per label, only the latest complete session (the largest LIVE run_id) enters the "
          "figure, the device counts and the leave-one-out check.** The tables still show the earlier sessions, "
          "marked \"superseded by <mode>\", and newer incomplete ones, marked \"incomplete\". A session whose rows "
          "carry `arm=<x>` (e.g. `cudagraphs`) is another configuration of its device: supersession runs only "
          "among sessions of one label and one arm, so an arm never supersedes the plain session nor is "
          "superseded by it; it is complete with the full grid of the models it ran, shows under its own name "
          "and marker (`<label> +<arm>`), and counts with its device's unit (held out together with it). A mode "
          "with timing rows and no LIVE rows (\"timing only\") is not a LIVE session and changes no status.", "",
          "| label | arm | session (mode) | LIVE episodes | last LIVE run | status |", "|---|---|---|---:|---|---|"]
    L += [f"| {d} | {v['arm'] or '–'} | {m} | {v['n']}/{v['expected']} | `{v['last']}` | {v['status']} |"
          for (d, m), v in sorted(sess.items(), key=lambda kv: (_device_order(kv[0][0]), kv[1]["arm"], kv[1]["last"]))]
    tonly = sorted({(r.get("device", ""), r.get("device_mode", "")) for r in sel["timing_rows"]} - set(sess),
                   key=lambda k: (_device_order(k[0]), k[1]))
    L += [f"| {d} | – | {m} | 0 | – | {TIMING_ONLY} |" for d, m in tonly]
    L.append("")

    others = sorted(set(labels) - set(cn["labels"]), key=_device_order)
    L += ["## Devices, compute units and boards", "",
          f"Device points (a current session): {count_line(cn)}. Labels map to compute units (`lenovo-cpu` and "
          "`desktop-x86` are one CPU) and to boards (`rtx5080` with `lenovo-cpu`; `orin-nano` with "
          "`orin-nano-cpu`); the counts and the leave-one-out check use these maps."
          + (f" Labels with devpoint-v0 rows but no complete session (not counted): {', '.join(others)}."
             if others else ""), "",
          "| compute unit | labels | board |", "|---|---|---|"]
    L += [f"| {u} | {', '.join(ls)} | {board_of(ls[0])} |" for u, ls in cn["units"].items()]
    L.append("")

    L += ["## Timing: plan latency p50 / p95 (ms)", "",
          "One line per timing key without S (the `tab_timing_devices` table); `what=rollout` rows are selected "
          f"but not tabulated. † unstable: p95 > {UNSTABLE_TAIL_RATIO:g} × p50 (one run per cell, so no seed "
          "rule). Run IDs: the list at the end.", ""]
    Ss = sorted({S for s in series for S in s["by_S"]})

    def tcell(c):
        return f"{_g(c['p50_ms'])} / {_g(c['p95_ms'])}" + (" †" if timing_flags(c) else "")

    if series:
        L += ["| device (mode) | model | backend, precision | threads | U | " + " | ".join(f"S={S}" for S in Ss) + " |",
              "|---|---|---|---:|---:|" + "---:|" * len(Ss)]
        for s in series:
            L.append(f"| {dm(s['device'], s['mode'])} | {_model_label(s)} | {_backend_label(s)}, {s['precision']} | "
                     f"{s['threads']} | {s['U']} | "
                     + " | ".join(tcell(s["by_S"][S]) if S in s["by_S"] else "" for S in Ss) + " |")
    else:
        L.append("No devpoint-v0 timing rows.")
    L.append("")

    flagged = [c for c in cells if c["flags"]]
    L += ["## LIVE: seed mean [min, max] per device, model and S", "",
          "Fixed(S), 10 ms deadline. p50 and p99: per seed, in ms; `p50 ×` and `Λ ×`: max/min over seeds. "
          f"Unstable (**U**): per-seed p50 max/min > {UNSTABLE_P50_RATIO:g} or Λ max/min > "
          f"{UNSTABLE_LAMBDA_RATIO:g} (Λ is the figure's axis), or seeds that ran another checkpoint or substep. "
          "The figure of these episodes, position RMSE against B, Λ, m and stale fraction with unstable cells and "
          "superseded sessions left out, is `fig_envelope_shakedown` (rendered by `paper/tools/gen_results.py` "
          "into `paper/generated/`, which is not tracked).", ""]
    if cells:
        L += ["| device (mode) | model | S | U | n | miss rate | Λ | stale frac. | pos. RMSE m | p50 ms | p50 × | "
              "Λ × | p99 ms | flag | runs |",
              "|---|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---|---|---|"]
        for c in cells:
            ratio = "" if c["p50_ratio"] is None else f"{c['p50_ratio']:.2f}"
            lratio = "" if c["lambda_ratio"] is None else f"{c['lambda_ratio']:.2f}"
            L.append(f"| {dm(c['device'], c['mode'])} | {c['model']} | {c['S']} | {c['U']} | {c['n']} | "
                     f"{_range_md(c['miss'])} | {_range_md(c['lambda'])} | {_range_md(c['stale'])} | "
                     f"{_range_md(c['rmse'])} | {' / '.join(_g(v) for v in c['p50_ms'])} | {ratio} | {lratio} | "
                     f"{' / '.join(_g(v, 2) for v in c['p99_ms'])} | {'**U**' if c['flags'] else ''} | "
                     + " ".join(f"`{i}`" for i in c["run_ids"]) + " |")
    else:
        L.append("No devpoint-v0 LIVE rows.")
    L.append("")
    rt, src = replan_ticks(sel["live"])
    L += ["## Flagged cells", "",
          "LIVE (marked in `tab_live_devices`, left out of `fig_envelope_shakedown` and the leave-one-out check):", ""]
    L += [f"- {dm(c['device'], c['mode'])}: {c['model']} S = {c['S']}, U = {c['U']}: " + "; ".join(c["flags"])
          + " (runs " + ", ".join(f"`{i}`" for i in c["run_ids"]) + ")" for c in flagged] or ["- none"]
    L += ["", "The LIVE rules read p50 and Λ (a p95), so interference confined to the slowest 5 % of calls is not "
          "flagged: see the p99 column (single seeds with a p99 several times their p50).", "",
          "Timing, plan (marked † in `tab_timing_devices`; nothing is dropped):", ""]
    tflag = [(s, c) for s in series for c in s["by_S"].values() if timing_flags(c)]
    L += [f"- {dm(s['device'], s['mode'])}: {_model_label(s)}, {_backend_label(s)} {s['precision']}, U = {s['U']}, "
          f"S = {c['S']}: {timing_flags(c)[0]} (`{c['run_id']}`)" for s, c in tflag] or ["- none"]
    marked: dict = defaultdict(set)      # (label, mode) -> marked cells, by their settings without the session
    for s, c in tflag:
        marked[(s["device"], s["mode"])].add((s["model"], s["backend"], s["precision"], s["graphs"], s["substep"],
                                              s["threads"], s["U"], c["S"]))
    persist = []
    for (d, m), keys in sorted(marked.items()):
        status = sess.get((d, m), {}).get("status", "")
        if status.startswith("superseded by "):
            cur = status.removeprefix("superseded by ")
            persist.append(f"{d}: {len(keys & marked.get((d, cur), set()))} of the {len(keys)} marked cells of "
                           f"session {m} are marked again in session {cur}")
    L += ["", "The cause of the timing marks is unknown. A mark that persists in a later session of the same label is "
          "not explained by concurrent work during one session"
          + (": " + "; ".join(persist) + "." if persist else ".")
          + (" Correction 3 in `notes/outputs/discussions/2026-11-14-results-review-and-saturday-plan.md` discusses "
             "the lenovo-cpu marks: likely the CPU threading set-up (torch's default threads, unpinned, on a hybrid "
             "CPU)." if any(d == "lenovo-cpu" for d, _ in marked) else ""), ""]

    L += ["### Replan interval", "",
          f"The LIVE loop replans every replan_ticks = {', '.join(map(str, rt))} ticks "
          f"({', '.join(str(10 * v) for v in rt)} ms; {src}), while Λ and m are measured against the 10 ms tick "
          "deadline. Until a call lands, the loop executes the previous plan, shifted: the ticks between a replan "
          "boundary and the plan's landing execute a plan more than replan_ticks old, so a call of latency L "
          "leaves ⌈L / 10 ms⌉ − 1 of the 5 ticks stale. For a steady latency with 1 < Λ ≤ 5 the stale fraction "
          "is therefore about (⌈Λ⌉ − 1)/5; spread-out latencies usually give less, since Λ is a p95 (compare the "
          "Λ, p50 and stale columns above). What changes at Λ ≈ 5 is that replan boundaries get skipped, so "
          "replanning falls below 20 Hz. The figure's Λ panel marks Λ = replan_ticks (\"replan interval\").", ""]

    steps = grain_steps(series)
    mx = max((c["S"] * c["U"] * ACTION_DIM for c in cells), default=None)
    live_note = ("" if mx is None else f"The LIVE cells reach S·U·4 = {mx:,} at most, "
                 + ("below the threshold. " if mx < GRAIN else "at or above the threshold. "))
    L += ["## The latency step at S·U·4 ≥ 32,768 (review finding B): confirmed, host-side threading", "",
          "The review found a step of about 4 ms in eager GPU plan latency once S·U·4 (the noise elements per "
          "call) reaches 32,768, for both models and every U, and suggested a host-side cause: 32,768 is torch's "
          "intra-op grain size, the timing CLI ran with torch's default threads, and MPPI draws its noise on the "
          "CPU before moving it. **Confirmed on main by 52da88d** (the thread test, 20 against 4 torch threads; "
          "mechanism in `results/diagnostics/grain-step-2026-11-14`): spinning OpenMP workers after the float64 → "
          "float32 noise cast; a passive wait or a numpy-side cast removes the step. So the step belongs to the "
          f"timing set-up, not to the GPU. {live_note}In the devpoint-v0 timing rows, per series, the S pair that "
          "crosses the threshold, its p50 ratio and the median ratio of the series' other S pairs:", ""]
    if steps:
        L += ["| device (mode) | model | backend, precision | threads | U | S → S' | p50 ms | ratio | median other "
              "ratio | series has † | runs |", "|---|---|---|---:|---:|---|---|---:|---:|---|---|"]
        for x in steps:
            s = x["series"]
            other = "" if x["other_median"] is None else f"{x['other_median']:.2f}"
            L.append(f"| {s['device']} ({s['mode']}) | {_model_label(s)} | {_backend_label(s)}, {s['precision']} | "
                     f"{s['threads']} | {s['U']} | {x['S_a']} → {x['S_b']} | {_g(x['p50_a'])} → {_g(x['p50_b'])} | "
                     f"{x['ratio']:.2f} | {other} | {'yes' if x['unstable'] else ''} | "
                     f"`{x['run_ids'][0]}`, `{x['run_ids'][1]}` |")
    else:
        L.append("No series crosses the threshold.")
    L.append("")

    L += ["## Leave-one-unit-out: a pipeline check, never quoted", "",
          "**A pipeline check, never quoted in the paper or on the site.** It shows that the envelope fit and the "
          "leave-one-out code run end to end on real shakedown rows; with three seeds per cell, one protocol and "
          "a handful of units it says nothing about bet L1.", ""]
    for level in ("unit", "board"):
        res = lodo(cells, level=level)
        if res["result"] is None:
            L += [f"- Leave one {level} out ({res['family']}): not computed: {res['note']}."]
            continue
        L += [f"- Leave one {level} out ({res['family']}, current sessions, unstable cells left out, "
              f"{len(res['run_ids'])} episodes): median over held-out {level}s of RMS log error / seed spread = "
              f"{_g(res['median_ratio'])} (pipeline check).", "",
              f"| held-out {level} | n | n train | RMS log err | bias | seed spread | ratio | note |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
        L += [f"| {g} | {v['n']} | {v['n_train']} | {_g(v['rmse_log_err'])} | {_g(v['bias_log'])} | "
              f"{_g(v['seed_spread'])} | {_g(v['ratio'])} | {v['note']} |" for g, v in res["result"].items()]
        L.append("")
    sp = seed_pairing(cells)
    if sp["seeds"] is not None and sp["devices"] is not None:
        L += ["", f"Seed pairing, a note for PREREG (L-13): on these {sp['n']} episodes the log position RMSE varies "
              f"with sd {sp['seeds']:.2f} across seeds within a cell and with sd {sp['devices']:.2f} across devices "
              "at one seed (pooled). Every device runs the same seeds on one reference trajectory, and a seed fixes "
              "MPPI's noise draws (paired across devices), so the leave-one-out denominator (the seed spread) is "
              "mostly seed difficulty, not device noise.", ""]
    L.append("")

    L += ["## Run IDs", "",
          "Every devpoint-v0 row of the manifest, by label: used in the tables, rollout timing (selected, not "
          "tabulated) and superseded.", ""]
    used_t = set(tc.used_run_ids(table))
    plan_t = {c["run_id"] for c in table if c["what"] == "plan"}
    for d in sorted(labels, key=_device_order):
        lv = [r["run_id"] for r in sel["live"] if r.get("device") == d]
        mine = [r["run_id"] for r in sel["timing_rows"] if r.get("device") == d]
        tp = sorted(i for i in mine if i in plan_t)
        tr = sorted(i for i in mine if i in used_t and i not in plan_t)
        old = sorted([r["run_id"] for r in sel["live_superseded"] + sel["live_unusable"] if r.get("device") == d]
                     + [r["run_id"] for r in sel["timing_unused"] if r.get("device") == d])
        L += [f"### {d}", "",
              f"- LIVE ({len(lv)}): " + (" ".join(f"`{i}`" for i in lv) or "none"),
              f"- timing, plan ({len(tp)}): " + (" ".join(f"`{i}`" for i in tp) or "none"),
              f"- timing, rollout ({len(tr)}): " + (" ".join(f"`{i}`" for i in tr) or "none"),
              f"- superseded or unusable ({len(old)}): " + (" ".join(f"`{i}`" for i in old) or "none"), ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--out", default=None, help="write the report here (e.g. results/v2_shakedown.md)")
    ap.add_argument("--base", default=None, help="where the trace directories live (default: the manifest's folder)")
    ap.add_argument("--fig", default=None, help="also write the envelope figure (a .pdf or .png path)")
    a = ap.parse_args(argv)
    man = Path(a.manifest)
    with open(man, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    md = report_md(rows, Path(a.base) if a.base else man.resolve().parent, man.name)
    if a.out:
        out = Path(a.out)
        if out.resolve() == man.resolve():
            raise SystemExit("refusing to overwrite the manifest")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        print(f"wrote {out}")
    else:
        print(md)
    if a.fig:
        f = Path(a.fig)
        paths, ids = figure(live_cells(select(rows)["live"]), f.parent, f.stem, (f.suffix.lstrip(".") or "pdf",))
        print(f"wrote {paths[0]} ({len(ids)} episodes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
