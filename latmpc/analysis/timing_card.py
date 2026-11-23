"""Timing-card summary (L-10c; cell key widened by L-44, review fix A).

    python3 -m latmpc.analysis.timing_card --manifest manifest.csv --device orin-nano --out runs/timing_card/

Reads the ``kind=timing`` rows of one device and writes ``timing_card.{csv,md,tex}``.
Rows (:data:`KEY_FIELDS`): (device, mode, backend, precision, what, model, CUDA graphs, exact substep,
torch threads, trace root, S, U); columns: p50, p95, p99 in ms, Lambda at 100 Hz (= p95 / 10 ms, the
L-09 definition for a 10 ms deadline), J per call (from the row notes; NOT idle-subtracted), idle W of
the same device and power mode (from the ``policy=idle`` row) and the run_id.
A cell recorded more than once keeps the latest run (run_ids start with a timestamp). CUDA graphs is
the ``graphs_used`` note (what ran, not what was asked), the substep the ``exact_dt_sim`` note and the
threads the ``torch_threads`` note: a run that differs in any of them is another cell. (The 5080 card
had kept a devpoint-v0 run and an earlier run with another substep, mode and thread count on one line.)
The trace root (:func:`trace_root`) keeps another session's or script's run of the same settings apart:
a re-run under ``traces/rerun-20261114/`` or a ``run_timing_card.sh --model jepa_p2`` card no longer
replaces a devpoint-v0 cell.
Planner stack (L-10h): a plan row with ``planner=cpp`` in its notes is shown with backend ``<backend>+cpp``
(e.g. ``torch-cpu+cpp``), so the C++ and Python planners never share a cell; rows without the key or with
``planner=python`` keep their backend label and cells as before.
Pure python (no torch), so the paper generator can import it anywhere.

Stage breakdown (L-46): ``--breakdown`` writes ``timing_breakdown.{csv,md}`` from LIVE ``episode`` rows whose
notes carry the ``st_*`` stage keys (:func:`build_breakdown`; rows without them are skipped, never zero-filled).
"""

from __future__ import annotations

import argparse
import csv
import io
import posixpath
from pathlib import Path

DEADLINE_S = 0.010   # DESIGN §1: 100 Hz loop
KEY_FIELDS = ("device", "mode", "backend", "precision", "what", "model", "graphs", "substep", "threads",
              "root", "S", "U")
ID_FIELDS = KEY_FIELDS[:-2]
COLUMNS = KEY_FIELDS + ("p50_ms", "p95_ms", "p99_ms", "lambda_100hz", "j_per_call", "idle_w", "run_id")


def parse_notes(notes: str) -> dict:
    """``"a; k=v; k2=v2"`` -> ``{"k": "v", "k2": "v2"}`` (segments without ``=`` ignored)."""
    out = {}
    for seg in (notes or "").split(";"):
        if "=" in seg:
            k, v = seg.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def trace_root(trace_path: str) -> str:
    """The session directory of a timing trace: run_device_point.sh's ``<root>/<label>/<mode>`` (the part
    before ``/timing/``); for the P-04 grid (``results/timing/<label>/...``) and the other layouts (the Orin
    card's ``traces/<device>/mode<id>[/<model>]``), the trace's directory; "" without a trace."""
    tp = (trace_path or "").replace("\\", "/").removeprefix("./")
    head, sep, _ = tp.partition("/timing/")
    if sep and head and head != "results":
        return head
    return posixpath.dirname(tp)


def cell_key(r: dict, n: dict | None = None) -> tuple | None:
    """The timing cell of a manifest row, in :data:`KEY_FIELDS` order; None when S or U does not
    parse or the notes name no backend (``n``: the parsed notes, if already at hand)."""
    n = parse_notes(r.get("notes", "")) if n is None else n
    S, U = _f(r.get("S")), _f(r.get("U"))
    if S is None or U is None or "backend" not in n:
        return None
    pl = n.get("planner", "") or "python"             # L-10h: a non-Python planner is part of the backend label
    backend = n["backend"] if pl == "python" else f"{n['backend']}+{pl}"
    return (r.get("device", ""), r.get("device_mode", ""), backend, n.get("precision", ""),
            n.get("what", ""), r.get("model", ""), int(n.get("graphs_used", "").strip() == "1"),
            n.get("exact_dt_sim", ""), n.get("torch_threads", ""), trace_root(r.get("trace_path", "")),
            int(S), int(U))


def build_table(rows) -> list[dict]:
    """Manifest rows (dicts of strings) -> table rows sorted by the cell key (:func:`cell_key`)."""
    rows = [r for r in rows if r.get("kind") == "timing"]
    idle: dict[tuple, tuple[str, float]] = {}
    cells: dict[tuple, dict] = {}
    for r in sorted(rows, key=lambda r: r.get("run_id", "")):
        dm = (r.get("device", ""), r.get("device_mode", ""))
        if r.get("policy") == "idle":
            w = _f(r.get("j_per_s"))
            if w is not None:
                idle[dm] = (r["run_id"], w)
            continue
        n = parse_notes(r.get("notes", ""))
        p50, p95, p99 = _f(r.get("p50")), _f(r.get("p95")), _f(r.get("p99"))
        key = cell_key(r, n)
        if None in (p50, p95, p99) or key is None:
            continue
        cells[key] = dict(zip(KEY_FIELDS, key)) | {
            "p50_ms": p50 * 1e3, "p95_ms": p95 * 1e3, "p99_ms": p99 * 1e3, "lambda_100hz": p95 / DEADLINE_S,
            "j_per_call": _f(n.get("j_per_call")), "idle_w": None, "run_id": r["run_id"], "idle_run_id": None}
    out = []
    for key in sorted(cells):
        c = cells[key]
        if (c["device"], c["mode"]) in idle:
            c["idle_run_id"], c["idle_w"] = idle[(c["device"], c["mode"])]
        out.append(c)
    return out


def _fmt(v, nd=3):
    return "" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))


def show(t: dict, field: str) -> str:
    """A key field as printed: CUDA graphs as yes/no, the rest as recorded."""
    return ("yes" if t["graphs"] else "no") if field == "graphs" else str(t[field])


def _values(t: dict) -> list[str]:
    return [_fmt(t["p50_ms"]), _fmt(t["p95_ms"]), _fmt(t["p99_ms"]), _fmt(t["lambda_100hz"], 2),
            _fmt(t["j_per_call"], 4), _fmt(t["idle_w"], 2)]


def _cells(t: dict) -> list[str]:
    return [show(t, f) for f in KEY_FIELDS] + _values(t) + [t["run_id"]]


def to_csv(table) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(COLUMNS)
    for t in table:
        w.writerow(_cells(t))
    return buf.getvalue()


def to_markdown(table) -> str:
    lines = ["| " + " | ".join(COLUMNS) + " |", "|" + "|".join("---" for _ in COLUMNS) + "|"]
    lines += ["| " + " | ".join(_cells(t)) + " |" for t in table]
    return "\n".join(lines) + "\n"


def _tex(s: str) -> str:
    for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("%", r"\%"), ("&", r"\&"), ("#", r"\#")):
        s = s.replace(a, b)
    return s


HEAD = {"device": "device", "mode": "mode", "backend": "backend", "precision": "prec.", "what": "what",
        "model": "model", "graphs": "graphs", "substep": "substep (s)", "threads": "threads",
        "root": "trace root"}


def roots_differ(table) -> bool:
    """True when one device's cells come from more than one trace root (then tables show the root)."""
    seen: dict = {}
    for t in table:
        seen.setdefault(t["device"], set()).add(t["root"])
    return any(len(v) > 1 for v in seen.values())


def to_latex(table) -> str:
    """booktabs fragment (needs ``\\usepackage{booktabs}``); no run_ids (the generator returns them).
    An identity column (device ... threads) holding one value in every row is left out of the body
    and stated once under it (blank when not recorded), so a one-device card stays narrow. The trace
    root is a column only when a device has cells from two roots, and never stated under the table."""
    vary = [f for f in ID_FIELDS if len({show(t, f) for t in table}) > 1 and (f != "root" or roots_differ(table))]
    const = [f for f in ID_FIELDS if f not in vary and f != "root" and table and show(table[0], f)]
    head = [HEAD[f] for f in vary] + ["$S$", "$U$", "p50 (ms)", "p95 (ms)", "p99 (ms)", r"$\Lambda_{100}$",
                                      "J/call", "idle W"]
    lines = [r"\begin{tabular}{" + "l" * len(vary) + "r" * 8 + "}", r"\toprule",
             " & ".join(head) + r" \\", r"\midrule"]
    for t in table:
        lines.append(" & ".join(_tex(c) for c in [show(t, f) for f in vary] + [str(t["S"]), str(t["U"])]
                                + _values(t)) + r" \\")
    if const:
        lines += [r"\midrule", rf"\multicolumn{{{len(head)}}}{{l}}{{Every row: "
                  + "; ".join(f"{HEAD[f]} {_tex(show(table[0], f))}" for f in const) + r".} \\"]
    lines += [r"\bottomrule", r"\end{tabular}", ""]
    return "\n".join(lines)


def write_all(table, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"csv": out / "timing_card.csv", "md": out / "timing_card.md", "tex": out / "timing_card.tex"}
    paths["csv"].write_text(to_csv(table), encoding="utf-8")
    paths["md"].write_text(to_markdown(table), encoding="utf-8")
    paths["tex"].write_text(to_latex(table), encoding="utf-8")
    return paths


def used_run_ids(table) -> list[str]:
    ids = []
    for t in table:
        for k in ("run_id", "idle_run_id"):
            if t.get(k) and t[k] not in ids:
                ids.append(t[k])
    return ids


def plan_rollout_deltas(table) -> list[dict]:
    """L-25: per timing cell that has both a ``what=plan`` and a ``what=rollout`` row (same key otherwise),
    the plan-minus-rollout p50 and p99 in ms (``d50_ms``, ``d99_ms``) with both run_ids."""
    by: dict = {}
    for t in table:
        if t["what"] in ("plan", "rollout"):
            k = tuple(t[f] for f in KEY_FIELDS if f != "what")
            by.setdefault(k, {})[t["what"]] = t
    out = []
    for k in sorted(by):
        p, r = by[k].get("plan"), by[k].get("rollout")
        if p is None or r is None:
            continue
        out.append({f: p[f] for f in KEY_FIELDS if f != "what"} | {
            "plan_p50_ms": p["p50_ms"], "plan_p99_ms": p["p99_ms"], "rollout_p50_ms": r["p50_ms"],
            "rollout_p99_ms": r["p99_ms"], "d50_ms": p["p50_ms"] - r["p50_ms"], "d99_ms": p["p99_ms"] - r["p99_ms"],
            "plan_run_id": p["run_id"], "rollout_run_id": r["run_id"]})
    return out


def delta_summary(deltas) -> dict:
    """Median, min and max of Δ50 and Δ99 over :func:`plan_rollout_deltas` cells (None when empty)."""
    import statistics as _st
    out = {"n": len(deltas)}
    for k in ("d50", "d99"):
        v = [d[f"{k}_ms"] for d in deltas]
        out |= {f"{k}_median": _st.median(v) if v else None, f"{k}_min": min(v, default=None),
                f"{k}_max": max(v, default=None)}
    return out


LIVE_COLUMNS = ("mode", "model", "S", "U", "miss_rate", "lambda", "stale_frac", "rmse_pos_m",
                "rmse_att_deg", "p95_ms", "run_id")


def build_live_table(rows, trace_prefix: str = "") -> list[list[str]]:
    """``kind=episode, clock=LIVE`` rows (G2 evidence; no judgement) as printable cells.

    Reported as recorded: miss_rate (per planner call), Lambda = p95 / deadline, stale_frac (from
    the row notes), RMSE. ``trace_prefix`` keeps only rows whose per-tick log lives under it.
    """
    out = []
    for r in sorted(rows, key=lambda r: (r.get("device_mode", ""), _f(r.get("S")) or 0, r.get("run_id", ""))):
        if r.get("kind") != "episode" or r.get("clock") != "LIVE":
            continue
        if trace_prefix and not r.get("trace_path", "").startswith(trace_prefix):
            continue
        n = parse_notes(r.get("notes", ""))
        p95 = _f(r.get("p95"))
        out.append([r.get("device_mode", ""), r.get("model", ""), _fmt(_f(r.get("S")), 0),
                    _fmt(_f(r.get("U")), 0), _fmt(_f(r.get("miss_rate")), 4), _fmt(_f(r.get("lambda")), 3),
                    n.get("stale_frac", ""), _fmt(_f(r.get("rmse_pos")), 4), _fmt(_f(r.get("rmse_att")), 3),
                    _fmt(None if p95 is None else p95 * 1e3, 2), r.get("run_id", "")])
    return out


def live_markdown(cells) -> str:
    lines = ["| " + " | ".join(LIVE_COLUMNS) + " |", "|" + "|".join("---" for _ in LIVE_COLUMNS) + "|"]
    return "\n".join(lines + ["| " + " | ".join(c) + " |" for c in cells]) + "\n"


# ---- L-46: per-stage breakdown of LIVE calls (keys written by latmpc.runtime.loop.stage_notes)

BD_STAGES = ("prep", "rollout", "cost", "d2h", "other")   # inside the charged latency; they add up to it
BD_OUTSIDE = ("state_in", "action_out")                    # measured, outside the charged latency
BD_KEY = ("device", "mode", "model", "S", "U", "neighbour")
BD_COLUMNS = (BD_KEY + ("n_eps", "n_calls", "stat") + tuple(f"{k}_ms" for k in BD_STAGES)
              + ("call_ms", "other_frac", "fused") + tuple(f"{k}_ms" for k in BD_OUTSIDE) + ("run_ids",))
_BAR = {"prep": "p", "rollout": "R", "cost": "C", "d2h": "d", "other": "."}


def neighbour(contention: str) -> str:
    """The row's contention label as the breakdown's neighbour ("none" when uncontended)."""
    return (contention or "").strip() or "none"


def _num(v) -> str:
    return str(int(v)) if v is not None and float(v).is_integer() else _fmt(v, 1)


def build_breakdown(rows, cells=None, stat: str = "mean") -> list[dict]:
    """LIVE episode rows -> one breakdown per (device, mode, model, S, U, neighbour).

    Each stage is the mean (``stat=mean``) or median (p50/p95) over the cell's episodes of the per-episode ``st_<stage>_<stat>_s``
    (``stat`` mean | p50 | p95; with ``mean`` the stages add up to ``call_ms``, the charged latency, since
    ``other`` is per call the rest). ``cells`` (optional): (model, S, U) tuples to keep, the card's key
    cells; default every cell with stage keys. Rows without ``st_n`` are skipped (rows recorded before L-46
    stay as they were). A stage no row of the cell recorded (``d2h`` on the CPU) stays empty."""
    import statistics as _st
    if stat not in ("mean", "p50", "p95"):
        raise ValueError("stat must be mean, p50 or p95")
    want = None if cells is None else {(str(m), int(S), int(U)) for m, S, U in cells}
    groups: dict = {}
    for r in sorted(rows, key=lambda r: r.get("run_id", "")):
        if r.get("kind") != "episode" or r.get("clock") != "LIVE":
            continue
        n = parse_notes(r.get("notes", ""))
        if "st_n" not in n:
            continue
        S, U = _f(r.get("S")), _f(r.get("U"))
        if S is None or U is None:
            continue
        if want is not None and (r.get("model", ""), int(round(S)), int(round(U))) not in want:
            continue
        key = (r.get("device", ""), r.get("device_mode", ""), r.get("model", ""), S, U,
               neighbour(r.get("contention", "")))
        groups.setdefault(key, []).append((r, n))
    out = []
    order = lambda k: (k[0], k[1], k[2], k[3], k[4], k[5] != "none", k[5])  # noqa: E731
    for key in sorted(groups, key=order):
        g = groups[key]
        t = dict(zip(BD_KEY, key)) | {"n_eps": len(g), "stat": stat,
                                       "n_calls": sum(int(_f(n.get("st_n")) or 0) for _, n in g),
                                       "fused": int(any(n.get("st_fused") == "1" for _, n in g)),
                                       "run_ids": [r["run_id"] for r, _ in g]}
        for k in BD_STAGES + ("call",) + BD_OUTSIDE:
            v = [x for x in (_f(n.get(f"st_{k}_{stat}_s")) for _, n in g) if x is not None]
            agg = _st.fmean if stat == "mean" else _st.median   # means add across episodes; quantiles do not
            t[f"{k}_ms"] = agg(v) * 1e3 if v else None
        t["other_frac"] = (t["other_ms"] / t["call_ms"]) if t["other_ms"] is not None and t["call_ms"] else None
        out.append(t)
    return out


def stacked_bar(t: dict, width: int = 40, full_ms: float = DEADLINE_S * 1e3) -> str:
    """Text stacked bar of one breakdown: ``width`` characters = ``full_ms`` (the 10 ms deadline), one
    letter per stage (p prep, R rollout, C cost, d d2h, . other); ``|`` marks the deadline when the call
    runs past it. Negative ``other`` is not drawn."""
    bar, acc = "", 0.0
    for k in BD_STAGES:
        v = t.get(f"{k}_ms")
        if v is None or v <= 0:
            continue
        acc += v
        bar += _BAR[k] * (int(round(acc / full_ms * width)) - len(bar))
    return bar[:width] + ("|" + bar[width:] if len(bar) > width else "")


def _bd_cells(t: dict) -> list[str]:
    return ([t["device"], t["mode"], t["model"], _num(t["S"]), _num(t["U"]), t["neighbour"], str(t["n_eps"]),
             str(t["n_calls"]), t["stat"]] + [_fmt(t[f"{k}_ms"]) for k in BD_STAGES]
            + [_fmt(t["call_ms"]), _fmt(t["other_frac"]), str(t["fused"])]
            + [_fmt(t[f"{k}_ms"]) for k in BD_OUTSIDE] + [" ".join(t["run_ids"])])


def breakdown_csv(table) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    w.writerow(BD_COLUMNS)
    for t in table:
        w.writerow(_bd_cells(t))
    return buf.getvalue()


def breakdown_markdown(table) -> str:
    """One section per device: a table of stage times (ms) per cell and neighbour, with a stacked bar."""
    cols = [c for c in BD_COLUMNS if c not in ("device", "run_ids")] + ["bar (40 = 10 ms)"]
    lines = []
    for dev in sorted({t["device"] for t in table}):
        lines += [f"### {dev}", "", "| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
        for t in (t for t in table if t["device"] == dev):
            c = _bd_cells(t)[1:-1] + ["`" + stacked_bar(t) + "`"]
            lines.append("| " + " | ".join(c) + " |")
        lines += ["", "Run IDs: " + "; ".join(r for t in table if t["device"] == dev for r in t["run_ids"]), ""]
    lines.append("Stages inside the charged latency: prep, rollout (history encode included), cost (trajectory "
                 "cost and weighting), d2h (CUDA), other (the rest); state_in and action_out are outside it. "
                 "fused = 1: CUDA graphs, rollout holds the trajectory cost. Bar: p prep, R rollout, C cost, d d2h, "
                 ". other.")
    return "\n".join(lines) + "\n"


def write_breakdown(table, out_dir: str | Path) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"csv": out / "timing_breakdown.csv", "md": out / "timing_breakdown.md"}
    paths["csv"].write_text(breakdown_csv(table), encoding="utf-8")
    paths["md"].write_text(breakdown_markdown(table), encoding="utf-8")
    return paths


def _parse_cells(spec: str):
    """``"jepa_p2:256:10,exact:64:10"`` -> [(model, S, U), ...] (None when empty)."""
    out = []
    for item in (spec or "").split(","):
        if item.strip():
            m, S, U = item.strip().rsplit(":", 2)
            out.append((m, int(S), int(U)))
    return out or None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--device", default="orin-nano")
    ap.add_argument("--out", default="runs/timing_card")
    ap.add_argument("--live", action="store_true",
                    help="print the LIVE closed-loop evidence table (episode rows) instead of the timing card")
    ap.add_argument("--trace-prefix", default="", help="with --live: keep rows whose log path starts with this")
    ap.add_argument("--breakdown", action="store_true",
                    help="write the L-46 stage breakdown of LIVE episode rows (st_* notes) instead of the card")
    ap.add_argument("--cells", default="", help="with --breakdown: key cells model:S:U[,model:S:U...] (default all)")
    ap.add_argument("--stat", default="mean", choices=("mean", "p50", "p95"), help="with --breakdown")
    a = ap.parse_args(argv)
    with open(a.manifest, newline="", encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh) if r.get("device") == a.device]
    if a.breakdown:
        bd = build_breakdown(rows, _parse_cells(a.cells), a.stat)
        if not bd:
            print(f"no LIVE episode rows with stage times (st_*) for device {a.device!r} in {a.manifest}")
            return 1
        p = write_breakdown(bd, a.out)
        print(breakdown_markdown(bd))
        print("wrote " + ", ".join(str(v) for v in p.values()))
        return 0
    if a.live:
        cells = build_live_table(rows, a.trace_prefix)
        if not cells:
            print(f"no LIVE episode rows for device {a.device!r} in {a.manifest}")
            return 1
        print(live_markdown(cells))
        return 0
    table = build_table(rows)
    if not table:
        print(f"no kind=timing rows for device {a.device!r} in {a.manifest}")
        return 1
    p = write_all(table, a.out)
    print(to_markdown(table))
    print("wrote " + ", ".join(str(v) for v in p.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
