"""G2 gate (L-25): the device loop, judged from the manifest's device rows.

    python3 -m latmpc.analysis.g2 --manifest manifest.csv --out results/g2.md

The rule (:data:`RULE`) was fixed in code before this verdict was computed; the Orin rows had already been summarised (2026-11-14 six-units note), so the [assume] thresholds are not blind to the data.
WORKPLAN gate table: "L-11: closed-loop tracking at 100 Hz LIVE on the Orin in >= 1 mode; latency traces on
>= 3 devices. Fail -> 50 Hz loop, stated; continue." D-026's R0-R3 C++ rule is superseded by the user's
answer (b); the Python-vs-C++ comparison is L-10h's factor, so cells are split by the ``planner=`` note
(``python`` when the row has none) and never mixed.

Exploratory (D-046): every row this reads is a V2 shakedown row recorded before PREREG.md is frozen. Never
pooled into L-15. Reads the manifest; never writes it.
"""

from __future__ import annotations

import argparse
import csv
import math
import statistics as st
import subprocess
from collections import defaultdict
from pathlib import Path

from latmpc import crash as _crash
from latmpc.analysis import timing_card as tc
from latmpc.analysis.shakedown import CONDITION_NOTES, board_of, latest, notes_of

# --------------------------------------------------------------------------- the rule (fixed first)

ORIN_LABELS = ("orin-nano", "orin-nano-cpu")
DEADLINE_S = tc.DEADLINE_S              # 10 ms, 100 Hz (DESIGN §1)
MIN_SEEDS = 3
MAX_MISS_RATE = 0.10                    # [assume] seed mean
MAX_RMSE_POS_M = 1.0                    # [assume] seed mean, every seed finite
CRASH_POS_ERR_M = _crash.POS_ERR_M      # the shared L-37 rule (latmpc.crash), as analysis/smoke.py
CRASH_TILT_DEG = _crash.TILT_DEG
MIN_UNITS = 3
NOT_DEVICES = ("synthetic-injector",)   # plus every replay-of-* label
DEFAULT_PLANNER = "python"
FAIL_TEXT = "100 Hz is not met; the paper states a 50 Hz loop"

RULE = f"""\
Rule (fixed in code before this verdict was computed; the Orin rows had already been summarised (2026-11-14 six-units note), so the [assume] thresholds are not blind to the data; thresholds marked [assume] are the builder's):

- Rows, Part A: manifest `kind=episode`, `clock=LIVE`, device label {' or '.join(f'`{d}`' for d in ORIN_LABELS)}
  (any device_mode), the 10 ms deadline (100 Hz). Latest run per (device, mode, model, planner, protocol,
  arm, S, U, seed); the planner is the `planner=` note (`{DEFAULT_PLANNER}` when absent), protocol and arm the
  notes of those names ("" when absent), so rows of different set-ups are never one cell.
- A cell (device, mode, model, planner, protocol, arm, S, U) **tracks** iff all of:
  (1) >= {MIN_SEEDS} seeds; (2) the seeds agree on the notes {', '.join(f'`{k}`' for k in CONDITION_NOTES)}
  (shakedown.CONDITION_NOTES); (3) no crashed episode, by the shared L-37 rule (`latmpc.crash.row_status`):
  the row's `crashed=` note where the loop wrote one (non-finite state, position error > {CRASH_POS_ERR_M:g} m or
  tilt > {CRASH_TILT_DEG:g} deg at a logged tick); otherwise a missing or non-finite `rmse_pos`, or a non-finite
  `rmse_att` (a non-finite state makes both NaN), or, where the per-tick log (`trace_path`) exists, any missing or non-finite
  `pos_err` or a `pos_err` > {CRASH_POS_ERR_M:g} m, and a `tilt_deg` > {CRASH_TILT_DEG:g} deg where the log has that
  column (logs before 2026-11-16 do not, so their tilt is not checked; the 2026-11-14 verdict is unchanged); (4) seed-mean miss rate <= {MAX_MISS_RATE:g}
  [assume]; (5) seed-mean position RMSE <= {MAX_RMSE_POS_M:g} m [assume].
- **Part A** passes iff >= 1 cell tracks (in >= 1 mode).
- **Part B** passes iff rows with an existing trace file (`kind=timing`, or `kind=episode` with
  `clock=LIVE`) exist on >= {MIN_UNITS} distinct physical units. Physical unit = shakedown.board_of(label)
  (`orin-nano` and `orin-nano-cpu` are one unit; `rtx5080`, `lenovo-cpu` and `desktop-x86` are one machine);
  `replay-of-*` and {', '.join(f'`{d}`' for d in NOT_DEVICES)} do not count.
- **G2 = PASS iff A and B.** Otherwise FAIL: "{FAIL_TEXT}".
- The verdict uses all rows above, which are V2 shakedown rows (exploratory, D-046). It is also reported on
  the rows that carry `ref_kernels=` only (L-47: rows without it flew the 0.34 m/s DEFAULT_KERNELS
  references, not the calibrated 2.0 m/s ones).
"""


def _f(x):
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _int(x):
    v = _f(x)
    return None if v is None else int(round(v))


def planner_of(r: dict) -> str:
    return notes_of(r).get("planner", "") or DEFAULT_PLANNER


def is_orin_live(r: dict) -> bool:
    return r.get("kind") == "episode" and r.get("clock") == "LIVE" and r.get("device") in ORIN_LABELS


def live_key(r: dict) -> tuple:
    n = notes_of(r)
    return (r.get("device", ""), r.get("device_mode", ""), r.get("model", ""), planner_of(r),
            n.get("protocol", ""), n.get("arm", ""), _int(r.get("S")), _int(r.get("U")))


def _resolve(tp: str, base: Path | None) -> Path | None:
    if not tp or base is None:
        return None
    p = Path(tp)
    return p if p.is_absolute() else Path(base) / p


def log_crash(path: Path | None) -> tuple[bool | None, str]:
    """(crashed, reason) from a per-tick log; (None, why) when there is no log to read
    (:func:`latmpc.crash.check_log`)."""
    return _crash.check_log(path)


def episode_crash(r: dict, base: Path | None) -> tuple[bool, str, bool]:
    """-> (crashed, reason, judged_by_rule): the last is True when the loop's ``crashed=`` note or
    the per-tick log decided it (:func:`latmpc.crash.row_status`)."""
    c, why, src = _crash.row_status(r, base)
    return bool(c), why, src in ("notes", "log", "log_no_tilt")


def _mean(vals):
    v = [x for x in vals if x is not None]
    return st.fmean(v) if v else None


def judge_cell(rows: list[dict], base: Path | None) -> dict:
    rows = sorted(rows, key=lambda r: (_int(r.get("seed")) or 0, r.get("seed", "")))
    seeds = sorted({r.get("seed", "") for r in rows})
    eps = [episode_crash(r, base) for r in rows]
    c = {"n": len(seeds), "seeds": seeds, "run_ids": [r["run_id"] for r in rows],
         "miss": _mean([_f(r.get("miss_rate")) for r in rows]),
         "lambda": _mean([_f(r.get("lambda")) for r in rows]),
         "stale": _mean([_f(notes_of(r).get("stale_frac")) for r in rows]),
         "rmse": _mean([_f(r.get("rmse_pos")) for r in rows]),
         "rmse_max": max((v for v in (_f(r.get("rmse_pos")) for r in rows) if v is not None), default=None),
         "n_crash": sum(e[0] for e in eps), "n_log": sum(e[2] for e in eps),
         "crash_reasons": [f"{r['run_id']}: {e[1]}" for r, e in zip(rows, eps) if e[0]],
         "ref_kernels": sorted({notes_of(r).get("ref_kernels", "") for r in rows})}
    fails = []
    if c["n"] < MIN_SEEDS:
        fails.append(f"{c['n']} seeds < {MIN_SEEDS}")
    for k in CONDITION_NOTES:
        vals = sorted({notes_of(r).get(k, "") for r in rows})
        if len(vals) > 1:
            fails.append(f"seeds differ in {k}")
    if c["n_crash"]:
        fails.append(f"{c['n_crash']} crashed episode(s)")
    if c["miss"] is None or c["miss"] > MAX_MISS_RATE:
        fails.append("miss rate " + ("missing" if c["miss"] is None else f"{c['miss']:.3g} > {MAX_MISS_RATE:g}"))
    if c["rmse"] is None or c["rmse"] > MAX_RMSE_POS_M:
        fails.append("pos RMSE " + ("missing" if c["rmse"] is None else f"{c['rmse']:.3g} m > {MAX_RMSE_POS_M:g} m"))
    c["fails"] = fails
    # sensitivity (critic, L-25): "tracking" read as no crash + seed-mean RMSE <= MAX_RMSE_POS_M only
    c["tracks_no_miss"] = (c["n_crash"] == 0 and c["rmse"] is not None and c["rmse"] <= MAX_RMSE_POS_M)
    c["tracks"] = not fails
    return c


def part_a(rows, base: Path | None) -> dict:
    live = [r for r in rows if is_orin_live(r)]
    kept, old = latest(live, lambda r: live_key(r) + (r.get("seed", ""),))
    groups: dict = defaultdict(list)
    for r in kept:
        groups[live_key(r)].append(r)
    cells = []
    for k in sorted(groups, key=lambda k: tuple("" if v is None else str(v).zfill(6) for v in k)):
        c = judge_cell(groups[k], base)
        c.update(zip(("device", "mode", "model", "planner", "protocol", "arm", "S", "U"), k))
        cells.append(c)
    return {"cells": cells, "superseded": sorted(r["run_id"] for r in old),
            "pass": any(c["tracks"] for c in cells),
            "no_miss": [c for c in cells if c["tracks_no_miss"]],
            "modes": sorted({(c["device"], c["mode"]) for c in cells if c["tracks"]})}


def counts_as_device(label: str) -> bool:
    return bool(label) and not label.startswith("replay-of-") and label not in NOT_DEVICES


def part_b(rows, base: Path | None) -> dict:
    units: dict = defaultdict(lambda: {"labels": set(), "timing": [], "live": [], "missing": 0})
    for r in rows:
        if not (r.get("kind") == "timing" or (r.get("kind") == "episode" and r.get("clock") == "LIVE")):
            continue
        d = r.get("device", "")
        if not counts_as_device(d):
            continue
        u = units[board_of(d)]
        p = _resolve(r.get("trace_path", ""), base)
        if p is None or not p.is_file():
            u["missing"] += 1
            continue
        u["labels"].add(d)
        u["timing" if r["kind"] == "timing" else "live"].append(r["run_id"])
    out = {k: v for k, v in units.items() if v["timing"] or v["live"]}
    return {"units": dict(sorted(out.items())), "pass": len(out) >= MIN_UNITS,
            "without_trace": {k: v["missing"] for k, v in sorted(units.items()) if v["missing"]}}


def evaluate(rows, base: Path | None) -> dict:
    rows = list(rows)
    a, b = part_a(rows, base), part_b(rows, base)
    rk_rows = [r for r in rows if not is_orin_live(r) or "ref_kernels" in notes_of(r)]
    rk_live = [r for r in rows if is_orin_live(r) and "ref_kernels" in notes_of(r)]
    a_rk = part_a(rk_rows, base) if rk_live else None
    orin_t = [r for r in rows if r.get("kind") == "timing" and r.get("device") in ORIN_LABELS]
    return {"A": a, "B": b, "pass": a["pass"] and b["pass"], "A_ref_kernels": a_rk,
            "n_live_ref_kernels": len(rk_live), "n_live": sum(1 for r in rows if is_orin_live(r)),
            "deltas": tc.plan_rollout_deltas(tc.build_table(orin_t)),
            "plan_p95": [t for t in tc.build_table(orin_t) if t["what"] == "plan"]}


# --------------------------------------------------------------------------- report

def _g(v, nd=3) -> str:
    return "–" if v is None else (f"{v:.{nd}g}" if v else "0")


def _ids(ids, k=3) -> str:
    ids = sorted(ids)
    if len(ids) <= k:
        return " ".join(f"`{i}`" for i in ids)
    return f"`{ids[0]}` … `{ids[-1]}` ({len(ids)})"


def manifest_commit(man: Path) -> str:
    try:
        out = subprocess.run(["git", "log", "-1", "--format=%h %cs", "--", man.name], cwd=man.resolve().parent,
                             capture_output=True, text=True, timeout=20)
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def verdict_line(res: dict) -> str:
    if res["pass"]:
        return "**G2 = PASS** (Part A and Part B pass)."
    why = [p for p in ("A", "B") if not res[p]["pass"]]
    return f"**G2 = FAIL** (Part {' and '.join(why)} fails): {FAIL_TEXT}."


def render(res: dict, *, manifest_label: str = "manifest.csv", commit: str = "unknown") -> str:
    a, b = res["A"], res["B"]
    L = ["# G2 gate: the device loop (L-25)", "", RULE,
         "## Verdict", "", verdict_line(res), "",
         "**Exploratory**: every row is a V2 shakedown row recorded by hand before PREREG.md is frozen (D-046); "
         "never pooled into L-15. Applied at once (D-033: mechanical, 48 h overrule window).", "",
         f"- Part A (Orin LIVE at 100 Hz, >= 1 mode): **{'pass' if a['pass'] else 'fail'}**: "
         f"{sum(c['tracks'] for c in a['cells'])} of {len(a['cells'])} cells track"
         + (f", in {', '.join(f'{d} ({m})' for d, m in a['modes'])}" if a["modes"] else "") + ".",
         f"- Part B (traces on >= {MIN_UNITS} physical units): **{'pass' if b['pass'] else 'fail'}**: "
         f"{len(b['units'])} units ({', '.join(b['units'])}).", ""]
    lam = [c["lambda"] for c in a["cells"] if c["lambda"] is not None]
    fast = min(res["plan_p95"], key=lambda t: t["p95_ms"], default=None)
    L += ["### Not gated: the 50 Hz fallback", "",
          "The gate's fail branch states a 50 Hz loop; these rows do not test one. "
          + (f"The lowest seed-mean Λ of an Orin LIVE cell is {_g(min(lam))} (p95 ≈ {_g(10 * min(lam))} ms), so no "
             "recorded LIVE cell would meet a 20 ms deadline either. " if lam else "")
          + (f"The lowest Orin `what=plan` p95 in the timing rows is {_g(fast['p95_ms'])} ms ({fast['device']}, "
             f"{fast['backend']} {fast['precision']}, S = {fast['S']}, U = {fast['U']}, `{fast['run_id']}`); "
             "no Orin LIVE row through that backend is in the manifest yet (L-11 open)." if fast else ""), ""]
    nm = a["no_miss"]
    nm_pass = bool(nm) and b["pass"]
    L += ["### Sensitivity: tracking without the miss-rate criterion", "",
          f"Read \"tracking\" as no crashed episode and seed-mean position RMSE <= {MAX_RMSE_POS_M:g} m only (no "
          f"miss-rate criterion; seed count and conditions not checked): {len(nm)} cell(s) track"
          + (": " + "; ".join(f"{c['device']} ({c['mode']}) {c['model']} S = {c['S']}, U = {c['U']} "
                              f"(RMSE {_g(c['rmse'])} m, miss rate {_g(c['miss'])})" for c in nm) if nm else "")
          + f", so G2 would be **{'PASS' if nm_pass else 'FAIL'}**. "
          + ("The FAIL above rests on the miss-rate criterion: every planning call of these cells exceeds the "
             "10 ms deadline, so the 100 Hz loop runs on stale plans. This is the point the user may overrule "
             "within the 48 h window (D-033). Those cells flew the slow 0.34 m/s references (L-47)."
             if nm_pass and not res["pass"] else ""), ""]
    ak = res["A_ref_kernels"]
    L += ["### Reference speed (L-47)", ""]
    if ak is None:
        L += [f"None of the {res['n_live']} Orin LIVE rows carries `ref_kernels=`: all of them tracked the slow "
              "DEFAULT_KERNELS references (mean 0.339 m/s, `results/ref_calibration.md`), not the calibrated "
              "2.0 m/s ones of the training data and method. Part A on calibrated references is **not judged**; "
              "the verdict above rests on slow-reference rows and is exploratory.", ""]
    else:
        L += [f"{res['n_live_ref_kernels']} of {res['n_live']} Orin LIVE rows carry `ref_kernels=`. Part A on those "
              f"rows only: **{'pass' if ak['pass'] else 'fail'}** ({sum(c['tracks'] for c in ak['cells'])} of "
              f"{len(ak['cells'])} cells track). G2 on them: "
              f"**{'PASS' if ak['pass'] and b['pass'] else 'FAIL'}**.", ""]
    L += ["## Part A: Orin LIVE cells", "",
          "Seed means; Λ = p95 / 10 ms; stale = fraction of ticks executing a plan older than one replan period; "
          "crashes as the rule; `logs` = episodes judged by the loop's `crashed=` note or their per-tick log.", "",
          "| device | mode | model | planner | protocol | arm | S | U | n | miss rate | Λ | stale frac. | pos. RMSE m "
          "(max seed) | crashes | logs | ref_kernels | tracks | why not | runs |",
          "|---|---|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|---|---|"]
    for c in a["cells"]:
        L.append(f"| {c['device']} | {c['mode']} | {c['model']} | {c['planner']} | {c['protocol'] or '–'} | "
                 f"{c['arm'] or '–'} | {c['S']} | {c['U']} | {c['n']} | {_g(c['miss'])} | {_g(c['lambda'])} | "
                 f"{_g(c['stale'])} | {_g(c['rmse'])} ({_g(c['rmse_max'])}) | {c['n_crash']} | "
                 f"{c['n_log']}/{len(c['run_ids'])} | {', '.join(v or '(none)' for v in c['ref_kernels'])} | "
                 f"{'**yes**' if c['tracks'] else 'no'} | {'; '.join(c['fails'])} | "
                 + " ".join(f"`{i}`" for i in c["run_ids"]) + " |")
    if not a["cells"]:
        L.append("| (no Orin LIVE rows) |" + " |" * 18)
    crashes = [x for c in a["cells"] for x in c["crash_reasons"]]
    L += ["", "Crashed episodes: " + ("; ".join(crashes) if crashes else "none") + ".",
          f"Superseded Orin LIVE runs (not used): {_ids(a['superseded']) if a['superseded'] else 'none'}.", ""]
    L += ["## Part B: physical units with traces", "",
          "| unit (board_of) | labels | timing rows | LIVE rows | run IDs |", "|---|---|---:|---:|---|"]
    for u, v in b["units"].items():
        L.append(f"| {u} | {', '.join(sorted(v['labels']))} | {len(v['timing'])} | {len(v['live'])} | "
                 f"{_ids(v['timing'] + v['live'])} |")
    if b["without_trace"]:
        L += ["", "Rows whose trace file is missing (not counted): "
              + ", ".join(f"{u} {n}" for u, n in b["without_trace"].items()) + "."]
    L += ["", "## Plan vs rollout: Δ50 / Δ99 on the Orin timing rows", "",
          "Δ = plan quantile − rollout quantile of the same timing cell (ms): the planner's overhead beyond the "
          "rollout (noise, cost, weighting, transfers). Reported, not gated. Plan and rollout are separate runs: "
          "negative Δ (seen on orin-nano-cpu, torch-cpu) is between-run CPU noise, not a planner speed-up.", ""]
    if res["deltas"]:
        L += ["| device | mode | model | backend | prec. | graphs | trace root | S | U | plan p50 / p99 | "
              "rollout p50 / p99 | Δ50 | Δ99 | runs (plan, rollout) |",
              "|---|---|---|---|---|---|---|---:|---:|---|---|---:|---:|---|"]
        for d in res["deltas"]:
            L.append(f"| {d['device']} | {d['mode']} | {d['model']} | {d['backend']} | {d['precision']} | "
                     f"{'yes' if d['graphs'] else 'no'} | `{d['root']}` | {d['S']} | {d['U']} | {_g(d['plan_p50_ms'])} / "
                     f"{_g(d['plan_p99_ms'])} | {_g(d['rollout_p50_ms'])} / {_g(d['rollout_p99_ms'])} | "
                     f"{_g(d['d50_ms'])} | {_g(d['d99_ms'])} | `{d['plan_run_id']}`, `{d['rollout_run_id']}` |")
        s = tc.delta_summary(res["deltas"])
        L += ["", f"Over {s['n']} cells: Δ50 median {_g(s['d50_median'])} ms [min {_g(s['d50_min'])}, max "
              f"{_g(s['d50_max'])}]; Δ99 median {_g(s['d99_median'])} ms [min {_g(s['d99_min'])}, max "
              f"{_g(s['d99_max'])}]."]
    else:
        L.append("No Orin timing cell has both a plan and a rollout row.")
    L += ["", "## Regenerate", "",
          "```", "cd experiments/latent-mpc",
          f"python3 -m latmpc.analysis.g2 --manifest {manifest_label} --out results/g2.md",
          "python3 -m unittest tests.test_g2 -v", "```", "",
          f"Manifest: `{manifest_label}` at commit {commit}.", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--manifest", default="manifest.csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--base", default=None, help="where trace paths resolve (default: the manifest's folder)")
    a = ap.parse_args(argv)
    man = Path(a.manifest)
    with open(man, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    res = evaluate(rows, Path(a.base) if a.base else man.resolve().parent)
    md = render(res, manifest_label=man.name, commit=manifest_commit(man))
    if a.out:
        out = Path(a.out)
        if out.resolve() == man.resolve():
            raise SystemExit("refusing to overwrite the manifest")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(md, encoding="utf-8")
        print(f"wrote {out}")
    print(verdict_line(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
