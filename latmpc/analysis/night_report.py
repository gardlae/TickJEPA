"""Morning report of one night plan (the final week).

Every night of the final week runs one plan file ``nights/<YYYY-MM-DD>-<device>.yaml``. In the
morning this module reads the plan and ``manifest.csv`` and says whether the night did what the plan
said: for every grid job, the rows the manifest holds for that grid (found by the grid's frozen
``sweep_grid`` hash, looked up in ``configs/PREREG.md``), how many arrived in the night window, what is
missing, and what looks wrong (dirty rows, a slow plant, the wrong clock mode). Shell jobs are listed
but not checked.

Plan file (:func:`load_plan` validates it and raises ``ValueError`` naming the first problem)::

    night: "2026-11-23"          # evening date, Pacific
    device: pi5                  # pi5 | orin | laptop | 5080 | cloud
    runs_on: laptop              # laptop | orin | 5080
    title: "A5 in-between pilot on the Pi 5: 60 flights"
    purpose: "one or two sentences"
    cap_min: 60
    decision: null               # or e.g. "D-068 (a)"
    seals: []                    # list of file paths
    expect: {clocks: fixed, plant_rt: [0.95, 1.05]}   # clocks: fixed | unknown (unknown = not checked)
    jobs:                                              # may be empty while a plan waits for its grids
      - {kind: pi5_episodes, grid: configs/sweep/esc2_pilot_pi5.yaml, threads: 3, rows: 60, mode: null}
      - {kind: sweep, grid: configs/sweep/pilot_orin_gpu.yaml, threads: 4, rows: 60, args: "--plant-rt-min 0.95"}
      - {kind: shell, name: release-test, command: "make test", rows: 0}
    morning: ["60 of 60 rows, 0 failed"]
    next: "text"

``kind`` is one of ``pi5_episodes``, ``episodes``, ``sweep``, ``laptop_pilot``, ``grid``, ``shell``. Jobs with
a ``grid`` are grid jobs (every kind but ``shell`` needs one); ``rows`` is the expected manifest row count of
that grid; ``args`` (optional text) is passed to the job's command by ``tools/night.sh`` and only echoed here.
``count: new`` (default ``all``) judges the job on the night window's rows only: completeness is new >= rows,
and the plant_rt, dirty, overrun and clocks facts cover those rows; the grid's earlier rows are listed as
"earlier rows: N (not judged)". This is for a re-fly night (D-068), whose old slow rows stay in the manifest. ``kind: grid`` is report-only: nothing runs for it, another job produced its rows (``laptop_pilot
--track esc2`` flies two grids in one invocation, so a plan lists one ``laptop_pilot`` job and one ``grid``
job for the second grid); the morning counts it exactly like any grid job. A grid
``configs/sweep/<stem>.yaml`` maps to the row ``| `configs/prereg/<stem>.yaml` | `<12 hex>` | ...`` of
PREREG.md (:func:`grid_hashes`); a stem with no row is reported as "no hash row (not frozen)" and its
rows count 0.

Manifest facts used (``latmpc.manifest.COLUMNS``; ``notes`` is ``k=v; k2=v2; ...`` as in
``latmpc.analysis.timing_card.parse_notes``, re-implemented here so that nothing beyond the standard
library and yaml is imported): ``sweep_grid`` picks the episode rows of a grid; the run_id's first eight
digits (``YYYYMMDD``, local time of the producing machine) place a row in the night window (the night's
day or the next); ``dirty``; ``git_commit``; ``model``, ``lambda``, ``miss_rate``; the notes ``crashed``,
``sim_overruns``, ``planner_nonfinite_tick``, ``clocks``, ``sweep_T_s``, ``loop_unix0``, ``loop_unix1``.

The plant's real-time ratio is reported as **sim/wall**, ``sweep_T_s / (loop_unix1 - loop_unix0)``, so
that 1.0 is real time and 0.5 is the half-speed plant of D-064 (the paper's tables quote wall/sim). A
``plant_rt`` note, when a row carries one, is taken as already sim/wall. Rows with a
``planner_nonfinite_tick`` note (the planner stopped early, A2) are counted but left out of the ratio.
Anomalies: dirty rows, LIVE rows with a ratio outside ``expect.plant_rt``, rows whose ``clocks`` note
differs from ``expect.clocks`` (unless that is ``unknown``), a grid without a hash row, and a plan with no jobs. Crashes, overruns, non-finite planner
ticks, re-flies beyond the expected count and several commits are reported but are not anomalies
(overruns occur on healthy real-time rows; re-flies are how D-064 and D-067 were applied).

Verdict: ``COMPLETE`` (every grid job has total >= expected and nothing is flagged), ``INCOMPLETE``
(rows missing; anomalies are still listed) or ``COMPLETE WITH ANOMALIES``; exit codes 0, 1, 2.

    python3 -m latmpc.analysis.night_report --plan nights/2026-11-23-pi5.yaml --manifest manifest.csv \\
        [--prereg configs/PREREG.md] [--out results/nights/2026-11-23-pi5.md] [--json PATH]
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

from latmpc.manifest import COLUMNS

EXPERIMENT_DIR = Path(__file__).resolve().parents[2]
DEFAULT_PREREG = EXPERIMENT_DIR / "configs" / "PREREG.md"

DEVICES = ("pi5", "orin", "laptop", "5080", "cloud")
RUNS_ON = ("laptop", "orin", "5080")
KINDS = ("pi5_episodes", "episodes", "sweep", "laptop_pilot", "grid", "shell")
PLAN_KEYS = frozenset({"night", "device", "runs_on", "title", "purpose", "cap_min", "decision", "seals",
                       "expect", "jobs", "morning", "next"})
PLAN_OPTIONAL = frozenset({"decision", "seals", "expect"})
JOB_KEYS = frozenset({"kind", "grid", "threads", "rows", "mode", "name", "command", "args", "count"})
COUNTS = ("all", "new")             # ``count``: judge every row of the grid, or the night window's rows only
CLOCKS_UNCHECKED = "unknown"        # ``expect.clocks: unknown`` (the cloud, shell-only nights): no clock check
EXPECT_KEYS = frozenset({"clocks", "plant_rt"})
REQUIRED_COLUMNS = ("run_id", "kind", "git_commit", "dirty", "device", "model", "clock", "lambda",
                    "miss_rate", "notes")
VERDICT_EXIT = {"COMPLETE": 0, "INCOMPLETE": 1, "COMPLETE WITH ANOMALIES": 2}
NOT_FROZEN = "no hash row (not frozen)"

_HASH_ROW = re.compile(r"^\|\s*`configs/prereg/(?P<stem>[^`/]+)\.yaml`\s*\|\s*`(?P<hash>[0-9a-f]{12})`\s*\|")
_RUN_DAY = re.compile(r"^(\d{8})-\d{6}-")


# --------------------------------------------------------------------------- the plan

def load_plan(path: str | Path) -> dict:
    """The plan file at ``path``, validated (``ValueError`` names the first problem)."""
    path = Path(path)
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh)
    return validate_plan(raw, str(path))


def validate_plan(raw: Any, where: str = "plan") -> dict:
    """``raw`` (a parsed plan) as a normalised dict; ``ValueError`` with ``where`` on the first problem."""
    if not isinstance(raw, Mapping):
        raise ValueError(f"{where}: the plan must be a mapping, got {type(raw).__name__}")
    missing = sorted(PLAN_KEYS - PLAN_OPTIONAL - set(raw))
    if missing:
        raise ValueError(f"{where}: missing keys {missing}")
    unknown = sorted(set(raw) - PLAN_KEYS)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}; allowed {sorted(PLAN_KEYS)}")
    plan = {
        "night": _night_str(raw["night"], f"{where}: night"),
        "device": _one_of(raw["device"], DEVICES, f"{where}: device"),
        "runs_on": _one_of(raw["runs_on"], RUNS_ON, f"{where}: runs_on"),
        "title": _text(raw["title"], f"{where}: title"),
        "purpose": _text(raw["purpose"], f"{where}: purpose"),
        "cap_min": _positive_number(raw["cap_min"], f"{where}: cap_min"),
        "decision": None if raw.get("decision") is None else _text(raw["decision"], f"{where}: decision"),
        "seals": _str_list(raw.get("seals") or [], f"{where}: seals"),
        "expect": validate_expect(raw.get("expect") or {}, f"{where}: expect"),
        "morning": _str_list(raw["morning"], f"{where}: morning"),
        "next": "" if raw["next"] is None else _text(raw["next"], f"{where}: next"),
    }
    jobs = raw["jobs"]
    if jobs is None:
        jobs = []
    if not isinstance(jobs, list):
        raise ValueError(f"{where}: jobs must be a list (empty for a plan that has nothing to run yet)")
    plan["jobs"] = [validate_job(j, f"{where}: jobs[{i}]") for i, j in enumerate(jobs)]
    return plan


def validate_expect(exp: Any, where: str) -> dict:
    """``expect`` normalised: optional ``clocks`` (text) and ``plant_rt`` ([low, high], sim/wall)."""
    if not isinstance(exp, Mapping):
        raise ValueError(f"{where} must be a mapping")
    unknown = sorted(set(exp) - EXPECT_KEYS)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}; allowed {sorted(EXPECT_KEYS)}")
    out: dict = {}
    if exp.get("clocks") is not None:
        out["clocks"] = _text(exp["clocks"], f"{where}.clocks")
    rt = exp.get("plant_rt")
    if rt is not None:
        ok = isinstance(rt, (list, tuple)) and len(rt) == 2 and all(_is_number(x) for x in rt) and rt[0] < rt[1]
        if not ok:
            raise ValueError(f"{where}.plant_rt must be [low, high] with low < high, got {rt!r}")
        out["plant_rt"] = [float(rt[0]), float(rt[1])]
    return out


def validate_job(job: Any, where: str) -> dict:
    """One job normalised to every JOB_KEYS key; a shell job needs ``command``, any other kind a ``grid``
    and ``rows``."""
    if not isinstance(job, Mapping):
        raise ValueError(f"{where}: a job must be a mapping")
    unknown = sorted(set(job) - JOB_KEYS)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}; allowed {sorted(JOB_KEYS)}")
    kind = _one_of(job.get("kind"), KINDS, f"{where}: kind")
    out = {"kind": kind, "grid": None, "threads": None, "rows": 0, "mode": None, "name": None, "command": None,
           "args": None, "count": _one_of(job.get("count", "all"), COUNTS, f"{where}: count")}
    if kind == "shell":
        out["command"] = _text(job.get("command"), f"{where}: command (a shell job needs one)")
        if job.get("grid") is not None:
            raise ValueError(f"{where}: a shell job has no grid")
    else:
        grid = _text(job.get("grid"), f"{where}: grid (a {kind} job needs one)")
        if not grid.endswith(".yaml"):
            raise ValueError(f"{where}: grid must be a .yaml path, got {grid!r}")
        out["grid"] = grid
        if "rows" not in job:
            raise ValueError(f"{where}: rows (the expected manifest row count) is required for a grid job")
        if job.get("command") is not None:
            out["command"] = _text(job["command"], f"{where}: command")
    rows = job.get("rows", 0)
    if rows is None:
        rows = 0
    if isinstance(rows, bool) or not isinstance(rows, int) or rows < 0:
        raise ValueError(f"{where}: rows must be a non-negative integer, got {rows!r}")
    out["rows"] = rows
    threads = job.get("threads")
    if threads is not None:
        if isinstance(threads, bool) or not isinstance(threads, int) or threads < 1:
            raise ValueError(f"{where}: threads must be a positive integer, got {threads!r}")
        out["threads"] = threads
    for k in ("mode", "name", "args"):
        if job.get(k) is not None:
            out[k] = _text(job[k], f"{where}: {k}")
    return out


def _night_str(x: Any, where: str) -> str:
    """``YYYY-MM-DD`` (YAML may already have parsed an unquoted date)."""
    if isinstance(x, dt.datetime):
        x = x.date()
    if isinstance(x, dt.date):
        return x.isoformat()
    if isinstance(x, str):
        try:
            return dt.date.fromisoformat(x).isoformat()
        except ValueError:
            pass
    raise ValueError(f"{where} must be a YYYY-MM-DD date, got {x!r}")


def _one_of(x: Any, allowed: Sequence[str], where: str) -> str:
    s = str(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else x   # ``device: 5080``
    if not isinstance(s, str) or s not in allowed:
        raise ValueError(f"{where} must be one of {list(allowed)}, got {x!r}")
    return s


def _text(x: Any, where: str) -> str:
    if not isinstance(x, str) or not x.strip():
        raise ValueError(f"{where} must be non-empty text, got {x!r}")
    return x


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _positive_number(x: Any, where: str) -> float | int:
    if not _is_number(x) or x <= 0:
        raise ValueError(f"{where} must be a positive number, got {x!r}")
    return x


def _str_list(x: Any, where: str) -> list[str]:
    if not isinstance(x, list) or not all(isinstance(s, str) for s in x):
        raise ValueError(f"{where} must be a list of strings, got {x!r}")
    return list(x)


# --------------------------------------------------------------------------- hashes and rows

def grid_hashes(prereg_md_path: str | Path) -> dict[str, str]:
    """``{stem: config hash}`` from the table rows ``| `configs/prereg/<stem>.yaml` | `<12 hex>` | ...`` of
    PREREG.md (bullet mentions are not rows; the first row of a stem wins), then of any open amendment draft
    ``PREREG-A*-draft.md`` beside it, as night.sh's hash_row reads them (00b6e5cf; A7 was such a draft from 2026-11-25
    until it moved into PREREG.md section 10 on 2026-11-27)."""
    p = Path(prereg_md_path)
    out: dict[str, str] = {}
    for path in [p, *sorted(p.parent.glob("PREREG-A*-draft.md"))]:
        if path != p and not path.is_file():
            continue
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                m = _HASH_ROW.match(line)
                if m:
                    out.setdefault(m.group("stem"), m.group("hash"))
    return out


def grid_stem(grid_path: str) -> str:
    """``configs/sweep/esc2_pilot_pi5.yaml`` -> ``esc2_pilot_pi5``."""
    return Path(grid_path).stem


def read_rows(manifest_path: str | Path) -> list[dict[str, str]]:
    """Every manifest row as a dict of strings; ``ValueError`` if the header lacks a column this report uses."""
    with open(manifest_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = reader.fieldnames or []
        missing = [c for c in REQUIRED_COLUMNS if c not in header]
        if missing:
            raise ValueError(f"{manifest_path}: manifest header lacks {missing} (expected latmpc.manifest.COLUMNS, "
                             f"{len(COLUMNS)} columns)")
        return [dict(r) for r in reader]


def parse_notes(notes: str | None) -> dict[str, str]:
    """``"a; k=v; k2=v2"`` -> ``{"k": "v", "k2": "v2"}`` (segments without ``=`` ignored), as timing_card.parse_notes."""
    out: dict[str, str] = {}
    for seg in (notes or "").split(";"):
        if "=" in seg:
            k, v = seg.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def run_day(run_id: str | None) -> str | None:
    """``YYYYMMDD`` of a run_id ``YYYYMMDD-HHMMSS-<8 hex>[-suffix]``; None for anything else."""
    m = _RUN_DAY.match(run_id or "")
    return m.group(1) if m else None


def night_days(night: str) -> tuple[str, str]:
    """The night window as run days: the evening's day and the next (``YYYYMMDD``)."""
    d = dt.date.fromisoformat(night)
    return d.strftime("%Y%m%d"), (d + dt.timedelta(days=1)).strftime("%Y%m%d")


def _float(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def plant_rt(notes: Mapping[str, str]) -> float | None:
    """The plant's real-time ratio of one LIVE row as sim/wall: the ``plant_rt`` note if present, else
    ``sweep_T_s / (loop_unix1 - loop_unix0)``; None when the notes do not allow it."""
    if "plant_rt" in notes:
        return _float(notes["plant_rt"])
    t_sim = _float(notes.get("sweep_T_s"))
    t0, t1 = _float(notes.get("loop_unix0")), _float(notes.get("loop_unix1"))
    if t_sim is None or t0 is None or t1 is None or t1 <= t0:
        return None
    return t_sim / (t1 - t0)


def grid_rows(rows: list[dict[str, str]], grid_hash: str) -> list[tuple[dict[str, str], dict[str, str]]]:
    """``(row, notes)`` of the episode rows whose ``sweep_grid`` note is ``grid_hash``."""
    needle = f"sweep_grid={grid_hash}"
    out = []
    for r in rows:
        if r.get("kind") != "episode" or needle not in (r.get("notes") or ""):
            continue
        n = parse_notes(r.get("notes"))
        if n.get("sweep_grid") == grid_hash:
            out.append((r, n))
    return out


# --------------------------------------------------------------------------- facts per job

def plant_rt_stats(sel: list[tuple[dict, dict]], expect_rt: Sequence[float] | None) -> dict:
    """sim/wall over the LIVE rows of ``sel``: n, min, max, how many fall outside ``expect_rt`` (none flagged
    without an expectation), rows skipped for ``planner_nonfinite_tick`` and LIVE rows without the notes."""
    vals: list[float] = []
    skipped = unknown = 0
    for r, n in sel:
        if r.get("clock") != "LIVE":
            continue
        if "planner_nonfinite_tick" in n:
            skipped += 1
            continue
        v = plant_rt(n)
        if v is None:
            unknown += 1
        else:
            vals.append(v)
    flagged = sum(1 for v in vals if not (expect_rt[0] <= v <= expect_rt[1])) if expect_rt else 0
    return {"n": len(vals), "min": min(vals) if vals else None, "max": max(vals) if vals else None,
            "flagged": flagged, "skipped_nonfinite": skipped, "unknown": unknown}


def _extend_range(d: dict, key: str, v: float | None) -> None:
    if v is None:
        return
    lo, hi = d.get(key, (v, v))
    d[key] = [min(lo, v), max(hi, v)]


def model_stats(sel: list[tuple[dict, dict]]) -> dict:
    """Rows and crashes by model, lambda and miss_rate [min, max] by model."""
    rows_by: Counter = Counter()
    crashed: Counter = Counter()
    lam: dict = {}
    miss: dict = {}
    for r, n in sel:
        m = r.get("model") or "?"
        rows_by[m] += 1
        if n.get("crashed") == "1":
            crashed[m] += 1
        _extend_range(lam, m, _float(r.get("lambda")))
        _extend_range(miss, m, _float(r.get("miss_rate")))
    return {"rows_by_model": dict(rows_by), "crashed_by_model": dict(crashed),
            "lambda_by_model": lam, "miss_rate_by_model": miss}


def grid_facts(job: Mapping, rows: list[dict[str, str]], hashes: Mapping[str, str], days: Sequence[str],
               expect: Mapping) -> dict:
    """Everything the report says about one grid job (JSON-serialisable)."""
    stem = grid_stem(job["grid"])
    h = hashes.get(stem)
    f = {"kind": job["kind"], "grid": job["grid"], "stem": stem, "hash": h, "threads": job["threads"],
         "mode": job["mode"], "count": job["count"], "expected": job["rows"], "total": 0, "new": 0, "earlier": 0,
         "missing": job["rows"], "extra": 0, "live": 0, "dirty": 0, "nonfinite": 0, "overruns": 0, "days": {},
         "plant_rt": plant_rt_stats([], None), "clocks": {}, "clocks_off": 0, "commits": [],
         "note": NOT_FROZEN if h is None else None}
    f.update(model_stats([]))
    if h is None:
        return f
    sel = grid_rows(rows, h)
    day_count: Counter = Counter(run_day(r.get("run_id")) or "?" for r, _ in sel)
    new = [(r, n) for r, n in sel if run_day(r.get("run_id")) in days]
    judged = new if job["count"] == "new" else sel        # the rows the verdict and the anomalies are about
    clocks: Counter = Counter(n["clocks"] for _, n in judged if "clocks" in n)
    f.update({
        "total": len(sel),
        "new": len(new),
        "earlier": len(sel) - len(new) if job["count"] == "new" else 0,
        "missing": max(job["rows"] - len(judged), 0),
        "extra": max(len(judged) - job["rows"], 0),
        "live": sum(1 for r, _ in judged if r.get("clock") == "LIVE"),
        "dirty": sum(1 for r, _ in judged if r.get("dirty") == "true"),
        "nonfinite": sum(1 for _, n in judged if "planner_nonfinite_tick" in n),
        "overruns": sum(1 for _, n in judged if (_float(n.get("sim_overruns")) or 0) > 0),
        "days": dict(sorted(day_count.items())),
        "plant_rt": plant_rt_stats(judged, expect.get("plant_rt")),
        "clocks": dict(clocks),
        "clocks_off": (sum(v for k, v in clocks.items() if k != expect["clocks"])
                       if expect.get("clocks", CLOCKS_UNCHECKED) != CLOCKS_UNCHECKED else 0),
        "commits": sorted({r.get("git_commit") or "" for r, _ in judged}),
    })
    f.update(model_stats(judged))
    return f


def shell_facts(job: Mapping) -> dict:
    return {"kind": job["kind"], "grid": None, "name": job["name"], "command": job["command"],
            "note": "not checked by the manifest"}


def job_anomalies(f: Mapping, expect: Mapping) -> list[str]:
    """The anomaly lines of one grid job's facts (empty when clean)."""
    stem = f["stem"]
    if f["hash"] is None:
        return [f"{stem}: {NOT_FROZEN}"]
    out = []
    if f["dirty"]:
        out.append(f"{stem}: {f['dirty']} dirty rows (dirty=true)")
    rt = f["plant_rt"]
    if rt["flagged"]:
        lo, hi = expect["plant_rt"]
        out.append(f"{stem}: {rt['flagged']} of {rt['n']} LIVE rows with plant_rt (sim/wall) outside "
                   f"[{lo:g}, {hi:g}] (min {rt['min']:.2f}, max {rt['max']:.2f})")
    if f["clocks_off"]:
        seen = ", ".join(f"{k} x{v}" for k, v in sorted(f["clocks"].items()))
        out.append(f"{stem}: {f['clocks_off']} rows with clocks != {expect['clocks']} (seen: {seen})")
    return out


# --------------------------------------------------------------------------- the report

def report(plan: Mapping, rows: list[dict[str, str]], hashes: Mapping[str, str],
           now: dt.datetime | None = None) -> dict:
    """The morning report of ``plan`` against the manifest ``rows`` as a JSON-serialisable dict."""
    now = now or dt.datetime.now().astimezone()
    days = night_days(plan["night"])
    jobs, anomalies = [], []
    if not plan["jobs"]:
        anomalies.append("plan lists no jobs: nothing to check")
    for job in plan["jobs"]:
        if job["grid"] is None:
            jobs.append(shell_facts(job))
            continue
        f = grid_facts(job, rows, hashes, days, plan["expect"])
        anomalies += job_anomalies(f, plan["expect"])
        jobs.append(f)
    missing = sum(j.get("missing", 0) for j in jobs)
    verdict = "INCOMPLETE" if missing else ("COMPLETE WITH ANOMALIES" if anomalies else "COMPLETE")
    return {"night": plan["night"], "device": plan["device"], "runs_on": plan["runs_on"], "title": plan["title"],
            "purpose": plan["purpose"], "cap_min": plan["cap_min"], "decision": plan["decision"],
            "seals": list(plan["seals"]), "expect": dict(plan["expect"]), "window_days": list(days),
            "generated": now.isoformat(timespec="seconds"), "jobs": jobs, "anomalies": anomalies,
            "missing": missing, "morning": list(plan["morning"]), "next": plan["next"],
            "verdict": verdict, "exit_code": VERDICT_EXIT[verdict]}


def _by_model(d: Mapping[str, Sequence[float]], what: str) -> str:
    return "; ".join(f"{m} {what} {lo:.2f}-{hi:.2f}" for m, (lo, hi) in sorted(d.items())) or f"no {what}"


def _grid_table_row(j: Mapping) -> str:
    rt = j["plant_rt"]
    rt_s = "-" if not rt["n"] else f"{rt['n']}, {rt['min']:.2f}-{rt['max']:.2f}"
    if rt["flagged"]:
        rt_s += f" ({rt['flagged']} outside)"
    crashed = ", ".join(f"{m} {j['crashed_by_model'].get(m, 0)}/{n}" for m, n in sorted(j["rows_by_model"].items()))
    kind = j["kind"] + (" (count: new)" if j["count"] == "new" else "")
    return (f"| {kind} | `{j['stem']}` | {j['hash'] or NOT_FROZEN} | {j['expected']} | {j['total']} | {j['new']} | "
            f"{j['missing']} | {j['dirty']} | {j['overruns']} | {rt_s} | {crashed or '-'} |")


def _grid_details(j: Mapping) -> list[str]:
    if j["hash"] is None:
        return [f"- `{j['stem']}`: {NOT_FROZEN}; rows count 0."]
    rt = j["plant_rt"]
    parts = ["rows by day " + (", ".join(f"{d}: {n}" for d, n in j["days"].items()) or "none"),
             f"LIVE {j['live']}", f"planner_nonfinite_tick {j['nonfinite']} (left out of plant_rt)",
             f"plant_rt unknown {rt['unknown']}"]
    if j["count"] == "new":
        parts.append(f"judged on the night window's rows only (count: new); earlier rows: {j['earlier']} (not judged)")
    if j["extra"]:
        parts.append(f"{j['extra']} rows beyond expected (re-flies)")
    if j["clocks"]:
        parts.append("clocks " + ", ".join(f"{k} x{v}" for k, v in sorted(j["clocks"].items())))
    parts.append("commits " + (", ".join(c[:8] or "?" for c in j["commits"]) or "none"))
    return [f"- `{j['stem']}` ({j['hash']}): " + "; ".join(parts) + ".",
            f"  {_by_model(j['lambda_by_model'], 'lambda')}. {_by_model(j['miss_rate_by_model'], 'miss_rate')}."]


def render(rep: Mapping) -> str:
    """The report dict as Markdown."""
    d0, d1 = rep["window_days"]
    L = [f"# Night report {rep['night']} ({rep['device']}): {rep['title']}", "",
         f"**{rep['verdict']}** (exit {rep['exit_code']}). Generated {rep['generated']}; night window = run days "
         f"{d0} and {d1}; runs on {rep['runs_on']}; cap {rep['cap_min']} min; decision {rep['decision'] or 'none'}.",
         "", rep["purpose"], ""]
    if rep["expect"]:
        L += ["Expect: " + ", ".join(f"{k}={v}" for k, v in rep["expect"].items()) + ".", ""]
    if rep["seals"]:
        L += ["Seals: " + ", ".join(f"`{s}`" for s in rep["seals"]) + ".", ""]
    grids = [j for j in rep["jobs"] if j["grid"]]
    shells = [j for j in rep["jobs"] if not j["grid"]]
    if grids:
        L += ["## Grid jobs", "",
              "| Job | Grid | Hash | Expected | Total | New last night | Missing | Dirty | Overruns | "
              "plant_rt sim/wall (n, min-max) | Crashed by model |",
              "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |"]
        L += [_grid_table_row(j) for j in grids] + [""]
        for j in grids:
            L += _grid_details(j)
        L.append("")
    if shells:
        L += ["## Shell jobs", ""]
        L += [f"- `{j['name'] or j['kind']}`: `{j['command']}`: {j['note']}" for j in shells] + [""]
    L += ["## Anomalies", ""] + ([f"- {a}" for a in rep["anomalies"]] or ["- none"]) + [""]
    if rep["missing"]:
        L += [f"Missing rows: {rep['missing']} (INCOMPLETE).", ""]
    L += ["## Morning checks (from the plan)", ""] + ([f"- [ ] {m}" for m in rep["morning"]] or ["- none"]) + [""]
    L += ["## Next", "", rep["next"] or "(none)", ""]
    return "\n".join(L)


# --------------------------------------------------------------------------- CLI

def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--plan", required=True, help="nights/<YYYY-MM-DD>-<device>.yaml")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--prereg", default=str(DEFAULT_PREREG), help="PREREG.md with the grid hash rows")
    ap.add_argument("--out", default=None, help="write the Markdown here, e.g. results/nights/<night>-<device>.md")
    ap.add_argument("--json", default=None, help="write the report dict here")
    a = ap.parse_args(argv)
    rep = report(load_plan(a.plan), read_rows(a.manifest), grid_hashes(a.prereg))
    md = render(rep)
    print(md)
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(md, encoding="utf-8")
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    return rep["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
