"""In-loop latency traces from LIVE episodes (A7 robustness, 2026-11-25).

A REPLAY prediction must be fed the latency the planner saw *while the loop ran*, not the timing
card's back-to-back calls: the card beside a neighbour ran about a fifth faster than the closed loop
and misplaced the board relative to the cliff. Every LIVE episode already logs its planner calls in
the per-tick log named by its manifest row's ``trace_path`` (columns ``tick,t,deadline_met,
latency_s,S_used,U_used,pos_err,att_err,call,plan_tick,stale,tilt_deg``; a call row has ``call=1``
and a finite ``latency_s``; 200 calls per 10 s episode). This module turns the call rows of a set of
such episodes into one trace CSV that :func:`latmpc.runtime.clock.read_trace` and a REPLAY clock
accept, and that a sweep grid can name as ``clock.trace``.

CLI::

    python -m latmpc.timing.from_live --grid-hash 88dc109fe33e --contention vit30 --S 768

Library: :func:`select_rows` (manifest rows -> the uniform LIVE episode set, sorted by ``run_id``)
and :func:`trace_from_rows` (rows + base folder -> :class:`~latmpc.runtime.clock.Trace`).

Choices, each [assume]
----------------------
* Episodes are concatenated in ``run_id`` order (the order they were flown), each episode's calls in
  log order. The loop restarts its call counter at 0 for every episode and REPLAY indexes the trace by
  call (``i % n``), so EVERY replayed episode charges the first ~200 calls of the concatenated trace
  (the first flown episode and part of the second), not the recorded episodes in turn (critic R5,
  2026-11-25). The whole-trace statistics in the comments (p95, miss fraction) therefore describe more
  calls than a replay uses; the replayed rows' own Lambda is the p95 of the calls they charged. A
  per-(ref, seed) start offset would spread the replays over the trace; not implemented here.
* ``t`` is made monotone: each episode's call times are offset by the end of the previous log
  (its last ``t`` + 0.01 s). REPLAY ignores ``t``; it only keeps the column readable.
* ``S`` and ``U`` are the log's ``S_used`` / ``U_used`` (what the call actually ran), not the
  manifest's budget; for a Fixed policy they agree.
* ``precision`` is not in the per-tick log; the CLI records ``fp32`` unless ``--precision`` says
  otherwise (the Orin LIVE rows of 2026-11-25 ran fp32 CUDA graphs).
* The deadline for the miss fraction in the comments is the 100 Hz tick, 0.01 s
  (``--deadline`` overrides).
* ``U`` is also required uniform (the output file is named by it).

Pure csv/numpy: no torch.
"""

from __future__ import annotations

import argparse
import csv
import datetime as _dt
import hashlib
import math
import sys
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np

from latmpc import manifest as _manifest
from latmpc.crash import resolve_trace
from latmpc.runtime.clock import Trace, read_trace, write_trace

TICK_DT = 0.01
DEADLINE_S = 0.01
GENERATOR = "from_live"
UNIFORM = ("device", "device_mode", "contention", "S", "U", "model")
_REQUIRED_LOG_COLS = ("t", "latency_s", "S_used", "U_used", "call")


# --------------------------------------------------------------------------- selection


def _int(v) -> int | None:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


def _norm(r: Mapping, col: str) -> str:
    """Comparable text of a manifest column (``S``/``U`` as ints, others stripped)."""
    v = (r.get(col, "") or "").strip()
    if col in ("S", "U"):
        i = _int(v)
        return "" if i is None else str(i)
    return v


def select_rows(rows: Iterable[Mapping], *, grid_hash: str | None = None, device: str | None = None,
                device_mode: str | None = None, contention: str | None = None, model: str | None = None,
                S: int | None = None, run_ids: Sequence[str] | None = None) -> list[dict]:
    """The LIVE, clean (``dirty=false``) episode rows matching every given filter, sorted by
    ``run_id``. ``contention=""`` selects rows without a neighbour; ``None`` does not filter.
    Raises ``ValueError`` when nothing matches or the matches mix any of :data:`UNIFORM`."""
    want_ids = set(run_ids) if run_ids else None
    out = []
    for r in rows:
        if (r.get("kind") or "") != "episode":
            continue
        if (r.get("clock") or "").upper() != "LIVE":
            continue
        if (r.get("dirty") or "").strip().lower() != "false":
            continue
        if grid_hash is not None and _manifest.parse_notes(r.get("notes")).get("sweep_grid") != grid_hash:
            continue
        if device is not None and _norm(r, "device") != device:
            continue
        if device_mode is not None and _norm(r, "device_mode") != device_mode:
            continue
        if contention is not None and _norm(r, "contention") != contention:
            continue
        if model is not None and _norm(r, "model") != model:
            continue
        if S is not None and _norm(r, "S") != str(int(S)):
            continue
        if want_ids is not None and r.get("run_id") not in want_ids:
            continue
        out.append(dict(r))
    if not out:
        raise ValueError("no LIVE episode rows (dirty=false) match the filters")
    mixed = {c: sorted({_norm(r, c) for r in out}) for c in UNIFORM}
    mixed = {c: v for c, v in mixed.items() if len(v) > 1}
    if mixed:
        raise ValueError("rows mix " + "; ".join(f"{c}={v}" for c, v in mixed.items())
                         + " (narrow the filters)")
    if want_ids is not None:
        missing = sorted(want_ids - {r["run_id"] for r in out})
        if missing:
            raise ValueError(f"run_id(s) not found as clean LIVE episodes: {missing}")
    out.sort(key=lambda r: r.get("run_id", ""))
    return out


# --------------------------------------------------------------------------- logs -> trace


def read_calls(path: str | Path) -> dict:
    """The planner calls of one per-tick log: ``{latency_s, S, U, t, t_end}`` (arrays in log order;
    ``t_end`` = last tick's ``t`` + 0.01 s). A call row has ``call=1`` and a finite ``latency_s``."""
    path = Path(path)
    lat, S, U, t = [], [], [], []
    t_last = None
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        missing = [c for c in _REQUIRED_LOG_COLS if c not in (rd.fieldnames or [])]
        if missing:
            raise ValueError(f"{path}: per-tick log lacks columns {missing}")
        for row in rd:
            try:
                t_last = float(row["t"])
            except (TypeError, ValueError):
                pass
            if (row.get("call") or "").strip() not in ("1", "1.0", "True"):
                continue
            try:
                l = float(row["latency_s"])
            except (TypeError, ValueError):
                continue
            if not math.isfinite(l):
                continue
            s, u = _int(row.get("S_used")), _int(row.get("U_used"))
            if s is None or u is None:
                raise ValueError(f"{path}: call row at tick {row.get('tick')} has no S_used/U_used")
            lat.append(l)
            S.append(s)
            U.append(u)
            t.append(float(row["t"]))
    if not lat:
        raise ValueError(f"{path}: no planner calls (call=1 with finite latency_s)")
    t_end = (t_last if t_last is not None else t[-1]) + TICK_DT
    return {"latency_s": np.array(lat), "S": np.array(S, dtype=np.int64), "U": np.array(U, dtype=np.int64),
            "t": np.array(t), "t_end": float(t_end)}


def trace_from_rows(rows: Sequence[Mapping], base: str | Path | None, *, precision: str = "fp32",
                    deadline_s: float = DEADLINE_S, now: _dt.datetime | None = None) -> Trace:
    """Concatenate the planner calls of ``rows`` (in the given order; :func:`select_rows` sorts by
    ``run_id``) into one :class:`Trace`. ``base`` resolves a relative ``trace_path`` (the manifest's
    folder). The comments carry the provenance (see module docs)."""
    if not rows:
        raise ValueError("no rows")
    parts, ids, per_ep = [], [], []
    offset = 0.0
    for r in rows:
        p = resolve_trace(r, base)
        if p is None:
            raise ValueError(f"row {r.get('run_id')} has no trace_path")
        if not p.is_file():
            raise FileNotFoundError(f"row {r.get('run_id')}: per-tick log {p} not found")
        c = read_calls(p)
        c["t"] = c["t"] + offset
        offset += c["t_end"]
        parts.append(c)
        ids.append(str(r.get("run_id", "")))
        per_ep.append(int(c["latency_s"].size))
    lat = np.concatenate([c["latency_s"] for c in parts])
    S = np.concatenate([c["S"] for c in parts])
    U = np.concatenate([c["U"] for c in parts])
    t = np.concatenate([c["t"] for c in parts])
    grids = sorted({_manifest.parse_notes(r.get("notes")).get("sweep_grid", "") for r in rows} - {""})
    now = now or _dt.datetime.now(_dt.timezone.utc)
    comments = {
        "generator": GENERATOR,
        "source_run_ids": ",".join(ids),
        "n_episodes": len(rows),
        "n_calls": int(lat.size),
        "calls_per_episode": ",".join(str(n) for n in per_ep),
        "grid_hash": ",".join(grids) if grids else "none",
        "p50_s": repr(float(np.quantile(lat, 0.5))),
        "p95_s": repr(float(np.quantile(lat, 0.95))),
        "deadline_s": repr(float(deadline_s)),
        "miss_frac": repr(float(np.mean(lat > deadline_s))),
        "recorded_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": "in-loop planner calls of LIVE episodes (per-tick logs), not a timing-card burst",
    }
    meta = {"device": _norm(rows[0], "device"), "device_mode": _norm(rows[0], "device_mode"),
            "precision": precision, "comments": comments}
    return Trace(lat, S=S, U=U, t=t, meta=meta)


# --------------------------------------------------------------------------- output


def default_out(rows: Sequence[Mapping], trace: Trace, *, precision: str = "fp32",
                root: str | Path | None = None, stamp: str | None = None) -> Path:
    """``traces/<device>/<device_mode>+inloop[+<contention>]/timing/<model>/
    timing_plan_live_<precision>_S<S>_U<U>_<YYYYmmdd-HHMMSS>.csv`` under ``root``
    (default: the experiment folder)."""
    r = rows[0]
    mode = _norm(r, "device_mode") + "+inloop"
    if _norm(r, "contention"):
        mode += "+" + _norm(r, "contention")
    S, U = int(np.median(trace.S)), int(np.median(trace.U))
    stamp = stamp or _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%d-%H%M%S")
    root = Path(root) if root is not None else _manifest.EXPERIMENT_DIR
    return (root / "traces" / _norm(r, "device") / mode / "timing" / _norm(r, "model")
            / f"timing_plan_live_{precision}_S{S}_U{U}_{stamp}.csv")


def write_live_trace(trace: Trace, out: str | Path) -> Path:
    """:func:`write_trace`, refusing to overwrite; re-reads the file to check it round-trips."""
    out = Path(out)
    if out.exists():
        raise FileExistsError(f"{out} exists; refusing to overwrite a trace")
    p = write_trace(out, trace)
    back = read_trace(p)
    if len(back) != len(trace) or back.S is None or back.U is None:
        raise RuntimeError(f"{p}: written trace does not read back with S and U")   # pragma: no cover
    return p


def summary_line(trace: Trace, path: Path | None) -> str:
    c = trace.meta.get("comments", {})
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16] if path else "-"
    return (f"{GENERATOR}: {len(trace)} calls from {c.get('n_episodes', '?')} episodes; "
            f"p50 {float(c['p50_s']):.4f} s, p95 {float(c['p95_s']):.4f} s, "
            f"deadline {float(c['deadline_s']):.3f} s, miss {float(c['miss_frac']):.3f}; "
            f"sha256 {sha}; {path if path else '(not written)'}")


# --------------------------------------------------------------------------- CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="python -m latmpc.timing.from_live", description=__doc__.split("\n\n")[0])
    p.add_argument("--manifest", default=str(_manifest.DEFAULT_MANIFEST))
    p.add_argument("--grid-hash", default=None, help="sweep_grid=<hash> in the row notes")
    p.add_argument("--device", default=None)
    p.add_argument("--device-mode", default=None)
    p.add_argument("--contention", default=None, help='"" selects rows without a neighbour')
    p.add_argument("--model", default=None)
    p.add_argument("--S", type=int, default=None)
    p.add_argument("--run-id", action="append", default=None, help="repeatable")
    p.add_argument("--precision", default="fp32", help="[assume] not in the per-tick log")
    p.add_argument("--deadline", type=float, default=DEADLINE_S, help="miss fraction threshold (s)")
    p.add_argument("--out", default=None, help="trace CSV (default: traces/<device>/<mode>+inloop[+<contention>]"
                                                 "/timing/<model>/timing_plan_live_<prec>_S<S>_U<U>_<stamp>.csv)")
    return p


def main(argv: Sequence[str] | None = None, out=sys.stdout) -> int:
    a = build_parser().parse_args(argv)
    mpath = Path(a.manifest).resolve()
    rows = _manifest.read_manifest(mpath)
    try:
        sel = select_rows(rows, grid_hash=a.grid_hash, device=a.device, device_mode=a.device_mode,
                          contention=a.contention, model=a.model, S=a.S, run_ids=a.run_id)
        trace = trace_from_rows(sel, mpath.parent, precision=a.precision, deadline_s=a.deadline)
        dest = Path(a.out) if a.out else default_out(sel, trace, precision=a.precision)
        path = write_live_trace(trace, dest)
    except (ValueError, FileNotFoundError, FileExistsError) as e:
        print(f"from_live: {e}", file=sys.stderr)
        return 2
    print(summary_line(trace, path), file=out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
