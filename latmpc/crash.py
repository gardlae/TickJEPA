"""Closed-loop crash rule (L-37), shared by every module that judges an episode.

A rollout *fails* (crashes) at the first executed tick with

* a non-finite state, or
* a position error to the reference above :data:`POS_ERR_M` (5 m), or
* a tilt ``arccos(R[2,2])`` above :data:`TILT_DEG` (60 deg).

At one tick the reason is ``nonfinite`` before ``pos_err`` before ``tilt``. A harness exception is
not a crash (L-37 critic R1); the smoke records it apart as ``error``.

The thresholds are ``configs/data_5k.yaml``'s ``max_pos_err`` / ``max_tilt_deg``, the rule of L-37's
smoke (G1). They mark loss of control, not poor tracking: tracking quality is the RMSE of the
episodes that did not crash, and a spec on it (G2's 1 m) is applied separately. Deadline misses are
envelope coordinates (B, Lambda, m), never a failure (discussion 2026-11-16-rollout-failure-definition).

Where it is recorded: :func:`latmpc.runtime.loop.run_episode` writes ``crashed``, ``t_fail_s`` and
``fail_reason`` (``crash_rule=L-37``) into the manifest notes and a ``tilt_deg`` column into the
per-tick log. :func:`row_status` reads a manifest row back; rows written before that are judged from
their per-tick log by :func:`check_log` (position only when the log has no ``tilt_deg`` column).

[assume] 5 m and 60 deg are the data generator's guards (2026-11-09 review), not tuned for this use.

Pure numpy and csv, so the analysis modules import it without torch.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Mapping

import numpy as np

RULE = "L-37"
POS_ERR_M = 5.0
TILT_DEG = 60.0
TICK_DT = 0.01
REASONS = ("nonfinite", "pos_err", "tilt")


def tilt_deg(x) -> np.ndarray:
    """Tilt from vertical (deg) of states ``x`` (..., 18): ``arccos(R[2,2])``, R row-major."""
    with np.errstate(invalid="ignore"):
        return np.degrees(np.arccos(np.clip(np.asarray(x, dtype=np.float64)[..., 14], -1.0, 1.0)))


def breaches(x, x_ref, max_pos_err: float = POS_ERR_M, max_tilt_deg: float = TILT_DEG) -> dict:
    """Per-tick arrays for states ``x`` (n,18) against ``x_ref`` (n,18): ``finite``, ``pos_err``,
    ``tilt``, ``bad_pos``, ``bad_tilt`` and ``bad`` (any breach; NaN compares as a breach)."""
    x = np.asarray(x, dtype=np.float64)
    x_ref = np.asarray(x_ref, dtype=np.float64)
    finite = np.isfinite(x).all(-1)
    pe = np.linalg.norm(x[:, :3] - x_ref[:, :3], axis=-1)
    tilt = tilt_deg(x)
    with np.errstate(invalid="ignore"):
        bad_pos = ~(pe <= max_pos_err)
        bad_tilt = ~(tilt <= max_tilt_deg)
    return {"finite": finite, "pos_err": pe, "tilt": tilt, "bad_pos": bad_pos, "bad_tilt": bad_tilt,
            "bad": ~finite | bad_pos | bad_tilt}


def first_crash(x, x_ref, dt: float = TICK_DT, max_pos_err: float = POS_ERR_M,
                max_tilt_deg: float = TILT_DEG) -> dict:
    """``{crash, reason, tick, t_crash, max_pos_err, max_tilt_deg}`` for one episode; ``t_crash =
    tick * dt`` of the first breach (None without one); the maxima are over finite ticks."""
    b = breaches(x, x_ref, max_pos_err, max_tilt_deg)
    pe, tilt, bad = b["pos_err"], b["tilt"], b["bad"]
    out = {"crash": bool(bad.any()), "reason": None, "tick": None, "t_crash": None,
           "max_pos_err": float(np.nanmax(pe)) if np.isfinite(pe).any() else None,
           "max_tilt_deg": float(np.nanmax(tilt)) if np.isfinite(tilt).any() else None}
    if bad.any():
        i = int(np.argmax(bad))
        out["reason"] = "nonfinite" if not b["finite"][i] else ("pos_err" if b["bad_pos"][i] else "tilt")
        out["tick"] = i
        out["t_crash"] = i * dt
    return out


def notes_fields(res: Mapping) -> str:
    """Manifest notes for a :func:`first_crash` result: ``crashed=0|1[; t_fail_s; fail_reason];
    crash_rule``. A survivor has no ``t_fail_s`` (censored at the episode length)."""
    if res["crash"]:
        return (f"crashed=1; t_fail_s={res['t_crash']:.2f}; fail_reason={res['reason']}; "
                f"crash_rule={RULE}")
    return f"crashed=0; crash_rule={RULE}"


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def check_log(path) -> tuple[bool | None, str]:
    """``(crashed, why)`` from a per-tick log (``pos_err``, and ``tilt_deg`` where logged);
    ``(None, why)`` when there is no log to judge. A missing or non-finite value is a crash."""
    if path is None:
        return None, "no trace_path"
    path = Path(path)
    if not path.is_file():
        return None, "log not found"
    worst = 0.0
    with open(path, newline="", encoding="utf-8") as fh:
        rd = csv.DictReader(fh)
        cols = rd.fieldnames or []
        if "pos_err" not in cols:
            return None, "no pos_err column"
        has_tilt = "tilt_deg" in cols
        for i, row in enumerate(rd):
            v = _num(row.get("pos_err"))
            if v is None:
                return True, f"non-finite pos_err at tick {i}"
            if v > POS_ERR_M:
                return True, f"pos_err {v:.2f} m > {POS_ERR_M:g} m at tick {i}"
            if has_tilt:
                tl = _num(row.get("tilt_deg"))
                if tl is None:
                    return True, f"non-finite tilt_deg at tick {i}"
                if tl > TILT_DEG:
                    return True, f"tilt {tl:.1f} deg > {TILT_DEG:g} deg at tick {i}"
            worst = max(worst, v)
    return False, f"max pos_err {worst:.3g} m" + ("" if has_tilt else " (no tilt_deg column: tilt not checked)")


def _notes(r: Mapping) -> dict:
    out = {}
    for seg in (r.get("notes", "") or "").split(";"):
        if "=" in seg:
            k, v = seg.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def resolve_trace(r: Mapping, base) -> Path | None:
    """The row's ``trace_path`` (relative paths against ``base``); None without one."""
    tp = r.get("trace_path", "") or ""
    if not tp:
        return None
    p = Path(tp)
    if p.is_absolute():
        return p
    return None if base is None else Path(base) / p


def row_status(r: Mapping, base=None) -> tuple[bool | None, str, str]:
    """``(crashed, why, source)`` for a manifest episode row, from the first source that answers:

    1. ``notes``: the ``crashed=`` flag written by the loop (with ``fail_reason``);
    2. ``rmse``: a missing or non-finite ``rmse_pos``, or an ``rmse_att`` written as non-finite, is a
       crash (a non-finite state makes both NaN, and the manifest writes ``nan`` explicitly; an empty
       ``rmse_att`` alone is not evidence);
    3. ``log``: :func:`check_log` on the row's per-tick log (``base`` resolves a relative path);
       ``log_no_tilt`` when that log has no ``tilt_deg`` column (position only);
    4. otherwise ``(None, why, "unknown")``.

    A log re-judges only ``pos_err`` and ``tilt_deg``: a state that is non-finite in another
    component only (say the body rates) sets ``crashed=1`` in the notes but may read as a survivor,
    or crash a tick later, in its log. The notes flag is the record; the log is the fallback.
    """
    n = _notes(r)
    if n.get("crashed") in ("0", "1"):
        crashed = n["crashed"] == "1"
        why = (f"{n.get('fail_reason', '?')} at {n.get('t_fail_s', '?')} s" if crashed else "survived")
        return crashed, why, "notes"
    att = (r.get("rmse_att", "") or "").strip()
    if _num(r.get("rmse_pos")) is None or (att and _num(att) is None):
        return True, "non-finite or missing rmse_pos / rmse_att", "rmse"
    path = resolve_trace(r, base)
    c, why = check_log(path)
    if c is None:
        return None, why, "unknown"
    with open(path, newline="", encoding="utf-8") as fh:
        has_tilt = "tilt_deg" in (next(csv.reader(fh), None) or [])
    return c, why, ("log" if has_tilt else "log_no_tilt")
