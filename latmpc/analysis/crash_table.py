"""Crash status at a tighter position threshold (L-53, the 2 m sensitivity column).

The crash rule of record is L-37 (:mod:`latmpc.crash`: non-finite state, position error > 5 m, tilt >
60 deg). arXiv 2607.18482 (§6.1) marks a rollout divergent at 2 m; the user's decision of 2026-11-17
(option C as a sensitivity, discussion 2026-11-17-crash-rule-literature) reports the crash rate at
2 m beside the 5 m one, without changing the rule of record. This module judges an episode under
the same rule with the position threshold replaced by ``max_pos_err``:

* :func:`check_log_at`: :func:`latmpc.crash.check_log` with a threshold argument (per-tick
  ``pos_err``, and ``tilt_deg`` at the L-37 tilt threshold where logged);
* :func:`row_status_at`: a manifest row's status at that threshold.

For ``max_pos_err <= POS_ERR_M`` the tighter rule contains the L-37 rule: every L-37 crash (whatever
its source or reason) is a crash at ``max_pos_err``. A survivor at 5 m is re-judged from its per-tick
log; without a log it is a crash only when ``rmse_pos > max_pos_err`` (the RMS of the per-tick
position error bounds its maximum from below), else its status is unknown. Pure csv/numpy.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Mapping

from latmpc import crash as _crash

SENSITIVITY_POS_ERR_M = 2.0     # arXiv 2607.18482 §6.1


def _num(v):
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def check_log_at(path, max_pos_err: float = SENSITIVITY_POS_ERR_M,
                 max_tilt_deg: float = _crash.TILT_DEG) -> tuple[bool | None, str]:
    """``(crashed, why)`` from a per-tick log at ``max_pos_err`` (strict ``>``, as L-37); ``(None, why)``
    without a log to judge. A missing or non-finite value is a crash. With ``max_pos_err = POS_ERR_M``
    the verdict equals :func:`latmpc.crash.check_log`'s."""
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
            if v > max_pos_err:
                return True, f"pos_err {v:.2f} m > {max_pos_err:g} m at tick {i}"
            if has_tilt:
                tl = _num(row.get("tilt_deg"))
                if tl is None:
                    return True, f"non-finite tilt_deg at tick {i}"
                if tl > max_tilt_deg:
                    return True, f"tilt {tl:.1f} deg > {max_tilt_deg:g} deg at tick {i}"
            worst = max(worst, v)
    return False, f"max pos_err {worst:.3g} m" + ("" if has_tilt else " (no tilt_deg column: tilt not checked)")


def _has_tilt(path) -> bool:
    with open(path, newline="", encoding="utf-8") as fh:
        return "tilt_deg" in (next(csv.reader(fh), None) or [])


def row_status_at(r: Mapping, base=None, max_pos_err: float = SENSITIVITY_POS_ERR_M
                  ) -> tuple[bool | None, str, str]:
    """``(crashed, why, source)`` for a manifest episode row at position threshold ``max_pos_err``:

    1. ``l37:<source>``: an L-37 crash (:func:`latmpc.crash.row_status`) when ``max_pos_err <= POS_ERR_M``;
    2. ``log`` / ``log_no_tilt``: :func:`check_log_at` on the row's per-tick log;
    3. ``rmse``: ``rmse_pos > max_pos_err`` (a tick exceeded it);
    4. otherwise ``(None, why, "unknown")``: no log, finite ``rmse_pos <= max_pos_err``.
    """
    c5, why5, src5 = _crash.row_status(r, base)
    if c5 is True and max_pos_err <= _crash.POS_ERR_M:
        return True, f"{_crash.RULE} crash ({why5})", f"l37:{src5}"
    path = _crash.resolve_trace(r, base)
    c, why = check_log_at(path, max_pos_err)
    if c is not None:
        return c, why, ("log" if _has_tilt(path) else "log_no_tilt")
    rp = _num(r.get("rmse_pos"))
    if rp is not None and rp > max_pos_err:
        return True, f"rmse_pos {rp:.2f} m > {max_pos_err:g} m", "rmse"
    return None, why, "unknown"
