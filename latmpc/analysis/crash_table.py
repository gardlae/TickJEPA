"""Crash status at a tighter position threshold (L-53, the 2 m sensitivity column).

The crash rule of record is L-37 (:mod:`latmpc.crash`: non-finite state, position error > 5 m, tilt >
60 deg). arXiv 2607.18482 (§6.1) marks a rollout divergent at 2 m; the user's decision of 2026-11-17
(option C as a sensitivity, discussion 2026-11-17-crash-rule-literature) reports the crash rate at
2 m beside the 5 m one, without changing the rule of record. This module judges an episode under
the same rule with the position threshold replaced by ``max_pos_err``:

* :func:`latmpc.crash.check_log` with ``max_pos_err`` (per-tick ``pos_err``, and ``tilt_deg`` at the
  L-37 tilt threshold where logged);
* :func:`row_status_at`: a manifest row's status at that threshold.

For ``max_pos_err <= POS_ERR_M`` the tighter rule contains the L-37 rule: every L-37 crash (whatever
its source or reason) is a crash at ``max_pos_err``. A survivor at 5 m is re-judged from its per-tick
log; without a log it is a crash only when ``rmse_pos > max_pos_err`` (the RMS of the per-tick
position error bounds its maximum from below), else its status is unknown. Pure csv/numpy.
"""

from __future__ import annotations

import csv
from typing import Mapping

from latmpc import crash as _crash
from latmpc.crash import _num

SENSITIVITY_POS_ERR_M = 2.0     # arXiv 2607.18482 §6.1


def _has_tilt(path) -> bool:
    with open(path, newline="", encoding="utf-8") as fh:
        return "tilt_deg" in (next(csv.reader(fh), None) or [])


def row_status_at(r: Mapping, base=None, max_pos_err: float = SENSITIVITY_POS_ERR_M
                  ) -> tuple[bool | None, str, str]:
    """``(crashed, why, source)`` for a manifest episode row at position threshold ``max_pos_err``:

    1. ``l37:<source>``: an L-37 crash (:func:`latmpc.crash.row_status`) when ``max_pos_err <= POS_ERR_M``;
    2. ``log`` / ``log_no_tilt``: :func:`latmpc.crash.check_log` at ``max_pos_err`` on the row's per-tick log;
    3. ``rmse``: ``rmse_pos > max_pos_err`` (a tick exceeded it);
    4. otherwise ``(None, why, "unknown")``: no log, finite ``rmse_pos <= max_pos_err``.
    """
    c5, why5, src5 = _crash.row_status(r, base)
    if c5 is True and max_pos_err <= _crash.POS_ERR_M:
        return True, f"{_crash.RULE} crash ({why5})", f"l37:{src5}"
    path = _crash.resolve_trace(r, base)
    c, why = _crash.check_log(path, max_pos_err)
    if c is not None:
        return c, why, ("log" if _has_tilt(path) else "log_no_tilt")
    rp = _num(r.get("rmse_pos"))
    if rp is not None and rp > max_pos_err:
        return True, f"rmse_pos {rp:.2f} m > {max_pos_err:g} m", "rmse"
    return None, why, "unknown"
