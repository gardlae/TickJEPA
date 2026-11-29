"""Budget policies for the MPPI planner (DESIGN §3.4).

A policy tells :meth:`latmpc.plan.mppi.MPPI.plan` how many samples ``S`` and
how long a horizon ``U`` to use on one call, and whether the sample count is
fixed or decided by the wall clock (anytime mode).

Implemented here: :class:`Fixed` and :class:`Anytime` (L-08).

Choices where DESIGN is silent, each [assume]
---------------------------------------------
* [assume] A policy returns a :class:`Budget` ``(S, U, anytime)`` from
  ``budget(cfg)``; ``cfg`` is the planner's :class:`MPPIConfig`, so a policy
  can fall back to its defaults.
* [assume] The policy's ``U`` overrides ``cfg.U`` (so ``PlanInfo.U_used`` is the
  policy's U); ``Fixed``'s ``S`` overrides ``cfg.S``.
* [assume] ``Anytime(U)`` caps the sample count at ``S_max`` (default
  ``cfg.S``): with time to spare it stops after ``ceil(S_max / chunk)`` chunks.
* ``observe(info)`` is a hook the loop calls after every plan; it is a no-op
  for Fixed and Anytime. The loop passes a PlanInfo whose
  ``t_end - t_start`` is the MEASURED planner time (not the clock-charged latency).
"""

from __future__ import annotations

from typing import Any, NamedTuple


class Budget(NamedTuple):
    S: int          # samples (for anytime: the cap)
    U: int          # horizon in model steps
    anytime: bool   # True: stop drawing chunks when the deadline is near


class BudgetPolicy:
    """Base class: ``budget(cfg) -> Budget``."""

    name = "base"

    def budget(self, cfg: Any) -> Budget:  # pragma: no cover - abstract
        raise NotImplementedError

    def observe(self, info: Any) -> None:
        """Called by the loop after each plan with its PlanInfo (no-op by default)."""
        return None

    def plan_deadline(self, default_s: float) -> float:
        """The deadline (s) an anytime planner stops for; ``default_s`` is the loop's tick deadline (10 ms).
        Only :class:`Anytime` with its own ``deadline_s`` returns something else. The miss rate ``m`` is
        always measured against the tick deadline, whatever this returns."""
        return float(default_s)


def _pos_int(v, what: str) -> int:
    iv = int(v)
    if iv != v or iv < 1:
        raise ValueError(f"{what} must be a positive integer, got {v!r}")
    return iv


class Fixed(BudgetPolicy):
    """Always ``S`` samples over ``U`` steps, whatever the deadline.

    The deadline is only reported (``PlanInfo.deadline_met``), never acted on, so
    ``Fixed`` with any deadline gives the same actions as with no deadline.
    """

    name = "fixed"

    def __init__(self, S: int, U: int):
        self.S = _pos_int(S, "S")
        self.U = _pos_int(U, "U")

    def budget(self, cfg: Any) -> Budget:
        return Budget(self.S, self.U, False)

    def __repr__(self) -> str:
        return f"Fixed(S={self.S}, U={self.U})"


class Anytime(BudgetPolicy):
    """Horizon ``U``; samples in chunks of ``cfg.chunk`` until the deadline is near
    (DESIGN §3.4) or ``S_max`` samples (default ``cfg.S``) are done.

    ``deadline_s`` (2026-11-22, exploratory): the deadline the planner stops for, instead of the loop's
    10 ms tick deadline. The L4 pilot showed the 10 ms stop rule never adapts on a steady device and buys
    nothing below Lambda = 5, because a plan up to the 50 ms replan period still lands before the next plan
    is due; ``deadline_s=0.045`` makes the planner fill the replan period instead. With it the policy's
    ``name`` is ``anytime45ms`` (so its rows form their own cells and PREREG's ``anytime/shift`` rule never
    picks them up) and ``repr`` shows it (the row's config hash changes); without it nothing changes.
    """

    def __init__(self, U: int, S_max: int | None = None, deadline_s: float | None = None):
        self.U = _pos_int(U, "U")
        self.S_max = None if S_max is None else _pos_int(S_max, "S_max")
        if deadline_s is not None and not (float(deadline_s) > 0):
            raise ValueError(f"deadline_s must be positive, got {deadline_s!r}")
        self.deadline_s = None if deadline_s is None else float(deadline_s)

    @property
    def name(self) -> str:
        return "anytime" if self.deadline_s is None else f"anytime{round(self.deadline_s * 1e3):g}ms"

    def budget(self, cfg: Any) -> Budget:
        return Budget(int(cfg.S) if self.S_max is None else self.S_max, self.U, True)

    def plan_deadline(self, default_s: float) -> float:
        return float(default_s) if self.deadline_s is None else self.deadline_s

    def __repr__(self) -> str:
        return (f"Anytime(U={self.U}, S_max={self.S_max})" if self.deadline_s is None
                else f"Anytime(U={self.U}, S_max={self.S_max}, deadline_s={self.deadline_s:g})")
