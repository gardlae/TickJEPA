"""Budget policies for the MPPI planner (DESIGN §3.4).

A policy tells :meth:`latmpc.plan.mppi.MPPI.plan` how many samples ``S`` and
how long a horizon ``U`` to use on one call, and whether the sample count is
fixed or decided by the wall clock (anytime mode).

Implemented here: :class:`Fixed`, :class:`Anytime` (L-08), :class:`Table` and
:class:`Feedback` (L-12).

Choices where DESIGN is silent, each [assume]
---------------------------------------------
* [assume] A policy returns a :class:`Budget` ``(S, U, anytime)`` from
  ``budget(cfg)``; ``cfg`` is the planner's :class:`MPPIConfig`, so a policy
  can fall back to its defaults.
* [assume] The policy's ``U`` overrides ``cfg.U`` (so ``PlanInfo.U_used`` is the
  policy's U); ``Fixed``'s ``S`` overrides ``cfg.S``.
* [assume] ``Anytime(U)`` caps the sample count at ``S_max`` (default
  ``cfg.S``): with time to spare it stops after ``ceil(S_max / chunk)`` chunks.
* ``observe(info)`` is a hook the loop may call after every plan; it is a no-op
  for Fixed, Anytime and Table; Feedback uses it. The loop passes a PlanInfo whose
  ``t_end - t_start`` is the MEASURED planner time (not the clock-charged latency).
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, NamedTuple

import numpy as np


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


class Table(BudgetPolicy):
    """``Table({mode: (S, U)}, mode_key)``: the per-device oracle retune (L-12).

    ``mode_key`` says which device mode is active: a string (the mode string, e.g.
    ``"maxn"`` or ``"15W"``, as in the trace column ``device_mode``) or a zero-argument
    callable returning it (read on every ``budget`` call, so the mode may change).
    [assume] An unknown mode raises ``KeyError`` (no silent fallback: a wrong
    retune would be a wrong result). ``set_mode`` replaces the key. Not adaptive:
    the clock plays no role, so it works under every clock.
    """

    name = "table"

    def __init__(self, table: Mapping[str, tuple], mode_key: str | Callable[[], str] | None = None):
        if not table:
            raise ValueError("table must not be empty")
        self.table = {str(m): (_pos_int(s, "S"), _pos_int(u, "U")) for m, (s, u) in table.items()}
        self.mode_key = mode_key

    def set_mode(self, mode_key: str | Callable[[], str]) -> None:
        self.mode_key = mode_key

    def mode(self) -> str:
        if self.mode_key is None:
            raise KeyError("Table has no mode_key (pass one or call set_mode)")
        m = self.mode_key() if callable(self.mode_key) else self.mode_key
        return str(m)

    def budget(self, cfg: Any) -> Budget:
        m = self.mode()
        if m not in self.table:
            raise KeyError(f"device mode {m!r} not in table {sorted(self.table)}")
        S, U = self.table[m]
        return Budget(S, U, False)

    def __repr__(self) -> str:
        return f"Table({self.table}, mode_key={self.mode_key!r})"


class Feedback(BudgetPolicy):
    """``Feedback(target_p95, window, S_min, S_max, U)``: S from recent latencies (L-12).

    Control law [assume], applied after every ``observe``:

    * keep the last ``window`` call latencies ``l_i`` seen through ``observe``
      (``info.latency_s`` if the object has it, else ``info.t_end - info.t_start``)
      together with the ``S_i`` they were run with;
    * [assume] latency roughly proportional to S (compute-bound), so scaling S by
      ``target / p95`` moves the p95 to the target; a fixed overhead part makes the
      step under-correct, which only slows convergence, never destabilises it;
    * ``S_next = S * (target / p95_now)`` with ``p95_now`` the empirical p95 of the
      window, damped: ``S_next = S * (target / p95_now) ** gain`` with gain 0.5
      [assume], then clamped to ``[S_min, S_max]`` and rounded; one update changes S
      by at most a factor 2 either way [assume].
    * No update until the window holds ``min(window, 5)`` latencies [assume]; the
      first budget is ``S0`` (default ``S_max``).

    ``U`` is fixed. Works under any clock: the loop passes the planner's measured
    ``PlanInfo``; if a clock charges a different latency, give the policy that value
    through ``observe_latency`` (or a ``latency_s`` attribute on ``info``).
    """

    name = "feedback"

    def __init__(self, target_p95: float, window: int = 50, S_min: int = 16, S_max: int = 1024,
                 U: int = 20, S0: int | None = None, gain: float = 0.5):
        if not target_p95 > 0:
            raise ValueError("target_p95 must be positive")
        self.target = float(target_p95)
        self.window = _pos_int(window, "window")
        self.S_min = _pos_int(S_min, "S_min")
        self.S_max = _pos_int(S_max, "S_max")
        if self.S_min > self.S_max:
            raise ValueError("S_min must be <= S_max")
        self.U = _pos_int(U, "U")
        self.gain = float(gain)
        self.S = self._clamp(self.S_max if S0 is None else _pos_int(S0, "S0"))
        self._lat: list[float] = []

    def _clamp(self, S: float) -> int:
        return int(min(self.S_max, max(self.S_min, round(S))))

    def budget(self, cfg: Any) -> Budget:
        return Budget(self.S, self.U, False)

    def observe(self, info: Any) -> None:
        lat = getattr(info, "latency_s", None)
        if lat is None:
            lat = float(info.t_end) - float(info.t_start)
        self.observe_latency(float(lat))

    def observe_latency(self, latency_s: float) -> None:
        self._lat.append(float(latency_s))
        if len(self._lat) > self.window:
            del self._lat[0]
        if len(self._lat) < min(self.window, 5):
            return
        p95 = float(np.quantile(self._lat, 0.95))
        if not p95 > 0:
            ratio = 2.0
        else:
            ratio = (self.target / p95) ** self.gain
        ratio = min(2.0, max(0.5, ratio))
        self.S = self._clamp(self.S * ratio)
        # the window holds latencies of older S; keep only the newest half so the
        # next estimate reflects the new S [assume]
        del self._lat[: len(self._lat) // 2]

    def __repr__(self) -> str:
        return (f"Feedback(target_p95={self.target}, window={self.window}, "
                f"S_min={self.S_min}, S_max={self.S_max}, U={self.U})")
