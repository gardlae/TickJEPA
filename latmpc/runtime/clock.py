"""The four clocks and the latency-trace CSV format.

A clock answers one question for the closed loop: *what latency is charged to the
simulated plant for this planner call?*

=========  ==============================================================
LIVE       the wall time the controller measured (the loop runs the plant in
           another process in real time; see :mod:`latmpc.runtime.loop`)
REPLAY     the trace's ``latency_s`` at call index ``i % n`` (bit-reproducible)
CONSTANT   the trace mean, every call
QUANTILE   a trace quantile (default p95), every call
=========  ==============================================================

Trace CSV format (``write_trace`` / ``read_trace``)
---------------------------------------------------
Optional leading lines ``# key: value`` (free metadata), then a header row and one row
per planner call::

    latency_s,S,U,t,device,device_mode,precision
    0.00731,512,20,0.0,orin,maxn,fp16

* ``latency_s`` (required): wall time of the call in seconds; written with ``repr`` so
  the round trip is exact.
* ``S``, ``U`` (optional, int): the sample count and horizon actually used.
* ``t`` (optional, float): episode time the call was issued.
* ``device``, ``device_mode``, ``precision`` (optional, text): provenance; the reader
  keeps the first row's value in ``Trace.meta``.
Unknown extra columns are ignored by the reader.

Choices where the design spec is silent, each [assume]
---------------------------------------------
* [assume] "tick" in :meth:`Clock.plan_latency` is the **planner-call index** (0, 1, 2, ...
  of the episode), not the 100 Hz tick: a recorded trace has one row per call. REPLAY
  uses ``latency_s[call % n]``. Replays of one trace are then paired across policies
  that make the same number of calls.
* [assume] NON-LIVE COST MODEL (the modelling choice for budgets that differ from the
  trace, e.g. Anytime). ``latency(S, U) = overhead + per_cell * S * U``
  (:class:`CostModel`); fitted by least squares on the per-(S*U) median latencies of a
  multi-(S,U) trace (needs >= 2 distinct S*U values, else no model). A call whose
  budget (S, U) differs from the trace's row ``(S_tr, U_tr)`` is charged
  ``max(trace_latency + per_cell * (S*U - S_tr*U_tr), 0)``: the trace supplies the
  jitter and stalls (contention does not scale with S), the model only the compute
  difference. For CONSTANT / QUANTILE the trace row is the mean / quantile latency at the
  trace's median (S, U). Without S and U columns nothing can be rescaled: a Fixed budget
  is charged the trace value as is, and Anytime is refused.
* [assume] Anytime under a non-LIVE clock: the samples completed are the largest
  ``S <= S_max`` of the form ``k * chunk`` (or ``S_max``) with charged latency <= the
  deadline, at least one chunk (the real planner always runs its first chunk). That
  count is then run as ``Fixed(S, U)``.
"""

from __future__ import annotations

import csv
import dataclasses
from pathlib import Path
from typing import Protocol, Sequence, runtime_checkable

import numpy as np

_TEXT_COLS = ("device", "device_mode", "precision")


# --------------------------------------------------------------------------- trace


@dataclasses.dataclass
class Trace:
    """Per-call latencies of one device run (all arrays length n)."""

    latency_s: np.ndarray
    S: np.ndarray | None = None
    U: np.ndarray | None = None
    t: np.ndarray | None = None
    meta: dict = dataclasses.field(default_factory=dict)   # device, device_mode, precision, comments

    def __post_init__(self):
        self.latency_s = np.asarray(self.latency_s, dtype=np.float64).reshape(-1)
        if self.latency_s.size == 0:
            raise ValueError("a trace needs at least one row")
        if not np.isfinite(self.latency_s).all() or (self.latency_s < 0).any():
            raise ValueError("latency_s must be finite and >= 0")
        n = self.latency_s.size
        for name, dt in (("S", np.int64), ("U", np.int64), ("t", np.float64)):
            v = getattr(self, name)
            if v is not None:
                v = np.asarray(v, dtype=dt).reshape(-1)
                if v.size != n:
                    raise ValueError(f"{name} has {v.size} rows, latency_s has {n}")
                setattr(self, name, v)

    def __len__(self) -> int:
        return int(self.latency_s.size)

    @classmethod
    def zeros(cls, n: int = 1) -> "Trace":
        return cls(np.zeros(int(n)))

    def stats(self) -> dict:
        x = self.latency_s
        return {"n": len(self), "mean": float(x.mean()), "p50": float(np.quantile(x, 0.5)),
                "p95": float(np.quantile(x, 0.95)), "p99": float(np.quantile(x, 0.99))}


def write_trace(path: str | Path, trace: Trace | Sequence[float], *, S=None, U=None, t=None,
                device: str | None = None, device_mode: str | None = None,
                precision: str | None = None, comments: dict | None = None) -> Path:
    """Write the trace CSV. ``trace`` is a :class:`Trace` (keywords then ignored) or a
    latency array (the keywords fill the optional columns)."""
    if not isinstance(trace, Trace):
        meta = {k: v for k, v in (("device", device), ("device_mode", device_mode),
                                  ("precision", precision), ("comments", comments)) if v}
        trace = Trace(np.asarray(trace, dtype=np.float64), S=S, U=U, t=t, meta=meta)
    meta = dict(trace.meta)
    cols = ["latency_s"] + [c for c in ("S", "U", "t") if getattr(trace, c) is not None]
    cols += [c for c in _TEXT_COLS if meta.get(c) not in (None, "")]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        for k, v in sorted(dict(meta.get("comments") or {}).items()):
            fh.write(f"# {k}: {v}\n")
        w = csv.writer(fh, lineterminator="\n")
        w.writerow(cols)
        for i in range(len(trace)):
            row = []
            for c in cols:
                if c in _TEXT_COLS:
                    row.append(meta[c])
                elif c in ("latency_s", "t"):
                    row.append(repr(float(getattr(trace, c)[i])))
                else:
                    row.append(int(getattr(trace, c)[i]))
            w.writerow(row)
    return path


def read_trace(path: str | Path) -> Trace:
    """Read a trace CSV written by :func:`write_trace`, by the timing recorder
    (``latmpc.timing``; its extra columns ``backend``, ``what``, ``call`` are ignored), or by hand.

    Recorder interop (review finding): the recorder writes ONE (S, U) cell per file, so a single
    recorder file cannot fit the non-LIVE cost model (Anytime under REPLAY is then refused);
    concatenate cells of the same ``what`` first. ``what`` = ``rollout`` (model only) and
    ``plan`` (a whole MPPI call, what a tick pays) must not be mixed: a ValueError is raised.
    REPLAY indexes the trace by planner call, not by wall time (the ``t`` column is unused):
    a burst recorded back-to-back keeps its length in calls, while LIVE calls are 50 ms apart."""
    comments, lines = {}, []
    with open(path, newline="", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith("#"):
                k, _, v = line[1:].partition(":")
                comments[k.strip()] = v.strip()
            elif line.strip():
                lines.append(line)
    rows = list(csv.DictReader(lines))
    if not rows or "latency_s" not in rows[0]:
        raise ValueError(f"{path}: no 'latency_s' column / no rows")
    whats = {r.get("what") for r in rows if r.get("what")}
    if len(whats) > 1:
        raise ValueError(f"{path}: trace mixes what={sorted(whats)}; use one of rollout/plan")

    def col(name, cast):
        if name in rows[0] and rows[0][name] != "":
            return [cast(r[name]) for r in rows]
        return None

    meta = {c: rows[0][c] for c in _TEXT_COLS if c in rows[0] and rows[0][c] != ""}
    if comments:
        meta["comments"] = comments
    return Trace(np.array(col("latency_s", float)), S=col("S", lambda s: int(float(s))),
                 U=col("U", lambda s: int(float(s))), t=col("t", float), meta=meta)


# --------------------------------------------------------------------------- cost model


@dataclasses.dataclass(frozen=True)
class CostModel:
    """[assume] ``latency(S, U) = overhead_s + per_cell_s * S * U`` (seconds)."""

    overhead_s: float
    per_cell_s: float

    def latency(self, S: float, U: float) -> float:
        return self.overhead_s + self.per_cell_s * float(S) * float(U)

    @classmethod
    def fit(cls, trace: Trace) -> "CostModel | None":
        """Least squares on the median latency per distinct S*U; None if < 2 distinct."""
        if trace.S is None or trace.U is None:
            return None
        cells = trace.S.astype(np.float64) * trace.U.astype(np.float64)
        uniq = np.unique(cells)
        if uniq.size < 2:
            return None
        y = np.array([np.median(trace.latency_s[cells == c]) for c in uniq])
        A = np.stack([np.ones_like(uniq), uniq], 1)
        (o, c), *_ = np.linalg.lstsq(A, y, rcond=None)
        return cls(max(float(o), 0.0), max(float(c), 0.0))


# --------------------------------------------------------------------------- clocks


@runtime_checkable
class Clock(Protocol):
    """A control-loop clock: plant time, latency charged per call."""

    mode: str   # LIVE | REPLAY | CONSTANT | QUANTILE

    def plan_latency(self, measured_s: float | None, tick: int) -> float:
        """Latency (s) charged to sim time for planner call number ``tick`` ([assume]: call index)."""
        ...


class LiveClock:
    """Charges the wall time the controller measured."""

    mode = "LIVE"

    def plan_latency(self, measured_s: float | None, tick: int) -> float:
        if measured_s is None:
            raise ValueError("LiveClock needs the measured planning time")
        return float(measured_s)


class _TraceClock:
    mode = "TRACE"

    def __init__(self, trace: Trace, cost_model: CostModel | None = None,
                 trace_budget: tuple[int, int] | None = None):
        self.trace = trace
        self.cost_model = cost_model if cost_model is not None else CostModel.fit(trace)
        if trace_budget is not None:
            self._S0, self._U0 = int(trace_budget[0]), int(trace_budget[1])
        elif trace.S is not None and trace.U is not None:
            self._S0, self._U0 = int(np.median(trace.S)), int(np.median(trace.U))
        else:
            self._S0 = self._U0 = None

    def _base(self, call: int) -> tuple[float, int | None, int | None]:  # pragma: no cover
        """(latency, S, U) the trace recorded for this call."""
        raise NotImplementedError

    def plan_latency(self, measured_s: float | None, tick: int) -> float:
        return self._base(int(tick))[0]

    @property
    def can_rescale(self) -> bool:
        return self.cost_model is not None and self._S0 is not None

    def budget_latency(self, tick: int, S: int, U: int) -> float:
        """Latency charged for a call with budget (S, U) at call index ``tick`` ([assume] cost model)."""
        lat, s0, u0 = self._base(int(tick))
        if s0 is None or self.cost_model is None:
            return lat
        return max(lat + self.cost_model.per_cell_s * (float(S) * U - float(s0) * u0), 0.0)

    def samples_fit(self, tick: int, deadline_s: float, U: int, S_max: int, chunk: int) -> int:
        """Anytime emulation: largest S = k*chunk (or S_max), at least one chunk, that fits."""
        if not self.can_rescale:
            raise ValueError("Anytime under a non-LIVE clock needs S and U columns in the trace "
                             "with >= 2 distinct S*U values (or an explicit CostModel + trace_budget)")
        S_max, chunk = int(S_max), int(chunk)
        cands = list(range(chunk, S_max, chunk)) + [S_max]
        fit = [s for s in cands if self.budget_latency(tick, s, U) <= deadline_s]
        return int(max(fit)) if fit else int(cands[0])

    def describe(self) -> dict:
        return {"mode": self.mode, **self.trace.stats(),
                "cost_model": None if self.cost_model is None else dataclasses.asdict(self.cost_model)}


class ReplayClock(_TraceClock):
    """Trace row ``call % n`` (bit-reproducible)."""

    mode = "REPLAY"

    def _base(self, call):
        i = call % len(self.trace)
        if self.trace.S is not None and self.trace.U is not None:
            s, u = int(self.trace.S[i]), int(self.trace.U[i])
        else:
            s, u = self._S0, self._U0
        return float(self.trace.latency_s[i]), s, u


class ConstantClock(_TraceClock):
    """The trace mean, every call."""

    mode = "CONSTANT"

    def _base(self, call):
        return float(self.trace.latency_s.mean()), self._S0, self._U0


class QuantileClock(_TraceClock):
    """A trace quantile ``q`` (default 0.95), every call (numpy 'linear' interpolation)."""

    mode = "QUANTILE"

    def __init__(self, trace: Trace, q: float = 0.95, **kw):
        if not 0.0 <= q <= 1.0:
            raise ValueError("q must be in [0, 1]")
        super().__init__(trace, **kw)
        self.q = float(q)

    def _base(self, call):
        return float(np.quantile(self.trace.latency_s, self.q)), self._S0, self._U0


def make_clock(mode: str, trace: Trace | str | Path | None = None, **kw) -> Clock:
    """Build a clock by name; ``trace`` may be a path."""
    mode = mode.upper()
    if mode == "LIVE":
        return LiveClock()
    if isinstance(trace, (str, Path)):
        trace = read_trace(trace)
    if trace is None:
        raise ValueError(f"{mode} needs a trace")
    cls = {"REPLAY": ReplayClock, "CONSTANT": ConstantClock, "QUANTILE": QuantileClock}.get(mode)
    if cls is None:
        raise ValueError(f"unknown clock mode {mode!r}")
    return cls(trace, **kw)
